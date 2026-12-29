# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import argparse
import logging
import math
import os
from functools import partial
from itertools import islice

from fvcore.common.checkpoint import PeriodicCheckpointer
import torch

from dinov2.data import SamplerType, make_data_loader, make_dataset
from dinov2.data import collate_data_and_cast, DataAugmentationDINO, CellAugmentationDINO, MaskingGenerator
import dinov2.distributed as distributed
from dinov2.fsdp import FSDPCheckpointer
from dinov2.logging import MetricLogger
from dinov2.utils.config import setup
from dinov2.utils.utils import CosineScheduler

from dinov2.train.ssl_meta_arch import SSLMetaArch


torch.backends.cuda.matmul.allow_tf32 = True  # PyTorch 1.12 sets this to False by default
logger = logging.getLogger("dinov2")


class _TransformedDataset:
    """Lazily apply a per-sample transform over an injected dataset (tissue-DINO H4 wiring).

    Used only by do_train when BOTH a prebuilt ``dataset`` and a ``data_transform`` are
    injected, so the two injection points compose without re-running ``make_dataset``.
    Default (un-injected) training never constructs this wrapper.
    """

    def __init__(self, dataset, transform):
        self._dataset = dataset
        self._transform = transform

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        return self._transform(self._dataset[index])


def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("DINOv2 training", add_help=add_help)
    parser.add_argument("--config-file", default="", metavar="FILE", help="path to config file")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Whether to not attempt to resume from the checkpoint directory. ",
    )
    parser.add_argument("--eval-only", action="store_true", help="perform evaluation only")
    parser.add_argument("--eval", type=str, default="", help="Eval type to perform")
    parser.add_argument(
        "opts",
        help="""
Modify config options at the end of the command. For Yacs configs, use
space-separated "PATH.KEY VALUE" pairs.
For python-based LazyConfig, use "path.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default="",
        type=str,
        help="Output directory to save logs and checkpoints",
    )

    return parser


def build_optimizer(cfg, params_groups):
    return torch.optim.AdamW(params_groups, betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2))


def build_schedulers(cfg):
    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    lr = dict(
        base_value=cfg.optim["lr"],
        final_value=cfg.optim["min_lr"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.optim["warmup_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=0,
    )
    wd = dict(
        base_value=cfg.optim["weight_decay"],
        final_value=cfg.optim["weight_decay_end"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
    )
    momentum = dict(
        base_value=cfg.teacher["momentum_teacher"],
        final_value=cfg.teacher["final_momentum_teacher"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
    )
    teacher_temp = dict(
        base_value=cfg.teacher["teacher_temp"],
        final_value=cfg.teacher["teacher_temp"],
        total_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=cfg.teacher["warmup_teacher_temp"],
    )

    lr_schedule = CosineScheduler(**lr)
    wd_schedule = CosineScheduler(**wd)
    momentum_schedule = CosineScheduler(**momentum)
    teacher_temp_schedule = CosineScheduler(**teacher_temp)
    last_layer_lr_schedule = CosineScheduler(**lr)

    last_layer_lr_schedule.schedule[
        : cfg.optim["freeze_last_layer_epochs"] * OFFICIAL_EPOCH_LENGTH
    ] = 0  # mimicking the original schedules

    logger.info("Schedulers ready.")

    return (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    )


def apply_optim_scheduler(optimizer, lr, wd, last_layer_lr, freeze_gate=None, iteration=None):
    # H4: optional freeze_gate(layer_id, iteration) -> float multiplies the effective lr.
    # When freeze_gate is None (default) the function is byte-identical to the stock path.
    for param_group in optimizer.param_groups:
        is_last_layer = param_group["is_last_layer"]
        lr_multiplier = param_group["lr_multiplier"]
        wd_multiplier = param_group["wd_multiplier"]
        param_group["weight_decay"] = wd * wd_multiplier
        base = (last_layer_lr if is_last_layer else lr) * lr_multiplier
        if freeze_gate is not None and iteration is not None:
            param_group["lr"] = base * freeze_gate(param_group.get("layer_id"), iteration)
        else:
            param_group["lr"] = base


def do_test(cfg, model, iteration):
    new_state_dict = model.teacher.state_dict()

    if distributed.is_main_process():
        iterstring = str(iteration)
        eval_dir = os.path.join(cfg.train.output_dir, "eval", iterstring)
        os.makedirs(eval_dir, exist_ok=True)
        # save teacher checkpoint
        teacher_ckp_path = os.path.join(eval_dir, "teacher_checkpoint.pth")
        torch.save({"teacher": new_state_dict}, teacher_ckp_path)


def _micro_batches(data_loader, accum_steps):
    """Group a data loader's batches into lists of ``accum_steps`` (one list per optimizer step)."""
    batches = iter(data_loader)
    while len(group := list(islice(batches, accum_steps))) == accum_steps:
        yield group


def _forward_backward_accumulated(model, batches, teacher_temp):
    """Accumulate gradients over the micro-batches of one optimizer step; return the mean losses."""
    totals = {}
    for micro_step, data in enumerate(batches):
        loss_dict = model.forward_backward(
            data, teacher_temp=teacher_temp, micro_step=micro_step, accum_steps=len(batches)
        )
        for k, v in loss_dict.items():
            totals[k] = totals.get(k, 0.0) + v.detach() / len(batches)
    return totals


def do_train(
    cfg,
    model,
    resume=False,
    *,
    data_transform=None,
    collate_fn=None,
    dataset=None,
    progress_counter=None,
    freeze_gate=None,
    eval_hook=None,
    step_hook=None,
):
    # H4/Stage-5 injection points (tissue-DINO). All keyword-only and default None, so an
    # un-injected call is byte-identical to stock: data_transform/collate_fn/dataset override
    # the stock construction below; progress_counter.value is bumped each step (feeds the
    # worker-side augmentation ramps); freeze_gate is forwarded to apply_optim_scheduler; and
    # eval_hook(model, iteration) runs at the eval cadence in place of stock do_test;
    # step_hook(model, iteration, grad_norms) runs after every EMA update, with the gradient
    # norm of each student submodule before clipping (empty when optim.clip_grad is 0).
    model.train()
    inputs_dtype = torch.half
    fp16_scaler = model.fp16_scaler  # for mixed precision training

    # setup optimizer

    optimizer = build_optimizer(cfg, model.get_params_groups())
    (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    ) = build_schedulers(cfg)

    # checkpointer
    checkpointer = FSDPCheckpointer(model, cfg.train.output_dir, optimizer=optimizer, save_to_disk=True)

    start_iter = checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=resume).get("iteration", -1) + 1

    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    max_iter = cfg.optim.epochs * OFFICIAL_EPOCH_LENGTH

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer,
        period=3 * OFFICIAL_EPOCH_LENGTH,
        max_iter=max_iter,
        max_to_keep=3,
    )

    # setup data preprocessing

    img_size = cfg.crops.global_crops_size
    patch_size = cfg.student.patch_size
    n_tokens = (img_size // patch_size) ** 2
    mask_generator = MaskingGenerator(
        input_size=(img_size // patch_size, img_size // patch_size),
        max_num_patches=0.5 * img_size // patch_size * img_size // patch_size,
    )

    # An injected data_transform overrides the stock construction; the stock transform is
    # only built when neither it nor a prebuilt dataset is injected (the dataset carries its
    # own transform in the injected path).
    if data_transform is None and dataset is None:
        if cfg.train.cell_augmentation:
            data_transform = CellAugmentationDINO(
                cfg.crops.global_crops_scale,
                cfg.crops.local_crops_scale,
                cfg.crops.local_crops_number,
                global_crops_size=cfg.crops.global_crops_size,
                local_crops_size=cfg.crops.local_crops_size,
            )
        else:
            data_transform = DataAugmentationDINO(
                cfg.crops.global_crops_scale,
                cfg.crops.local_crops_scale,
                cfg.crops.local_crops_number,
                global_crops_size=cfg.crops.global_crops_size,
                local_crops_size=cfg.crops.local_crops_size,
            )

    if collate_fn is None:
        collate_fn = partial(
            collate_data_and_cast,
            mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
            mask_probability=cfg.ibot.mask_sample_probability,
            n_tokens=n_tokens,
            mask_generator=mask_generator,
            dtype=inputs_dtype,
        )

    # setup data loader

    if dataset is None:
        dataset = make_dataset(
            dataset_str=cfg.train.dataset_path,
            transform=data_transform,
            target_transform=lambda _: (),
        )
    elif data_transform is not None:
        # An injected dataset combined with an injected transform: apply the transform per
        # sample so the two injection points compose (stock make_dataset is bypassed).
        dataset = _TransformedDataset(dataset, data_transform)
    # sampler_type = SamplerType.INFINITE
    sampler_type = SamplerType.SHARDED_INFINITE
    data_loader = make_data_loader(
        dataset=dataset,
        batch_size=cfg.train.batch_size_per_gpu,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        seed=start_iter,  # TODO: Fix this -- cfg.train.seed
        sampler_type=sampler_type,
        sampler_advance=0,  # TODO(qas): fix this -- start_iter * cfg.train.batch_size_per_gpu,
        drop_last=True,
        collate_fn=collate_fn,
    )

    # training loop

    iteration = start_iter

    logger.info("Starting training from iteration {}".format(start_iter))
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    header = "Training"

    # Gradient accumulation: an iteration stays one optimizer step (schedules, progress counter,
    # freeze gate, evaluation and checkpoints all count steps) and consumes accum_steps batches.
    accum_steps = cfg.optim.accum_steps
    if accum_steps < 1:
        raise ValueError(f"optim.accum_steps must be at least 1, got {accum_steps}")

    for data in metric_logger.log_every(
        data_loader if accum_steps == 1 else _micro_batches(data_loader, accum_steps),
        10,
        header,
        max_iter,
        start_iter,
    ):
        if accum_steps == 1:
            current_batch_size = data["collated_global_crops"].shape[0] / 2
        else:
            current_batch_size = sum(d["collated_global_crops"].shape[0] / 2 for d in data)
        if iteration > max_iter:
            return

        # Publish the current step to the shared progress counter so the worker-side
        # augmentation ramps track training progress (a few-batch prefetch lag is accepted).
        if progress_counter is not None:
            progress_counter.value = iteration

        # apply schedules

        lr = lr_schedule[iteration]
        wd = wd_schedule[iteration]
        mom = momentum_schedule[iteration]
        teacher_temp = teacher_temp_schedule[iteration]
        last_layer_lr = last_layer_lr_schedule[iteration]
        apply_optim_scheduler(optimizer, lr, wd, last_layer_lr, freeze_gate=freeze_gate, iteration=iteration)

        # compute losses

        optimizer.zero_grad(set_to_none=True)
        if accum_steps == 1:
            loss_dict = model.forward_backward(data, teacher_temp=teacher_temp)
        else:
            loss_dict = _forward_backward_accumulated(model, data, teacher_temp)

        # clip gradients

        grad_norms = {}
        if fp16_scaler is not None:
            if cfg.optim.clip_grad:
                fp16_scaler.unscale_(optimizer)
                for k, v in model.student.items():
                    grad_norms[k] = v.clip_grad_norm_(cfg.optim.clip_grad)
            fp16_scaler.step(optimizer)
            fp16_scaler.update()
        else:
            if cfg.optim.clip_grad:
                for k, v in model.student.items():
                    grad_norms[k] = v.clip_grad_norm_(cfg.optim.clip_grad)
            optimizer.step()

        # perform teacher EMA update

        model.update_teacher(mom)

        if step_hook is not None:
            step_hook(model, iteration, grad_norms)

        # logging

        if distributed.get_global_size() > 1:
            for v in loss_dict.values():
                torch.distributed.all_reduce(v)
        loss_dict_reduced = {k: v.item() / distributed.get_global_size() for k, v in loss_dict.items()}

        if math.isnan(sum(loss_dict_reduced.values())):
            logger.info("NaN detected")
            raise AssertionError
        losses_reduced = sum(loss for loss in loss_dict_reduced.values())

        metric_logger.update(lr=lr)
        metric_logger.update(wd=wd)
        metric_logger.update(mom=mom)
        metric_logger.update(last_layer_lr=last_layer_lr)
        metric_logger.update(current_batch_size=current_batch_size)
        metric_logger.update(total_loss=losses_reduced, **loss_dict_reduced)

        # checkpointing and testing

        if cfg.evaluation.eval_period_iterations > 0 and (iteration + 1) % cfg.evaluation.eval_period_iterations == 0:
            if eval_hook is not None:
                eval_hook(model, iteration)
            else:
                do_test(cfg, model, f"training_{iteration}")
            torch.cuda.synchronize()
        periodic_checkpointer.step(iteration)

        iteration = iteration + 1
    metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def main(args):
    cfg = setup(args)

    model = SSLMetaArch(cfg).to(torch.device("cuda"))
    model.prepare_for_distributed_training()

    logger.info("Model:\n{}".format(model))
    if args.eval_only:
        iteration = (
            FSDPCheckpointer(model, save_dir=cfg.train.output_dir)
            .resume_or_load(cfg.MODEL.WEIGHTS, resume=not args.no_resume)
            .get("iteration", -1)
            + 1
        )
        return do_test(cfg, model, f"manual_{iteration}")

    do_train(cfg, model, resume=not args.no_resume)


if __name__ == "__main__":
    args = get_args_parser(add_help=True).parse_args()
    main(args)
