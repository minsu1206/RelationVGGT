# Copyright (C) 2025-present Naver Corporation. All rights reserved.

import os
# One math-library thread per process (data-loader workers and DDP ranks); must be set before numpy/torch are imported.
for _var in ("MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from argparse import Namespace
import datetime
import json
import math
import numpy as np
import os
import time
from pathlib import Path
from typing import Optional
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
import uuid
import logging
import gc

import torch
import torch.backends.cudnn as cudnn

from croco.utils.misc import NativeScalerWithGradNormCount as NativeScaler
# import croco.utils.misc as dist
import utils.misc as dist

from dust3r.datasets import *

from must3r.model import *
# from must3r.engine.train import build_dataset
from panst3r.datasets.loader import get_data_loader
from must3r.model.blocks.attention import toggle_memory_efficient_attention

# from panst3r import PanSt3R
from panst3r.rfvggt_mm import RelationFieldMMVGGT
import panst3r.engine.train_rfvggt as training
import panst3r.engine.io as io
from panst3r.logging import *
from panst3r.datasets import *
from panst3r.model import *
from panst3r.criterion import *
from panst3r.utils import get_parameter_groups


LOGGING_PROJECT = 'RelationVGGT'

#logger = logging.getLogger(__name__)
#logger.setLevel(logging.DEBUG)

def get_resolution(res_list):
    nb_res = len(res_list)
    if nb_res > 1:
        resolution=[]
        for i in range(nb_res):
            hwres=(res_list[i][0], res_list[i][1])
            resolution.append(hwres)
    else:
        resolution=(res_list[0][0], res_list[0][1])
    return resolution

def parse_obj_config(cfg_node):
    """Simple parser for a DictConfig object to a string representing the object instantiation."""

    if isinstance(cfg_node, str):
        return f"'{cfg_node}'"

    if not isinstance(cfg_node, DictConfig) or '_target_' not in cfg_node:
        return cfg_node

    cls_name = cfg_node._target_
    args = {k: parse_obj_config(v) for k, v in cfg_node.items() if k != '_target_'}

    return f"{cls_name}({', '.join([f'{k}={v}' for k, v in args.items()])})"

def args_from_cfg(cfg):
    myargs={}

    # myargs["must3r_encoder"] = parse_obj_config(cfg.model.must3r_encoder)
    # myargs["must3r_decoder"] = parse_obj_config(cfg.model.must3r_decoder)
    myargs["vggt_encoder"] = parse_obj_config(cfg.model.vggt_encoder)
    myargs["dino_encoder"] = parse_obj_config(cfg.model.dino_encoder)
    myargs["panoptic_decoder"] = parse_obj_config(cfg.model.panoptic_decoder)
    myargs["relation_decoder"] = parse_obj_config(cfg.model.relation_decoder)
    if hasattr(cfg.model, 'input_feat_priors') and cfg.model.input_feat_priors is not None:
        myargs["input_feat_priors"] = list(cfg.model.input_feat_priors)
    myargs["criterion"] = parse_obj_config(cfg.training.criterion)

    # num_views=cfg.data.db_options.num_views
    # # min_memory_num_views=cfg.data.db_options.min_memory_num_views
    # # max_memory_num_views=cfg.data.db_options.max_memory_num_views
    # num_rel_pairs=cfg.data.db_options.num_rel_pairs
    # binary=cfg.data.db_options.binary
    # test_every_k_frames=cfg.data.db_options.test_every_k_frames if hasattr(cfg.data.db_options, 'test_every_k_frames') else 1 # default to 1 if not set

    # # db_options = f"{num_rel_pairs=}, {aug_crop=}"
    # db_options = f"{num_rel_pairs=}"

    # # Build ViewSampler config from sampler_options
    # min_distance_between_context_views = cfg.data.sampler_options.min_distance_between_context_views
    # max_distance_between_context_views = cfg.data.sampler_options.max_distance_between_context_views
    # allow_reuse = cfg.data.sampler_options.allow_reuse
    # fill_mode = cfg.data.sampler_options.fill_mode
    
    # # Create ViewSampler instantiation string
    # sampler_config_str = f"{{'num_views': {num_views}, 'min_distance_between_context_views': {min_distance_between_context_views}, 'max_distance_between_context_views': {max_distance_between_context_views}, 'allow_reuse': {allow_reuse}, 'fill_mode': '{fill_mode}'}}"
    # sampler_instantiation = f"ViewSampler({sampler_config_str})"

    # # Train dataset
    # myargs["dataset"] = ""
    # nb_trainset=len(cfg.data.dataset)
    # resolution=get_resolution(cfg.data.train_options.resolution)
    # train_mask_merging = getattr(cfg.data.train_options, 'mask_merging', False)
    # hard_select = getattr(cfg.data.db_options, 'hard_select', False)
    # use_canonical_label = getattr(cfg.data.db_options, 'use_canonical_label', False)
    # train_merge_dense = getattr(cfg.data.train_options, 'merge_dense', False)
    # train_options = db_options + f", {resolution=}, view_sampler={sampler_instantiation}, close_vocab={cfg.close_vocab}, binary={binary}, \
    #     mask_merging={train_mask_merging}, hard_select={hard_select}, use_canonical_label={use_canonical_label}, merge_dense={train_merge_dense}" # no use of transform
    # for i in range(nb_trainset):
    #     dataset_name=cfg.data.dataset[i]
    #     test_every_k_frames=cfg.data[dataset_name].test_every_k_frames if hasattr(cfg.data[dataset_name], 'test_every_k_frames') else 1
    #     train_options += f", test_every_k_frames={test_every_k_frames}"
    #     root=cfg.data[dataset_name].train_root
    #     train_opts = train_options
    #     gpt_dir = OmegaConf.select(cfg, f"data.{dataset_name}.gpt_dir", default=None)
    #     if gpt_dir is not None:
    #         train_opts += f", gpt_dir={repr(gpt_dir)}"
    #     if cfg.data[dataset_name].trainsplit is not None:
    #         split=cfg.data[dataset_name].trainsplit
    #         # int @ Dataset : from dust3r/datasets/base/easy_dataset.py
    #         # This makes resized length of dataset to be cfg.data.train_options.ds_size
    #         # No use here!
    #         # myargs["dataset"] += f"{cfg.data.train_options.ds_size} @ {dataset_name}({root=}, {split=}, {train_options}, )"
    #         myargs["dataset"] += f"{dataset_name}({root=}, {split=}, {train_opts}, )"
    #     else:
    #         # myargs["dataset"] += f"{cfg.data.train_options.ds_size} @ {dataset_name}({root=}, {train_options})"
    #         myargs["dataset"] += f"{dataset_name}({root=}, {train_opts})"
    #     if i < nb_trainset-1:
    #         myargs["dataset"] += " + "
    
    # # Test dataset
    # myargs["dataset_val"] = ""
    # nb_testset=len(cfg.data.test_dataset)
    # resolution=get_resolution(cfg.data.test_options.resolution)
    # test_mask_merging = getattr(cfg.data.test_options, 'mask_merging', False)
    # test_merge_dense = getattr(cfg.data.test_options, 'merge_dense', False)
    # test_options = db_options + f", {resolution=}, view_sampler={sampler_instantiation}, \
    #     close_vocab={cfg.close_vocab}, binary={binary}, mask_merging={test_mask_merging}, hard_select={hard_select}, use_canonical_label={use_canonical_label}, merge_dense={test_merge_dense}"
    # for i in range(nb_testset):
    #     dataset_name=cfg.data.test_dataset[i]
    #     test_every_k_frames=cfg.data[dataset_name].test_every_k_frames if hasattr(cfg.data[dataset_name], 'test_every_k_frames') else 1
    #     test_options += f", test_every_k_frames={test_every_k_frames}"
    #     root=cfg.data[dataset_name].test_root
    #     if cfg.data[dataset_name].testsplit is not None:
    #         split=cfg.data[dataset_name].testsplit
    #         myargs["dataset_val"] += f"{dataset_name}({root=}, {split=}, {test_options}, )"
    #     else:
    #         myargs["dataset_val"] += f"{dataset_name}({root=}, {test_options})"
    #     if i < nb_testset-1:
    #         myargs["dataset_val"] += " + "

    # resolution=get_resolution(cfg.data.test_options.resolution)

    # for k, v in cfg.training.items():
    #     if k not in myargs:
    #         myargs[k] = v


    def _build_dataset_expr(dataset_name: str, root: str, split: Optional[str], opts_cfg, is_test: bool) -> str:
        dataset_cfg = cfg.data[dataset_name]
        kwargs = {
            "resolution": get_resolution(opts_cfg.resolution),
            "close_vocab": cfg.close_vocab,
            "mask_merging": getattr(opts_cfg, "mask_merging", True if is_test else False),
            "merge_dense": getattr(opts_cfg, "merge_dense", False),
            "merge_loose": getattr(opts_cfg, "merge_loose", False),
            "loose_least_n": getattr(opts_cfg, "loose_least_n", -1),
            "hard_select": getattr(dataset_cfg, "hard_select", False),
            "n_src": getattr(opts_cfg, "n_src", 1),
            "n_tgt": getattr(opts_cfg, "n_tgt", 5),
            "overfit_mode": getattr(dataset_cfg, "overfit_mode", False),
            "sampling_temperature": getattr(opts_cfg, "sampling_temperature", 0),
            "rare_predicate_filter": getattr(opts_cfg, "rare_predicate_filter", False),
            "image_root": getattr(dataset_cfg, "image_root", ""),
            "crop_aug": getattr(dataset_cfg, "crop_aug", False)
        }
        # Optional dataset-level paths/controls.
        for key in (
            "scene_subdir",
            "image_subdir",
            "parsed_edges_path",
            "train_ids_path",
            "test_ids_path",
            "val_edges_per_scene",
            "auto_train_scene_ratio",
            "max_retries",
            "seed",
        ):
            val = OmegaConf.select(cfg, f"data.{dataset_name}.{key}", default=None)
            if val is not None:
                kwargs[key] = val

        kwargs_str = ", ".join(f"{k}={repr(v)}" for k, v in kwargs.items())
        if split is not None:
            return f"{dataset_name}(root={repr(root)}, split={repr(split)}, {kwargs_str})"
        return f"{dataset_name}(root={repr(root)}, {kwargs_str})"

    # Train dataset
    train_exprs = []
    for dataset_name in cfg.data.dataset:
        root = cfg.data[dataset_name].train_root
        split = cfg.data[dataset_name].trainsplit
        train_exprs.append(
            _build_dataset_expr(
                dataset_name=dataset_name,
                root=root,
                split=split,
                opts_cfg=cfg.data.train_options,
                is_test=False,
            )
        )
    myargs["dataset"] = " + ".join(train_exprs)

    # Test dataset
    test_exprs = []
    for dataset_name in cfg.data.test_dataset:
        root = cfg.data[dataset_name].test_root
        split = cfg.data[dataset_name].testsplit
        test_exprs.append(
            _build_dataset_expr(
                dataset_name=dataset_name,
                root=root,
                split=split,
                opts_cfg=cfg.data.test_options,
                is_test=True,
            )
        )
    myargs["dataset_val"] = " + ".join(test_exprs)

    for k, v in cfg.training.items():
        if k not in myargs:
            myargs[k] = v

    # Experiment name (from config or CLI: run_name=run1)
    myargs["run_name"] = OmegaConf.select(cfg, "run_name", default=OmegaConf.select(cfg, "exp.run_name", default="default"))
    myargs['scheduler'] = cfg.training.scheduler if hasattr(cfg.training, "scheduler") else "OneCycleLR"
    myargs["pct_start"] = cfg.training.pct_start if hasattr(cfg.training, "pct_start") else 0.15

    myargs["metric"] = parse_obj_config(cfg.metric)
    # myargs["metric"] = myargs["metric"].replace(")", f", non_binary={cfg.metric.non_binary})")
    myargs["eval_every"] = cfg.training.eval_every
    # import pdb; pdb.set_trace()
    
    return Namespace(**myargs)

@hydra.main(version_base=None, config_path="configs", config_name="ablation/mvggt")
def main(cfg: DictConfig) -> None:
    """
    Run with a named experiment, e.g.:
      python train_custom.py --config-name custom_dist run_name=run1
    Outputs go to ./out_dist/run1/ (or whatever output_dir is in config).
    """
    assert os.environ.get('MKL_NUM_THREADS') == '1', 'otherwise inefficient'
    assert os.environ.get('NUMEXPR_NUM_THREADS') == '1', 'otherwise inefficient'
    assert os.environ.get('OMP_NUM_THREADS') == '1', 'otherwise inefficient'

    if cfg.exp.resume:
        assert Path(cfg.exp.exp_dir).exists(), f"Resuming failed: {cfg.exp.exp_dir} does not exist."
        print(f"Resuming from {cfg.exp.exp_dir}")
        cfg = OmegaConf.load(Path(cfg.exp.exp_dir) / '.hydra/config.yaml')
        cfg.exp.resume = True
    else:
        if not cfg.exp.run_id :
            run_id = uuid.uuid4().hex
            with open_dict(cfg):
                cfg.exp.run_id = run_id

    #breakpoint()

    args = args_from_cfg(cfg)
    if not hasattr(args, 'clip_grad'):
        args.clip_grad = None  # disabled by default; set clip_grad in training config to enable
    dist.init_distributed_mode(args)
    global_rank = dist.get_rank()
    world_size = dist.get_world_size()

    torch.backends.cuda.matmul.allow_tf32 = not args.disable_tf32
    torch.backends.cudnn.allow_tf32 = not args.disable_tf32

    toggle_memory_efficient_attention(enabled=args.use_memory_efficient_attention)

    seed = args.seed + 2026
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("output_dir: " + args.output_dir)
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # auto resume
    last_ckpt_fname = os.path.join(args.output_dir, f'checkpoint-final.pth')
    last_ckpt_fname = last_ckpt_fname if os.path.isfile(last_ckpt_fname) else None
    print("[DEBUG]  last_ckpt_fname: ", last_ckpt_fname)
    
    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    if torch.cuda.is_available():
        if args.distributed:
            device = f"cuda:{global_rank}"
        else:
            device = "cuda"
    else:
        raise ValueError("CUDA is not available")
    device = torch.device(device)

    cudnn.benchmark = not args.disable_cudnn_benchmark

    # training dataset and loader
    print('Building train dataset {:s}'.format(args.dataset))
    start_time = time.time()

    from torch.utils.data import ConcatDataset
    from panst3r.datasets.concat_alternate import ConcatAlternateDataset

    def _maybe_alternate(ds):
        # When the config concatenated more than one dataset, wrap the stock
        # ConcatDataset in ConcatAlternateDataset so batches alternate by
        # dataset-of-origin and predicate vocabs are merged across children.
        if isinstance(ds, ConcatDataset) and len(ds.datasets) > 1:
            ratios = OmegaConf.select(cfg, "data.ratios", default=None)
            if ratios is not None:
                ratios = list(ratios)
            return ConcatAlternateDataset(list(ds.datasets), ratios=ratios)
        return ds

    data_loader_train = get_data_loader(args, _maybe_alternate(eval(args.dataset)), rank=global_rank, world_size=world_size)
    if args.distributed:
        if global_rank == 0:
            data_loader_val = get_data_loader(args, _maybe_alternate(eval(args.dataset_val)), rank=global_rank, world_size=1, test=True, test_bs=args.batch_size)
        else:
            data_loader_val = None
        torch.distributed.barrier()
    else:
        data_loader_val = get_data_loader(args, _maybe_alternate(eval(args.dataset_val)), rank=global_rank, world_size=1, test=True, test_bs=args.batch_size)

    predicates_idx_set = data_loader_train.dataset.predicates_idx
    # print('Loading MUSt3R encoder: {:s}'.format(args.must3r_encoder))
    # must3r_encoder = eval(args.must3r_encoder)
    # print('Loading MUSt3R decoder: {:s}'.format(args.must3r_decoder))
    # must3r_decoder = eval(args.must3r_decoder)
    print('Building VGGT encoder: {:s}'.format(args.vggt_encoder))
    vggt_encoder = eval(args.vggt_encoder)
    # print('Building DINO: {:s}'.format(args.dino_encoder))
    # dino_encoder = eval(args.dino_encoder)
    print('Building panoptic decoder: {:s}'.format(args.panoptic_decoder))
    panoptic_decoder = eval(args.panoptic_decoder)
    print('Building relation decoder: {:s}'.format(args.relation_decoder))
    
    # if cfg.close_vocab:
    #     args.relation_decoder = args.relation_decoder[:-1] + f", vocab_size={len(predicates_idx_set)})"
    #     if cfg.model.relation_decoder.label_mode == "semantic":
    #         args.relation_decoder = args.relation_decoder.replace("PixelShuffleUpscalerCustom(",
    #                                                               f"PixelShuffleUpscalerCustom(last_dim={len(predicates_idx_set)+1}, ")
    #     elif cfg.model.relation_decoder.label_mode == "instance":
    #         raise NotImplementedError("[ERROR] : Close-vocab setting ver.Instance/Panoptic is not supported yet.")
    #     else:
    #         raise NotImplementedError("[ERROR] : Invalid label mode for close-vocab setting.")
        
    relation_decoder = eval(args.relation_decoder)
    print('Building metric evaluator: {:s}'.format(args.metric)) # TODO: Implement metric evaluator
    metric_evaluator = eval(args.metric)
    metric_evaluator.negative_canonicals = data_loader_train.dataset.negative_canonicals

    mm_kwargs = {}
    if hasattr(args, 'input_feat_priors') and args.input_feat_priors is not None:
        mm_kwargs['input_feat_priors'] = args.input_feat_priors

    model = RelationFieldMMVGGT(
        vggt_encoder=vggt_encoder,
        dino_encoder=None,
        panoptic_decoder=panoptic_decoder,
        relation_decoder=relation_decoder,
        **mm_kwargs,
        )
    
    model.to(device)

    print(predicates_idx_set)
    
    args.criterion = args.criterion[:-1] + f", bg_idx={len(predicates_idx_set) - 1})"
    criterion = eval(args.criterion)

    args.dtype = training.get_dtype(args)

    if args.chkpt and last_ckpt_fname is None:
        ckpt = torch.load(args.chkpt, map_location=device, weights_only=False)
        args.start_epoch = ckpt['epoch'] + 1
        print('Loading pretrained: ', args.chkpt, ' at epoch ', ckpt['epoch'])
        model.load_state_dict(ckpt['weights'], strict=False)
        del ckpt  # in case it occupies memory
    elif last_ckpt_fname is not None:
        ckpt = torch.load(last_ckpt_fname, map_location=device, weights_only=False)
        args.start_epoch = ckpt['epoch'] + 1
        print('Loading last checkpoint: ', last_ckpt_fname, ' at epoch ', ckpt['epoch'])
        model.load_state_dict(ckpt['weights'], strict=False)
        del ckpt  # in case it occupies memory
    eff_batch_size = args.batch_size * args.accum_iter * dist.get_world_size()
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256
    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    # Freeze parameters
    model.vggt_encoder.requires_grad_(False)
    model.dino_encoder.requires_grad_(False)
    
    # Dataset sanity check , if necessary.
    # data_loader_train.dataset.sanity_check()
    # data_loader_train.dataset.sanity_check_v2(save_dir="sanity_check_0309_scene_train")
    # data_loader_val.dataset.sanity_check_v2(save_dir="sanity_check_0309_scene_val")
    # exit()
    
    
    # Print # of parameters - grouped by module (learnable only)
    from collections import defaultdict
    group_params = defaultdict(lambda: 0)
    total_params = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        num_params = param.numel()
        total_params += num_params
        # Group by block: use first 4 path parts (e.g. relation_decoder.input_mixer.mixer_blk.0)
        parts = name.split(".")
        group = ".".join(parts[:4]) if len(parts) >= 4 else ".".join(parts[:-1]) if len(parts) >= 2 else name
        group_params[group] += num_params
    print("\n" + "=" * 80)
    print("Model parameters by module (learnable only, unit: K):")
    print("=" * 80)
    for group in sorted(group_params.keys()):
        print(f"  {group}: {group_params[group] / 1e3:.2f}K")
    print("=" * 80)
    print(f"Total learnable parameters: {total_params / 1e3:.2f}K")
    print("=" * 80 + "\n")
    # exit()
    
    # Train set predicate embeddings
    predicate_embeds_train_set = list(data_loader_train.dataset.predicate_embeds.values())
    if hasattr(data_loader_train.dataset, "none_embed"):
        predicate_embeds_train_set.append(data_loader_train.dataset.none_embed)
    predicate_embeds_train_set_stack = np.stack(predicate_embeds_train_set, 0)
    # Test set predicate embeddings
    if global_rank == 0:
        predicate_embeds_test_set = list(data_loader_val.dataset.predicate_embeds.values())
        if hasattr(data_loader_val.dataset, "none_embed"):
            predicate_embeds_test_set.append(data_loader_val.dataset.none_embed)
        predicate_embeds_test_set_stack = np.stack(predicate_embeds_test_set, 0)
        metric_evaluator.predicate_embeds = torch.from_numpy(predicate_embeds_test_set_stack).to(device)

    if args.distributed:
        torch.distributed.barrier()

    model_without_ddp = model
    # Must set on model_without_ddp (model.module), NOT on the DDP wrapper.
    # With DDP, `model.attr = x` sets on the wrapper; forward() runs on model.module
    # where self.predicate_embeds would still be None (from __init__).
    model_without_ddp.predicate_embeds = torch.from_numpy(predicate_embeds_train_set_stack).to(device)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], output_device=args.gpu,
            find_unused_parameters=True, static_graph=False,
            broadcast_buffers=False)
        model_without_ddp = model.module

    param_groups = get_parameter_groups(model_without_ddp, 0, args.weight_decay)

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    use_amp_scaler = bool(args.amp) and not getattr(args, 'bf16', False)
    loss_scaler = NativeScaler(enabled=use_amp_scaler)

    # OneCycleLR: step per optimizer update (every accum_iter batches)
    steps_per_epoch = len(data_loader_train) // args.accum_iter
    total_steps = args.epochs * steps_per_epoch
    if args.scheduler == "OneCycleLR":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            total_steps=total_steps,
            pct_start=getattr(args, 'pct_start', 0.15),
            anneal_strategy='cos',
            div_factor=5,
            final_div_factor=1,
        )
    elif args.scheduler == "CosineLR":
        # LambdaLR.step() is called once per optimizer update (every accum_iter batches),
        # so the lambda receives a step count, not an epoch number.
        warmup_steps = args.warmup_epochs * steps_per_epoch
        decay_steps = max(1, total_steps - warmup_steps)
        warmup_lr_factor = getattr(args, 'warmup_lr', 0) / args.lr
        min_factor = args.min_lr / args.lr

        def lr_lambda(step):
            if step < warmup_steps:
                t = step / max(1, warmup_steps)
                return warmup_lr_factor + (1.0 - warmup_lr_factor) * t
            else:
                progress = (step - warmup_steps) / decay_steps
                return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    print("Scheduler=%s: steps_per_epoch=%d, total_steps=%d" % (args.scheduler, steps_per_epoch, total_steps))

    def write_log_stats(epoch, train_stats):
        if dist.is_main_process():
            if log_writer is not None:
                log_writer.flush()

            log_stats = dict(epoch=epoch, **{f'train_{k}': v for k, v in train_stats.items()})
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    def write_log_stats_test(epoch, test_stats):
        if dist.is_main_process():
            if log_writer is not None:
                log_writer.flush()

            log_stats = dict(epoch=epoch, **{f'test_{k}': v for k, v in test_stats.items()})
            with open(os.path.join(args.output_dir, f"log_epoch_{epoch:03d}.json"), mode="w", encoding="utf-8") as f:
                json.dump(log_stats, f, indent=4)

    def save_model(epoch, fname):
        io.save_model(args=args, model=model_without_ddp,
                      optimizer=optimizer, loss_scaler=loss_scaler,
                      epoch=epoch, fname=fname, scheduler=scheduler)

    io.load_model(args=args, chkpt_path=last_ckpt_fname, model=model_without_ddp,
                  optimizer=optimizer, loss_scaler=loss_scaler, scheduler=scheduler)
    # Resync scheduler to the correct step after resume.
    # LambdaLR starts at last_epoch=0 on creation; load_state_dict alone is unreliable
    # when checkpoint lacks 'scheduler' key. This forces the scheduler to exactly
    # args.start_epoch * steps_per_epoch regardless of checkpoint contents.
    if scheduler is not None and args.start_epoch > 0:
        start_step = args.start_epoch * steps_per_epoch
        scheduler.last_epoch = start_step - 1
        scheduler.step()

    log_writer = None
    if global_rank == 0 and args.output_dir is not None:
        log_writer = TBLogger(args.output_dir, purge_step=args.start_epoch*1000)
        if args.logger == 'wandb':
            log_writer = WandbLogger(args.output_dir, project=LOGGING_PROJECT, config=vars(args))
        elif args.logger == 'mlflow':
            log_writer = MLFlowLogger(args.output_dir, project=LOGGING_PROJECT, config=vars(args))
        elif args.logger != 'tensorboard':
            print("WARN: Invalid logger selected, defaulting to tensorboard.")

    # if args.vis_dataset is not None:
    #     visualizer = PanopticVisualizer()

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    
    
    # import pdb; pdb.set_trace()
    
    for epoch in range(args.start_epoch, args.epochs):
        data_loader_train.dataset.resample(epoch)
        if args.distributed:
            # ConcatAlternateDataset uses a custom batch_sampler whose
            # set_epoch lives on data_loader.batch_sampler instead of .sampler.
            bs = getattr(data_loader_train, "batch_sampler", None)
            if bs is not None and hasattr(bs, "set_epoch"):
                bs.set_epoch(epoch)
            elif data_loader_train.sampler is not None and hasattr(data_loader_train.sampler, "set_epoch"):
                data_loader_train.sampler.set_epoch(epoch)

        train_stats = training.train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args=args, log_writer=log_writer,
            scheduler=scheduler,
        )

        write_log_stats(epoch, train_stats)

        # Save the 'last' checkpoint
        if epoch > args.start_epoch and epoch % args.keep_freq == 0:
            save_model(epoch, str(epoch))

        # Test on multiple datasets
        if (epoch > args.start_epoch and
                args.eval_every > 0 and epoch % args.eval_every == 0):
            # perform at only 0th GPU
            print("[INFO] : Evaluating on test dataset : epoch = ", epoch)
            if global_rank == 0:
                eval_model = model.module if args.distributed else model
                eval_model.eval()
                test_stats = training.evaluate(
                    eval_model, data_loader_val, metric_evaluator,
                    device, epoch, args=args, log_writer=log_writer,
                    visualize=True, visualize_dir=args.output_dir
                )
                write_log_stats_test(epoch, test_stats)

            # Free up GPU memory
            torch.cuda.empty_cache()
            gc.collect()

        # DDP: all ranks must reach the same point; rank 0 must not exit() alone
        if args.distributed:
            torch.distributed.barrier()

    io.save_final_model(args, args.epochs, model_without_ddp)

    if global_rank == 0:
        eval_model = model.module if args.distributed else model
        eval_model.eval()
        test_stats = training.evaluate(
                        eval_model, data_loader_val, metric_evaluator,
                        device, epoch, args=args, log_writer=log_writer,
                        visualize=True, visualize_dir=args.output_dir
                    )
        write_log_stats_test(epoch, test_stats)
    if args.distributed:
        torch.distributed.barrier()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

if __name__ == '__main__':
   main()
