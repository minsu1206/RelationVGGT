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
# import must3r.engine.optimizer as optim
# from must3r.engine.train import build_dataset
from panst3r.datasets.loader import get_data_loader
from must3r.model.blocks.attention import toggle_memory_efficient_attention

# from panst3r import PanSt3R
from panst3r.rfvggt import RelationFieldVGGT
import panst3r.engine.train_rfvggt as training
import panst3r.engine.io as io
from panst3r.logging import *
from panst3r.datasets import *
from panst3r.model import *
from panst3r.criterion import *
from panst3r.utils import get_parameter_groups


LOGGING_PROJECT = 'RelationVGGT'

DRY_RUN_VERB_STATISTIC = False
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
    myargs["relation_decoder"] = parse_obj_config(cfg.model.relation_decoder)
    myargs["predicate_projector"] = parse_obj_config(cfg.model.predicate_projector) if hasattr(cfg.model, 'predicate_projector') else None
    myargs["da3_encoder"] = parse_obj_config(cfg.model.da3_encoder) if hasattr(cfg.model, 'da3_encoder') else None
    myargs["pointmap_encoder"] = parse_obj_config(cfg.model.pointmap_encoder) if hasattr(cfg.model, 'pointmap_encoder') else None
    myargs["input_feat_priors"] = list(cfg.model.input_feat_priors) if hasattr(cfg.model, 'input_feat_priors') else ['2d', '3d']
    myargs["crop_pointmap"] = bool(OmegaConf.select(cfg, "model.crop_pointmap", default=False))
    myargs["criterion"] = parse_obj_config(cfg.training.criterion)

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
            "crop_aug": getattr(dataset_cfg, "crop_aug", False),
            "crop_multiaug": getattr(
                dataset_cfg,
                "crop_multiaug",
                # Auto-default: when crop_aug is on, match SV view count to
                # MV (n_src + n_tgt) so all children emit equal n_views_total
                # and the loader can use the mixed-batch path.
                (int(getattr(opts_cfg, "n_src", 1)) + int(getattr(opts_cfg, "n_tgt", 5)))
                if getattr(dataset_cfg, "crop_aug", False)
                else 0,
            ),
        }
        # Optional dataset-level paths/controls.
        for key in (
            "scene_subdir",
            "image_subdir",
            "parsed_edges_path",
            "id_train_json",
            "edges_per_scene",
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
    # OneCycleLR params
    myargs["pct_start"] = cfg.training.pct_start if hasattr(cfg.training, "pct_start") else 0.15
    # CosineLR params
    # myargs["warmup_epochs"] = cfg.training.warmup_epochs if hasattr(cfg.training, "warmup_epochs") else 5
    # myargs["warmup_lr"] = cfg.training.warmup_lr if hasattr(cfg.training, "warmup_lr") else 0
    # myargs["min_lr"] = cfg.training.min_lr if hasattr(cfg.training, "min_lr") else 1e-6
    myargs["metric"] = parse_obj_config(cfg.metric)
    myargs["eval_every"] = cfg.training.eval_every
    
    return Namespace(**myargs)

@hydra.main(version_base=None, config_path="configs", config_name="relationvggt")
def main(cfg: DictConfig) -> None:
    """
    Train RelationVGGT, e.g.:
      torchrun --nproc_per_node=4 train.py run_name=my_run
      torchrun --nproc_per_node=4 train.py --config-name ablation/attn_ca
    Outputs go to ./outputs/<run_name>/ (training.output_dir in the config).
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
    print("[INFO] : device: ", device)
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

    if DRY_RUN_VERB_STATISTIC:
        from collections import Counter

        def collect_verb_stats(dataset):
            counter = Counter()
            for item in dataset.items:
                rec = dataset.records[item]
                for verb in rec.relations:
                    counter[verb] += 1
            return counter, len(dataset.records)


        def collect_verb_stats_records(dataset):
            counter = Counter()
            for rec in dataset.records:
                for verb in rec.relations:
                    counter[verb] += 1
            return counter, len(dataset.records)


        train_counter, n_train = collect_verb_stats(data_loader_train.dataset)

        val_counter, n_val = None, 0
        if data_loader_val is not None:
            val_counter, n_val = collect_verb_stats(data_loader_val.dataset)

        all_verbs = sorted(set(train_counter) | (set(val_counter) if val_counter else set()))

        header = f"{'Verb':<30} {'Train count':>12} {'Train %':>9} {'Val count':>12} {'Val %':>9}"
        print("\n=== Verb Statistics ===")
        print(header)
        print("-" * len(header))
        for verb in all_verbs:
            tc = train_counter.get(verb, 0)
            vc = val_counter.get(verb, 0) if val_counter else 0
            tp = 100.0 * tc / n_train if n_train > 0 else 0.0
            vp = 100.0 * vc / n_val   if n_val   > 0 else 0.0
            print(f"{verb:<30} {tc:>12d} {tp:>8.2f}% {vc:>12d} {vp:>8.2f}%")
        print("-" * len(header))
        print(f"{'TOTAL':<30} {n_train:>12d} {'100.00%':>9} {n_val:>12d} {'100.00%':>9}")
        print(f"\nTrain records: {n_train}  |  Val records: {n_val}")

        train_counter_r, n_train_r = collect_verb_stats_records(data_loader_train.dataset)

        val_counter_r, n_val_r = None, 0
        if data_loader_val is not None:
            val_counter_r, n_val_r = collect_verb_stats_records(data_loader_val.dataset)

        all_verbs_r = sorted(set(train_counter_r) | (set(val_counter_r) if val_counter_r else set()))

        header_r = f"{'Verb':<30} {'Train count':>12} {'Train %':>9} {'Val count':>12} {'Val %':>9}"
        print("\n=== Verb Statistics (all records) ===")
        print(header_r)
        print("-" * len(header_r))
        for verb in all_verbs_r:
            tc = train_counter_r.get(verb, 0)
            vc = val_counter_r.get(verb, 0) if val_counter_r else 0
            tp = 100.0 * tc / n_train_r if n_train_r > 0 else 0.0
            vp = 100.0 * vc / n_val_r   if n_val_r   > 0 else 0.0
            print(f"{verb:<30} {tc:>12d} {tp:>8.2f}% {vc:>12d} {vp:>8.2f}%")
        print("-" * len(header_r))
        print(f"{'TOTAL':<30} {n_train_r:>12d} {'100.00%':>9} {n_val_r:>12d} {'100.00%':>9}")
        print(f"\nTrain records (all): {n_train_r}  |  Val records (all): {n_val_r}")

        return

    # print('Loading MUSt3R encoder: {:s}'.format(args.must3r_encoder))
    # must3r_encoder = eval(args.must3r_encoder)
    # print('Loading MUSt3R decoder: {:s}'.format(args.must3r_decoder))
    # must3r_decoder = eval(args.must3r_decoder)
    print('Building VGGT encoder: {:s}'.format(args.vggt_encoder))
    vggt_encoder = eval(args.vggt_encoder)
    # print('Building DINO: {:s}'.format(args.dino_encoder))
    # dino_encoder = eval(args.dino_encoder)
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
    
    if args.predicate_projector is not None:
        predicate_projector = eval(args.predicate_projector)
    else:
        predicate_projector = None

    if getattr(args, 'da3_encoder', None) is not None:
        print('Building DA3 encoder: {:s}'.format(args.da3_encoder))
        da3_encoder = eval(args.da3_encoder)
    else:
        da3_encoder = None

    if getattr(args, 'pointmap_encoder', None) is not None:
        print('Building pointmap encoder: {:s}'.format(args.pointmap_encoder))
        pointmap_encoder = eval(args.pointmap_encoder)
    else:
        pointmap_encoder = None

    print('Building metric evaluator: {:s}'.format(args.metric)) # TODO: Implement metric evaluator
    metric_evaluator = eval(args.metric)
    metric_evaluator.negative_canonicals = data_loader_train.dataset.negative_canonicals

    model = RelationFieldVGGT(
        vggt_encoder=vggt_encoder,
        dino_encoder=None, # NO USED ; Generated in the class
        da3_encoder=da3_encoder,
        # panoptic_decoder=panoptic_decoder,
        relation_decoder=relation_decoder,
        predicate_projector=predicate_projector,
        pointmap_encoder=pointmap_encoder,
        input_feat_priors=getattr(args, 'input_feat_priors', ['2d', '3d']),
        crop_pointmap=getattr(args, 'crop_pointmap', False),
        )
    
    model.to(device)

    # Loss function setting
    criterion = eval(args.criterion)
    criterion.deep_supervision = relation_decoder.deep_supervision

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
    if model.da3_encoder is not None:
        model.da3_encoder.requires_grad_(False)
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
        print("[DEBUG] : Using DistributedDataParallel", args.gpu)
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], output_device=args.gpu,
            find_unused_parameters=True, static_graph=False,
            broadcast_buffers=False)
        model_without_ddp = model.module

    param_groups = get_parameter_groups(model_without_ddp, 0, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    # optimizer = torch.optim.SGD(param_groups, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay) # no helpful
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
            # div_factor=10.0,
            # final_div_factor=2.0,
            div_factor=5,
            final_div_factor=1,
        )
    elif args.scheduler == "CosineLR": # based on panst3r code (croco scheduler)
        # LambdaLR.step() is called once per optimizer update (every accum_iter batches),
        # so the lambda receives a step count, not an epoch number.
        warmup_steps = args.warmup_epochs * steps_per_epoch
        decay_steps = max(1, total_steps - warmup_steps)
        warmup_lr_factor = getattr(args, 'warmup_lr', 0) / args.lr
        min_factor = args.min_lr / args.lr

        def lr_lambda(step):
            if step < warmup_steps:
                # linear warmup: warmup_lr -> lr
                t = step / max(1, warmup_steps)
                return warmup_lr_factor + (1.0 - warmup_lr_factor) * t
            else:
                # cosine decay: lr -> min_lr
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
    
    # For dataset debugging
    # sample = data_loader_train.dataset.__getitem__(0)
    # sample_val = data_loader_val.dataset.__getitem__(0)
    # import pdb; pdb.set_trace()
    # data_loader_train.dataset.sanity_check()
    # exit()
    
    # print(len(data_loader_train.dataset))
    # print(len(data_loader_val.dataset))
    # import pdb; pdb.set_trace()
    # exit()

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
        # if epoch > 100:
        #     exit()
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
        # if True:
            # TODO: Implement evaluation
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
