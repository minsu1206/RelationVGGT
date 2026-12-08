# Copyright (C) 2025-present Naver Corporation. All rights reserved.
import os
import sys
import math
from pathlib import Path
from typing import List, Sized
from itertools import chain
import os.path as osp
import numpy as np
import torch
from torch import nn

import croco.utils.misc as dist
# from must3r.engine.train import select_batch
from PIL import Image
import cv2

_SHAPE_DEBUG_COUNTER = 0


def _shape_debug_enabled() -> bool:
    v = os.environ.get("PANST3R_SHAPE_DEBUG", "0").strip().lower()
    return v not in {"0", "false", "off", "no"}


def _shape_debug_max() -> int:
    raw = os.environ.get("PANST3R_SHAPE_DEBUG_MAX", "5").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 5


def _shape_debug_print(stage: str, **shapes) -> None:
    global _SHAPE_DEBUG_COUNTER
    if not _shape_debug_enabled():
        return
    if _SHAPE_DEBUG_COUNTER >= _shape_debug_max():
        return
    rank = os.environ.get("RANK", "0")
    parts = []
    for k, v in shapes.items():
        if v is None:
            parts.append(f"{k}=None")
        elif hasattr(v, "shape"):
            parts.append(f"{k}={tuple(v.shape)}")
        else:
            parts.append(f"{k}={v}")
    print(f"[shape-debug][train][rank={rank}] {stage}: " + ", ".join(parts))
    _SHAPE_DEBUG_COUNTER += 1


def select_batch(device, args, rng, memory_num_views, progress, imgs, true_shape, nimgs):
    to_skip = 0
    to_render = None

    # process it dust3r like, one image at a time, except for initialization
    mem_batches = [memory_num_views]

    return imgs, true_shape, memory_num_views, to_skip, to_render, to_skip, mem_batches

def prepare_batch_to_inputs(batch: List[dict], device: torch.device):
    imgs = batch['images']
    imgs = imgs.to(device)
    nimgs = imgs.shape[1]

    true_shape = batch['true_shape']
    true_shape = true_shape.to(device)  # B, nimgs, 3, H, W

    conditions = {
        's_masks': batch['s_masks'].to(device),
        'o_masks': batch['o_masks'].to(device),
        'predicate_indices_batch': batch['predicate_indices_batch'].to(device),
        'predicate_embeds': batch['predicate_embeds'].to(device),
        'not_none': batch['not_none'].to(device),
        'chosen_view_idx': batch['chosen_view_idx'].to(device),   # (B,)
        'anno_key_batch': batch['anno_key_batch'],
        'verb_label_batch': batch['verb_label_batch'].to(device),
    }
    # Optional crop-diagnosis tensors emitted by ADE20KRelationSingle when crop_aug=True.
    if 'orig_image' in batch:
        conditions['orig_image'] = batch['orig_image'].to(device)            # (B, 3, H, W)
    if 'crop_boxes_norm' in batch:
        conditions['crop_boxes_norm'] = batch['crop_boxes_norm'].to(device)  # (B, n_views, 4)
    if 'is_crop_aug' in batch:
        conditions['is_crop_aug'] = batch['is_crop_aug'].to(device)  # (B,) bool
    # Core shape guards for multiview debugging.
    if imgs.ndim != 5:
        raise ValueError(f"`images` must be (B,N,3,H,W), got shape={tuple(imgs.shape)}")
    if true_shape.ndim != 3:
        raise ValueError(f"`true_shape` must be (B,N,2), got shape={tuple(true_shape.shape)}")
    # if conditions["s_masks"].ndim != 5 or conditions["o_masks"].ndim != 5:
    #     raise ValueError(
    #         f"`s_masks`/`o_masks` must be (B,K,N,H,W), got "
    #         f"s={tuple(conditions['s_masks'].shape)}, o={tuple(conditions['o_masks'].shape)}"
    #     )
    b, n = imgs.shape[:2]
    if true_shape.shape[0] != b or true_shape.shape[1] != n:
        raise ValueError(
            f"`true_shape` batch/view mismatch with images: "
            f"images={tuple(imgs.shape)}, true_shape={tuple(true_shape.shape)}"
        )
    # s_masks / o_masks: (B, N, H, W) for single-pair or (B, K, N, H, W) for multi-pair
    s_view_dim = 2 if conditions["s_masks"].ndim == 5 else 1
    if conditions["s_masks"].shape[0] != b or conditions["s_masks"].shape[s_view_dim] != n:
        raise ValueError(
            f"`s_masks` batch/view mismatch: images={tuple(imgs.shape)}, s_masks={tuple(conditions['s_masks'].shape)}"
        )
    o_view_dim = 2 if conditions["o_masks"].ndim == 5 else 1
    if conditions["o_masks"].shape[0] != b or conditions["o_masks"].shape[o_view_dim] != n:
        raise ValueError(
            f"`o_masks` batch/view mismatch: images={tuple(imgs.shape)}, o_masks={tuple(conditions['o_masks'].shape)}"
        )
    # predicate_embeds: (B, N, dim) for single-pair or (B, K, N, dim) for multi-pair
    pe_view_dim = 2 if conditions["predicate_embeds"].ndim == 4 else 1
    if conditions["predicate_embeds"].shape[0] != b or conditions["predicate_embeds"].shape[pe_view_dim] != n:
        raise ValueError(
            f"`predicate_embeds` batch/view mismatch: images={tuple(imgs.shape)}, "
            f"predicate_embeds={tuple(conditions['predicate_embeds'].shape)}"
        )
    _shape_debug_print(
        "prepare_batch_to_inputs",
        images=imgs,
        true_shape=true_shape,
        s_masks=conditions["s_masks"],
        o_masks=conditions["o_masks"],
        predicate_indices_batch=conditions["predicate_indices_batch"],
        predicate_embeds=conditions["predicate_embeds"],
        not_none=conditions["not_none"],
        verb_label_batch=conditions["verb_label_batch"],
    )
    return imgs, true_shape, conditions, nimgs


def loss_of_one_batch(args, batch: List[dict], model: torch.nn.Module, rng: np.random.Generator,
                      criterion: nn.Module, device: torch.device, progress: float = 1, dtype: torch.dtype = torch.float32, classes: List[str] = None, ret: str = None):

    imgs, true_shape, conditions, nimgs = prepare_batch_to_inputs(batch, device)
    
    import time
    start = time.time() 
    
    with torch.amp.autocast("cuda", dtype=dtype):
        outputs = model(imgs, true_shape, classes, max_bs=args.max_batch_size, conditions=conditions)
        # return # uncomment for debugging inputs
    _shape_debug_print(
        "model_outputs",
        relout=outputs.get("relout") if isinstance(outputs, dict) else None,
        relout_cosine_similarity=outputs.get("relout_cosine_similarity") if isinstance(outputs, dict) else None,
        pointmaps=outputs.get("pointmaps") if isinstance(outputs, dict) else None,
    )
    
    # TODO: implement loss functions and backward pass
    with torch.amp.autocast("cuda", dtype=torch.float32):
        loss, loss_details = criterion(batch, outputs, classes)
    # print("[DEBUG] : one forward-loss pass time elapsed : ", time.time() - start)
    # result = dict(x_out=x_out, loss=(loss, loss_details), relout=relout)
    result = dict(loss=(loss, loss_details))

    return result[ret] if ret else result


def get_dtype(args):
    if getattr(args, 'bf16', False):
        return torch.bfloat16
    if args.amp:
        return torch.bfloat16 if args.amp == 'bf16' else torch.float16
    return torch.float32

def unwrap(m):
    # handles nested wrappers (DDP, DataParallel, etc.)
    return m.module if hasattr(m, "module") else m

def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Sized, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int,
                    loss_scaler, args,
                    log_writer=None,
                    scheduler=None):

    model.train()

    metric_logger = dist.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', dist.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    accum_iter = args.accum_iter

    if hasattr(data_loader, 'dataset') and hasattr(data_loader.dataset, 'set_epoch'):
        data_loader.dataset.set_epoch(epoch)
    bs = getattr(data_loader, 'batch_sampler', None)
    if bs is not None and hasattr(bs, 'set_epoch'):
        bs.set_epoch(epoch)
    elif hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_epoch'):
        data_loader.sampler.set_epoch(epoch)

    optimizer.zero_grad()

    # fix the seed
    seed = args.seed + epoch * dist.get_world_size() + dist.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed=args.seed + epoch)

    # get params
    params = [unwrap(model).relation_decoder.parameters()]
    params = list(chain(*params))
    
    # for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
    for data_iter_step, batch in enumerate(data_loader):
        if batch is None:
            continue
        epoch_f = epoch + data_iter_step / len(data_loader)
        progress = epoch_f / args.epochs

        # classes = data_loader.dataset.classes
        classes = None

        result = loss_of_one_batch(
            args,
            batch,
            model=model,
            rng=rng,
            criterion=criterion,
            progress=progress,
            device=device,
            dtype=args.dtype,
            classes=classes,
        )
        # continue # uncomment for debugging inputs

        loss, loss_details = result['loss']
        loss_value = float(loss.detach().cpu().item())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value), force=True)
            sys.exit(1)

        loss /= accum_iter

        loss_scaler(loss, optimizer,
                    clip_grad=getattr(args, 'clip_grad', None),
                    parameters=params,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()

        del loss
        del batch

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(epoch=epoch_f)
        metric_logger.update(lr=lr)
        metric_logger.update(loss=loss_value)

        # print("[DEBUG] : data_iter_step = ", data_iter_step, " ; accum_iter = ", accum_iter, " ; print_freq = ", args.print_freq)
        # print("[DEBUG] if state = ", (data_iter_step + 1) % accum_iter == 0 and ((data_iter_step + 1) % (accum_iter * args.print_freq)) == 0)
        if len(data_loader) > accum_iter:
            flag = (data_iter_step + 1) % accum_iter == 0 and ((data_iter_step + 1) % (accum_iter * args.print_freq)) == 0
        else:
            flag = True
        
        # if (data_iter_step + 1) % accum_iter == 0 and ((data_iter_step + 1) % (accum_iter * args.print_freq)) == 0:
        # if True:
        if flag:
            loss_value_reduce = dist.all_reduce_mean(loss_value)  # MUST BE EXECUTED BY ALL NODES
            if log_writer is None:
                continue
            log_vals = {
                'train/loss': loss_value_reduce,
                'train/lr': lr,
                'train/iter': epoch_f,
            }
            for name, val in loss_details.items():
                log_vals['train/' + name] = val

            log_writer.log(log_vals, epoch_f)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate_one_batch(model,
                       batch,
                       metric,
                       device,
                       args,
                       visualize=True,
                       visualize_path="",
                       eval_iter=0,
                       classes=None
                       ):
    imgs, true_shape, conditions, nimgs = prepare_batch_to_inputs(batch, device)
    with torch.amp.autocast("cuda", dtype=args.dtype):
        outputs = model(imgs, true_shape, classes, max_bs=args.max_batch_size, conditions=conditions)
        # return # uncomment for debugging inputs
    
    # metric_value = metric(batch, outputs, classes, visualize_path, eval_iter, model)
    
    metric_value = metric.batch_forward(batch, outputs, classes, visualize_path, eval_iter, model)
    non_binary = metric.non_binary
    
    # Legacy
    # if visualize:
    #     visualization = visualize_one_batch(imgs, true_shape, conditions, outputs, classes, visualize_path, eval_iter, non_binary, metric_value=metric_value)
    # else:
    #     visualization = None
    
    return metric_value # dict(metric_name: metric_value)

# Distinct colors for multi-class mask overlay (RGB, uint8) — diverse and easy to tell apart
_MULTICLASS_PALETTE = np.array([
    [230, 25, 75],    # red
    # [60, 180, 75],    # green
    [0, 130, 200],    # blue
    [255, 225, 25],   # yellow
    [245, 130, 48],   # orange
    [145, 30, 180],   # purple
    [70, 240, 240],   # cyan
    [240, 50, 230],   # magenta
    [210, 245, 60],   # lime
    [250, 190, 212],  # pink
    [0, 128, 128],    # teal
    [220, 190, 255],  # lavender
    [170, 110, 40],  # brown
    [255, 250, 200],  # beige
    [128, 0, 0],     # maroon
    [170, 255, 195],  # mint
    [128, 128, 0],   # olive
    [255, 215, 180],  # coral
    [0, 0, 128],     # navy
    [255, 128, 0],   # dark orange
], dtype=np.uint8)


def visualize_one_batch(imgs, true_shape, conditions, outputs, classes, visualize_path, eval_iter, non_binary=True, metric_value=False):
    """
    overlay the predicted mask on the image
    overlay the ground truth mask on the image
    and concatenate them horizontally
    save the result image
    Supports multi-class: when there are several target indices, each class is drawn with a different color.
    """
    import pdb; pdb.set_trace() 
    s_masks = conditions['s_masks'].cpu().numpy() # (B, # ref, # views, H, W)
    o_masks = conditions['o_masks'].cpu().numpy() # (B, # ref, # views, H, W)
    pred_masks = outputs['relout'].cpu() # (B * # ref * # views, H, W) or (B*#ref*#views, C, H, W)
    verb_label_batch_np = conditions['verb_label_batch'].cpu().numpy()  # (B, # ref, # views, H, W)

    multi_class_target_indices = None  # None = binary or single-FG; list = multiple classes to colorize

    if non_binary:
        if pred_masks.ndim == 4:  # (B * # ref * # views, C, H, W)
            verb_flat = conditions['verb_label_batch'].flatten(0, 2).cpu()
            verb_uniques = torch.unique(verb_flat)
            # Exclude background  to get target (foreground) indices
            bg_index = pred_masks.shape[1] - 1
            fg_uniques = verb_uniques[verb_uniques != bg_index]
            
            if len(verb_uniques) < 2:
                raise ValueError(f"Invalid number of unique labels: {len(verb_uniques)}")
            if len(fg_uniques) == 1:
                # Single foreground class: keep binary-style single color
                target_index = fg_uniques.item()
                pred_masks = pred_masks.argmax(dim=1)
                pred_masks = (pred_masks == target_index).float()
            else:
                # Multiple target classes: keep integer class indices and colorize by class
                multi_class_target_indices = fg_uniques.cpu().numpy().astype(np.int32).tolist()
                pred_masks = pred_masks.argmax(dim=1)  # (N, H, W) integer
        else:
            pass
    else:
        if pred_masks.ndim == 4:
            pred_masks = pred_masks.squeeze(dim=1)
        pred_masks = pred_masks.sigmoid()
        pred_masks = (pred_masks > 0.5).float()

    imgs = imgs.cpu().numpy()  # (B, # views, C, H, W)
    true_shape = true_shape.cpu().numpy()

    batch_size, n_ref, n_views, H, W = s_masks.shape
    pred_masks = pred_masks.numpy()
    h, w = pred_masks.shape[-2:]
    use_nearest = multi_class_target_indices is not None  # preserve class indices when resizing
    interp = cv2.INTER_NEAREST if use_nearest else cv2.INTER_LINEAR
    pred_resized = []
    for pred_mask in pred_masks:
        pred_resized.append(cv2.resize(pred_mask, (W, H), interpolation=interp))
    pred_masks = np.stack(pred_resized, axis=0).reshape(batch_size, n_ref, n_views, H, W)
    if use_nearest:
        pred_masks = np.round(pred_masks).astype(np.int32)

    # Resize verb labels to (H, W) if needed for overlay
    vlb = verb_label_batch_np
    if vlb.shape[-2:] != (H, W):
        vlb_resized = []
        for i in range(vlb.shape[0]):
            for j in range(vlb.shape[1]):
                for k in range(vlb.shape[2]):
                    vlb_resized.append(cv2.resize(
                        vlb[i, j, k].astype(np.float32), (W, H),
                        interpolation=cv2.INTER_NEAREST
                    ))
        vlb = np.stack(vlb_resized, axis=0).reshape(batch_size, n_ref, n_views, H, W).astype(np.int32)
    else:
        vlb = vlb.astype(np.int32)

    # overlay
    for b_idx in range(batch_size):
        for ref_idx in range(n_ref):
            anno_key = conditions['anno_key_batch'][ref_idx][b_idx]
            concat_imgs = []
            for view_idx in range(n_views):
                pred_mask = pred_masks[b_idx, ref_idx, view_idx]
                o_mask = o_masks[b_idx, ref_idx, view_idx]
                s_mask = s_masks[b_idx, ref_idx, view_idx]
                verb_label = vlb[b_idx, ref_idx, view_idx]
                img = imgs[b_idx, view_idx]  # (C, H, W)
                
                color_s = np.array([0, 255, 0])
                if multi_class_target_indices is not None:
                    gt_overlay = _overlay_multiclass_mask(img, verb_label, multi_class_target_indices, _MULTICLASS_PALETTE)
                    pred_overlay = _overlay_multiclass_mask(img, pred_mask, multi_class_target_indices, _MULTICLASS_PALETTE)
                else:
                    color_o = np.array([255, 0, 0])
                    pred_overlay = _overlay_mask(img, pred_mask, color_o)
                    gt_overlay = _overlay_mask(img, o_mask, color_o)
                pred_overlay = _overlay_mask(pred_overlay, s_mask, color_s)
                gt_overlay = _overlay_mask(gt_overlay, s_mask, color_s)

                concat_img = np.concatenate([pred_overlay, gt_overlay], axis=0)
                concat_imgs.append(concat_img)
            concat_imgs = np.concatenate(concat_imgs, axis=1)
            concat_imgs = np.asarray(concat_imgs, dtype=np.uint8)
            # concat_img_path = os.path.join(visualize_path, f"b{b_idx}_ref{n_ref}_view{n_views}_{anno_key}_{metric_value['mIOU']:0.3f}.png")
            concat_img_path = os.path.join(visualize_path, f"mIOU{metric_value['mIOU']:0.3f}_iter{eval_iter:03d}_b{b_idx}_{anno_key}_.png")
            Image.fromarray(concat_imgs).save(concat_img_path)

def _overlay_multiclass_mask(img, mask, target_indices, palette):
    """
    Overlay a multi-class integer mask on image; each target index gets a color from palette.
    mask: (H, W) int array of class indices.
    target_indices: list of class indices to visualize.
    palette: (K, 3) uint8 array; use palette[i % len(palette)] for target_indices[i].
    """
    mask_np = np.asarray(mask)
    if mask_np.ndim == 3:
        mask_np = mask_np.squeeze()
    if img.shape[0] == 3:
        img = img.transpose(1, 2, 0)
    out = img.copy()
    alpha = 0.5
    n_colors = len(palette)
    
    for i, idx in enumerate(target_indices):
        mask_bool = (mask_np == idx)
        if not np.any(mask_bool):
            continue
        color = palette[i % n_colors]
        # if out.dtype == np.float32 or out.dtype == np.float64:
        #     color = color.astype(out.dtype) / 255.0
        out[mask_bool] = (1 - alpha) * out[mask_bool] + alpha * color
    
    return out


def _overlay_mask(img, mask, color):
    """Overlay a mask on image with transparency 0.5. Original image preserved outside mask."""
    mask_np = np.asarray(mask)
    if hasattr(mask, "detach"):
        mask_np = mask.detach().cpu().numpy()
    if mask_np.ndim == 3:
        mask_np = mask_np.squeeze()
    mask_bool = (mask_np > 0) if mask_np.dtype != np.bool_ else mask_np

    if img.shape[0] == 3:
        img = img.transpose(1, 2, 0)

    # Build colored overlay (mask region = color, rest = 0), then blend with image
    # FIXME:
    combined_overlay = np.zeros_like(img)
    combined_overlay[mask_bool] = np.asarray(color, dtype=img.dtype)
    alpha = 0.5
    out = img.copy()
    color = color.reshape(1, 1, -1)
    out[mask_bool] = (1 - alpha) * img[mask_bool] + alpha * color
    return out

def evaluate(model,
             data_loader: Sized,
             metric, # TODO: Implement metric evaluator
             device: torch.device,
             epoch: int,
             args,
             log_writer=None,
             visualize=True,
             visualize_dir="",
             suffix=""
             ):
    model.eval()
    
    metric_logger = dist.MetricLogger(delimiter="  ")
    metric_logger.add_meter('loss', dist.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    header = 'Test:'
    metric_values = {name:[] for name in metric.metric_names}
    
    if len(data_loader) == 0:
        import pdb; pdb.set_trace()
        raise ValueError("Data loader is empty")
    
    if type(epoch) == int:
        visualize_path_epoch = osp.join(visualize_dir, f"eval_epoch{epoch:03d}")
    else:
        visualize_path_epoch = osp.join(visualize_dir, f"eval_epoch-{epoch}")
    visualize_path_epoch += suffix
    os.makedirs(visualize_path_epoch, exist_ok=True)
    for eval_iter, batch in enumerate(data_loader):
        if batch is None:
            continue
        # visualize_path = osp.join(visualize_path_epoch, f"iter{eval_iter:03d}")
        visualize_path = visualize_path_epoch
        os.makedirs(visualize_path, exist_ok=True)
        
        with torch.no_grad():
            metric_value = evaluate_one_batch(model,
                                            batch,
                                            metric,
                                            device,
                                            args,
                                            visualize,
                                            visualize_path,
                                            eval_iter)
            for name, value in metric_value.items():
                metric_values[name].append(value)
        # Explicitly drop eval temporaries before next iteration.
        del metric_value
        del batch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    metric_values = {name: torch.tensor(values).mean().item() for name, values in metric_values.items()}
    return metric_values