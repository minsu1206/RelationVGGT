# Copyright (C) 2025-present Naver Corporation. All rights reserved.
import os
import torch
from dust3r.losses import MultiLoss
import numpy as np

from .matcher import point_sample
import torch.nn.functional as F

_SHAPE_DEBUG_COUNTER = 0


def _warn_nan(name: str, t: torch.Tensor) -> None:
    """Warn when NaN or Inf is detected in a tensor (for debugging gradient explosions)."""
    n_nan = torch.isnan(t).sum().item()
    n_inf = torch.isinf(t).sum().item()
    if n_nan > 0 or n_inf > 0:
        rank = os.environ.get("RANK", "0")
        print(f"[NaN-guard][rank={rank}] {name}: nan={n_nan} inf={n_inf} shape={tuple(t.shape)}")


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
    print(f"[shape-debug][loss][rank={rank}] {stage}: " + ", ".join(parts))
    _SHAPE_DEBUG_COUNTER += 1

def _to_binary_float(x: torch.Tensor) -> torch.Tensor:
    # gt가 {0,1} 또는 {0,255} 등일 수 있으니 binary로 정규화
    return (x > 0).float()


def _as_logits(pred: torch.Tensor, pred_is_logits: bool, eps: float = 1e-6) -> torch.Tensor:
    if pred_is_logits:
        return pred
    # pred가 확률이면 logit으로 변환 (권장하진 않지만 fallback)
    pred = pred.clamp(eps, 1 - eps)
    return torch.log(pred / (1 - pred))


def _flatten_predicate_indices(valid_indices: torch.Tensor) -> torch.Tensor:
    """
    Normalize predicate index tensor to (B*..., M):
    - (B, K, N, M) -> (B*K*N, M)
    - (B, N, M)    -> (B*N, M)
    - (B, M)       -> (B, M)
    """
    if valid_indices.ndim == 4:
        flat = valid_indices.flatten(0, 2)
        _shape_debug_print("flatten_predicate_indices", input=valid_indices, output=flat)
        return flat
    if valid_indices.ndim == 3:
        flat = valid_indices.flatten(0, 1)
        _shape_debug_print("flatten_predicate_indices", input=valid_indices, output=flat)
        return flat
    if valid_indices.ndim == 2:
        _shape_debug_print("flatten_predicate_indices", input=valid_indices, output=valid_indices)
        return valid_indices
    raise ValueError(f"`predicate_indices_batch` must be 2D/3D/4D, got {tuple(valid_indices.shape)}")


def _flatten_gt_masks(gt_masks: torch.Tensor) -> torch.Tensor:
    """
    Normalize GT masks to (B*..., H, W):
    - (B, K, N, H, W) -> (B*K*N, H, W)
    - (B, N, H, W)    -> (B*N, H, W)
    - (B, H, W)       -> (B, H, W)
    """
    if gt_masks.ndim == 5:
        flat = gt_masks.flatten(0, 2)
        _shape_debug_print("flatten_gt_masks", input=gt_masks, output=flat)
        return flat
    if gt_masks.ndim == 4:
        flat = gt_masks.flatten(0, 1)
        _shape_debug_print("flatten_gt_masks", input=gt_masks, output=flat)
        return flat
    if gt_masks.ndim == 3:
        _shape_debug_print("flatten_gt_masks", input=gt_masks, output=gt_masks)
        return gt_masks
    raise ValueError(f"`gt_masks` must be 3D/4D/5D, got {tuple(gt_masks.shape)}")

# TODO: Re-implement when multi-view setting ; Refer to mvggt/models/loss.py
def _dice_loss_from_logits(logits: torch.Tensor, targets: torch.Tensor, channel_weight=None, eps: float = 1e-6, reduction="mean"):
    """
    logits, targets: (B, K, ...) aligned
    channel_weight: None or (K,) or (B,K) float/bool (ignored when reduction="none")
    reduction: "mean" -> scalar (global dice over spatial); "none" -> per-pixel loss (B, K, H*W)
    """
    probs = torch.sigmoid(logits)
    targets = targets.float()

    B, K = probs.shape[:2]
    probs_f = probs.reshape(B, K, -1)
    targ_f = targets.reshape(B, K, -1)

    if reduction == "none":
        # Per-pixel (element-wise) soft dice: dice_i = (2*p*t + eps)/(p + t + eps)
        inter = probs_f * targ_f                             # (B, K, L)
        denom = probs_f + targ_f                             # (B, K, L)
        dice_per_pixel = (2 * inter + eps) / (denom + eps)   # (B, K, L)
        return 1.0 - dice_per_pixel                         # (B, K, H*W)

    # Global dice per (B, K): (2*sum(p*t))/(sum(p)+sum(t))
    inter = (probs_f * targ_f).sum(-1)                   # (B, K)
    denom = probs_f.sum(-1) + targ_f.sum(-1)            # (B, K)
    dice = (2 * inter + eps) / (denom + eps)             # (B, K)
    loss = 1.0 - dice                                    # (B, K)
    loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0)

    if channel_weight is None:
        return loss.mean()

    w = channel_weight
    if w.dim() == 1:
        w = w.view(1, K).expand(B, K)
    w = w.float().to(loss.device)

    denom_w = w.sum().clamp_min(1.0)
    return (loss * w).sum() / denom_w

# It's based on softmax
# m-dice
def _multiclass_dice_loss_from_logits(
    logits: torch.Tensor,          # (B,C,H,W)
    target: torch.Tensor,          # (B,H,W) long
    num_classes: int,
    ignore_index: int | None = None,
    class_weight: torch.Tensor | None = None,  # (C,) or (B,C)
    eps: float = 1e-6,
    reduction: str = "mean",
):
    probs = F.softmax(logits, dim=1)  # (B,C,H,W)
    B, C = probs.shape[:2]
    
    if ignore_index is None:
        valid = (target >= 0) & (target < num_classes)
        target_clamped = target.clone()
        target_clamped[~valid] = 0  # placeholder for one_hot
    else:
        valid = (target != ignore_index) & (target >= 0) & (target < num_classes)
        target_clamped = target.clone()
        target_clamped[~valid] = 0  # placeholder label for one_hot

    # F.one_hot requires indices in [0, num_classes-1]; out-of-range would trigger CUDA assert
    target_clamped = target_clamped.clamp(0, num_classes - 1)
    target_long = target_clamped.long()
    onehot = F.one_hot(target_long, num_classes=num_classes).permute(0, 3, 1, 2).float().squeeze(2)  # (B,C,H,W)
    valid_f = valid

    probs = probs * valid_f
    onehot = onehot * valid_f

    probs_f = probs.reshape(B, C, -1)
    onehot_f = onehot.reshape(B, C, -1)
    inter = (probs_f * onehot_f).sum(-1)                 # (B,C)
    denom = probs_f.sum(-1) + onehot_f.sum(-1)           # (B,C)
    dice = (2 * inter + eps) / (denom + eps)             # (B,C)
    loss = 1.0 - dice                                    # (B,C)

    if reduction == "none":
        # Per-pixel dice loss for debugging: at each pixel, 1 - (2*p*t+eps)/(p+t+eps) for target class
        target_flat = target_clamped.reshape(B, -1).long()  # (B, L)
        idx = target_flat.unsqueeze(1)  # (B, 1, L)
        pred_p = probs_f.gather(1, idx).squeeze(1)   # (B, L)
        true_p = onehot_f.gather(1, idx).squeeze(1)  # (B, L)
        dice_per_pixel = (2.0 * pred_p * true_p + eps) / (pred_p + true_p + eps)
        loss_per_pixel = 1.0 - dice_per_pixel  # (B, L)
        valid_flat = valid.reshape(B, -1)
        out = torch.zeros_like(loss_per_pixel)
        out[valid_flat] = loss_per_pixel[valid_flat]
        return out

    if class_weight is None:
        return loss.mean()

    w = class_weight
    if w.dim() == 1:
        w = w.view(1, C).expand(B, C)
    w = w.float()
    return (loss * w).sum() / w.sum().clamp_min(1.0)

def _sigmoid_focal_loss_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    channel_weight=None,
    eps: float = 1e-6,
):
    """
    logits, targets: (B, K, ...) aligned
    channel_weight: None or (K,) or (B,K)
    """
    targets = targets.float()

    # per-element BCE
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)
    modulating = (1 - p_t).pow(gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * modulating * ce
    else:
        loss = modulating * ce

    B, K = loss.shape[:2]
    loss = loss.reshape(B, K, -1).mean(-1)  # (B,K): spatial 평균 후 channel 단위로

    if channel_weight is None:
        return loss.mean()

    w = channel_weight
    if w.dim() == 1:
        w = w.view(1, K).expand(B, K)
    w = w.float()

    denom_w = w.sum().clamp_min(1.0)
    return (loss * w).sum() / denom_w

def _bce_loss_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Binary cross-entropy from logits.
    logits, targets: (B, 1, ...) aligned; targets in [0, 1].
    """
    targets = targets.float()
    return F.binary_cross_entropy_with_logits(logits, targets, reduction="mean")


def _cross_entropy_loss_from_logits(
        logits: torch.Tensor,
        targets: torch.Tensor,
        eps: float = 1e-6,
        ignore_index: int | None = -1,
        reduction: str = "mean",
    ):
    # logits (B, C, N), targets (B, N); targets must be long and in [0, C-1] or ignore_index
    targets_ = targets.squeeze().long().to(logits.device)
    C = logits.shape[1]
    if ignore_index is not None:
        invalid = (targets_ < 0) | (targets_ >= C)
        targets_ = targets_.clone()
        targets_[invalid] = ignore_index
    loss = F.cross_entropy(logits, targets_, reduction=reduction, ignore_index=ignore_index)
    # print("[DEBUG] : ce loss = ", loss.mean())
    return loss

def softmax_focal_loss(
    logits: torch.Tensor,  # (B, C, H, W) or (B, C, N)
    targets: torch.Tensor,  # (B, H, W) or (B, N), long
    gamma: float = 2.0,
    alpha: torch.Tensor | float | None = None,  # None, scalar, or (C,) per-class
    ignore_index: int = -1,
    reduction: str = "mean",
) -> torch.Tensor:
    """Focal loss over logits with optional per-class alpha and ignore index."""
    if logits.dim() == 4:
        B, C, H, W = logits.shape
        logits_ = logits.view(B, C, -1)
        targets_ = targets.view(B, -1)
    else:
        logits_ = logits
        targets_ = targets

    targets_ = targets_.long()
    valid = targets_ != ignore_index
    if not valid.any():
        return logits_.sum() * 0.0

    logp = F.log_softmax(logits_, dim=1)
    # Safe gather: use 0 for ignored positions (masked out later)
    targets_gather = targets_.clamp_min(0).unsqueeze(1)
    logp_t = logp.gather(1, targets_gather).squeeze(1)

    p_t = logp_t.exp()
    focal = (1.0 - p_t).pow(gamma)

    if alpha is None:
        alpha_t: float | torch.Tensor = 1.0
    elif isinstance(alpha, (float, int)):
        alpha_t = float(alpha)
    else:
        alpha = alpha.to(device=logits_.device, dtype=logits_.dtype)
        # alpha is (C,); targets_ is (B, N). Flatten for gather then reshape to logp_t.
        flat_targets = targets_.clamp_min(0).view(-1)
        alpha_t = alpha.gather(0, flat_targets).view_as(logp_t)

    loss_full = -alpha_t * focal * logp_t  # (B, N)

    if reduction == "mean":
        return loss_full[valid].mean()
    if reduction == "sum":
        return loss_full[valid].sum()
    else:
        # "none": return (B, N) with zeros at invalid for per-pixel slicing (e.g. fg/bg)
        out = torch.zeros_like(loss_full)
        out[valid] = loss_full[valid]
        return out

def get_iou_score(pred: torch.Tensor, gt: torch.Tensor):
    """
    pred: (N, H, W) float or long; treated as binary (threshold 0.5 if float)
    gt: (N, H, W) float or long; treated as binary (threshold 0.5 if float)
    """
    if pred.is_floating_point() or gt.is_floating_point():
        pred_bin = (pred > 0.5).float()
        gt_bin = (gt > 0.5).float()
        intersection = (pred_bin * gt_bin).sum()
        union = pred_bin.sum() + gt_bin.sum() - intersection
    else:
        intersection = (pred & gt).float().sum()
        union = (pred | gt).float().sum()
    if union <= 0:
        return pred.new_tensor(0.0)
    return intersection / union

# TODO:
def get_iou_score_from_logits(pred: torch.Tensor, gt: torch.Tensor):
    """
    pred: (B, H, W) logits ; already softmaxed in logits.
    gt: (B, H, W) multi-class labels
    """
    pass
    
def multi_sigmoid_loss(
    pred_logits: torch.Tensor,  # (B, C, HW)
    gt_masks: torch.Tensor,       # (B, 1, HW)
    conditions: dict,
):
    valid_indices = conditions["predicate_indices_batch"]

    B, C, HW = pred_logits.shape
    valid_indices = _flatten_predicate_indices(valid_indices)  # (B*, K), padded with -1
    _, K = valid_indices.shape

    valid_mask = (valid_indices != -1)          # (B, K)
    safe_indices = valid_indices.clamp(min=0)   # (B, K)

    sliced_logits = pred_logits.gather(
        dim=1,
        index=safe_indices.unsqueeze(-1).expand(-1, -1, HW).to(pred_logits.device)
    )  # (B, K, HW)
    _warn_nan("multi_sigmoid_loss/sliced_logits", sliced_logits)
    sliced_logits = torch.nan_to_num(sliced_logits, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)

    gt_masks_expanded = gt_masks.expand(-1, K, -1).float()  # (B, K, HW)
    bg_index = C - 1
    gt_binary_expanded = (gt_masks_expanded != bg_index).float()

    loss = F.binary_cross_entropy_with_logits(sliced_logits, gt_binary_expanded, reduction="none")  # (B, K, HW)
    loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0)

    loss = loss.mean(dim=-1)                    # (B, K)
    loss = loss * valid_mask.float().to(pred_logits.device)

    num_valid = valid_mask.sum().clamp_min(1)
    return loss.sum() / num_valid.float()

def multi_dice_loss(
    pred_logits: torch.Tensor,  # (B, C, HW)
    gt_masks: torch.Tensor,       # (B, 1, HW)
    conditions: dict,
    ):
    B, C, HW = pred_logits.shape
    valid_indices = conditions["predicate_indices_batch"]  # (B, K), padded with -1
    valid_indices = _flatten_predicate_indices(valid_indices)  # (B*, K), padded with -1
    _, K = valid_indices.shape
    
    valid_mask = (valid_indices != -1)         # (B, K)
    safe_indices = valid_indices.clamp(min=0)  # (B, K)
    sliced_logits = pred_logits.gather(
        dim=1,
        index=safe_indices.unsqueeze(-1).expand(-1, -1, HW).to(pred_logits.device)
    )  # (B, K, HW)
    _warn_nan("multi_dice_loss/sliced_logits", sliced_logits)
    sliced_logits = torch.nan_to_num(sliced_logits, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)

    gt_masks_expanded = gt_masks.expand(-1, K, -1).float().to(pred_logits.device)  # (B, K, HW)
    bg_index = C - 1
    gt_binary_expanded = (gt_masks_expanded != bg_index).float()  # (B, K, HW)

    return _dice_loss_from_logits(sliced_logits, gt_binary_expanded, channel_weight=valid_mask)



def multi_sigmoid_focal_loss(
    pred_logits: torch.Tensor,  # (B, C, HW)
    gt_masks: torch.Tensor,       # (B, 1, HW)
    conditions: dict,
    alpha: float = 0.75,
    gamma: float = 2.0,
):
    valid_indices = conditions["predicate_indices_batch"]  # (B, K), padded with -1

    B, C, HW = pred_logits.shape
    valid_indices = _flatten_predicate_indices(valid_indices)  # (B*, K), padded with -1
    _, K = valid_indices.shape

    valid_mask = (valid_indices != -1)         # (B, K)
    safe_indices = valid_indices.clamp(min=0)  # (B, K), only for gather

    sliced_logits = pred_logits.gather(
        dim=1,
        index=safe_indices.unsqueeze(-1).expand(-1, -1, HW).to(pred_logits.device)
    )  # (B, K, HW)

    gt_masks_expanded = gt_masks.expand(-1, K, -1).float().to(pred_logits.device)  # (B, K, HW)
    bg_index = C -1
    gt_binary_expanded = (gt_masks_expanded != bg_index).float()

    # BCE with logits
    bce = F.binary_cross_entropy_with_logits(
        sliced_logits,
        gt_binary_expanded,
        reduction="none",
    )  # (B, K, HW)

    # focal modulation
    prob = torch.sigmoid(sliced_logits)
    p_t = prob * gt_binary_expanded + (1.0 - prob) * (1.0 - gt_binary_expanded)
    focal_factor = (1.0 - p_t).pow(gamma)

    loss = bce * focal_factor

    # alpha balancing
    if alpha >= 0:
        alpha_t = alpha * gt_binary_expanded + (1.0 - alpha) * (1.0 - gt_binary_expanded)
        loss = alpha_t * loss

    # average over pixels first
    loss = loss.mean(dim=-1)   # (B, K)

    # ignore padded predicate slots
    loss = loss * valid_mask.float().to(loss.device)

    num_valid = valid_mask.sum().clamp_min(1)
    return loss.sum() # to scaling up...
    # import pdb; pdb.set_trace()
    # return loss.sum() / num_valid.float().to(loss.device)

def multi_mask_softmax_loss(
    pred_logits: torch.Tensor,
    gt_bin: torch.Tensor,
    conditions: dict,
    ignore_index: int = -100,
):
    """
    pred_logits: (B, C, HW)
    gt_bin:      (B, 1, HW)   binary mask
    conditions['predicate_indices_batch']: (B, K), padded with -1

    Assumption:
        - background channel index is conditions['bg_index'] if provided
        - otherwise bg_index = 0

    For each valid positive predicate p:
        - exclude all other positive predicates from the softmax
        - keep p, bg, and all non-positive channels
        - target:
            * gt_bin == 1  -> class p
            * gt_bin == 0  -> background
        - compute CE
        - optionally downweight background pixels by 1 / (#valid positives in that sample)

    Returns:
        scalar loss
    """
    valid_indices = _flatten_predicate_indices(conditions["predicate_indices_batch"]).to(pred_logits.device)  # (B*, K)
    B, C, HW = pred_logits.shape
    _, K = valid_indices.shape

    gt = gt_bin.squeeze(1).long()   # (B, HW)

    term_valid = (valid_indices != -1)         # (B, K)
    safe_indices = valid_indices.clamp(min=0)  # (B, K)

    # (B, C): which classes are active predicates for each sample
    pos_mask = torch.zeros(B, C, dtype=torch.bool, device=pred_logits.device)
    pos_mask.scatter_(1, safe_indices, term_valid)

    # (B, K, C): keep non-active classes + current predicate
    keep_mask = (~pos_mask).unsqueeze(1).expand(B, K, C).clone()
    keep_mask.scatter_(2, safe_indices.unsqueeze(-1), True)

    # invalid padded terms: keep all classes, will ignore later anyway
    keep_mask = torch.where(
        term_valid.unsqueeze(-1),
        keep_mask,
        torch.ones_like(keep_mask),
    )

    # mask removed classes from softmax denominator
    masked_logits = pred_logits.unsqueeze(1).expand(B, K, C, HW).clone()
    masked_logits = masked_logits.masked_fill(~keep_mask.unsqueeze(-1), -1e9)

    gt_expand = gt.unsqueeze(1).expand(B, K, HW)                    # (B, K, HW)
    current_expand = safe_indices.unsqueeze(-1).expand(B, K, HW)    # (B, K, HW)

    # for each pixel, is its GT class one of the active predicates?
    gt_is_active = pos_mask.gather(1, gt.clamp(0, C - 1))           # (B, HW)
    gt_is_active = gt_is_active.unsqueeze(1).expand(B, K, HW)       # (B, K, HW)

    # ignore GT pixels that belong to another active predicate
    ignore_pixels = gt_is_active & (gt_expand != current_expand)

    # padded terms: ignore everything
    ignore_pixels = ignore_pixels | (~term_valid).unsqueeze(-1)

    target = gt_expand.clone()
    target[ignore_pixels] = ignore_index

    loss = F.cross_entropy(
        masked_logits.reshape(B * K, C, HW),
        target.reshape(B * K, HW),
        reduction="none",
        ignore_index=ignore_index,
    ).reshape(B, K, HW)

    valid_pixel = (target != ignore_index)
    loss_per_term = (loss * valid_pixel).sum(dim=-1) / valid_pixel.sum(dim=-1).clamp_min(1)  # (B, K)

    loss_per_term = loss_per_term * term_valid.float()
    num_valid_terms = term_valid.sum().clamp_min(1)

    return loss_per_term.sum() / num_valid_terms.float()

# TODO: mulit-mask-softmax-focal-loss

class RelationLoss(MultiLoss):
    """
    Aligned binary/multiclass segmentation supervision:
      relation_loss = relation_loss_weight * (mask_weight * focal + dice_weight * dice + ... + focal_weight * softmax_focal)
    Uses self.focal_alpha, self.focal_gamma for focal losses and self.focal_weight for the softmax focal term.
    """
    def __init__(
        self,
        relation_loss_weight: float = 1.0,
        loss_funcs: list = None,
        mask_weight: float = 20.0,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        m_dice_weight: float = 1.0,
        focal_weight: float = 1.0,
        focal_alpha: float = 1.0,
        focal_gamma: float = 2.0,
        pred_is_logits: bool = True,
        deep_supervision: bool = False,
        dec_layers: int = 6,   # deep supervision 시 aux_outputs 개수와 맞추는 용
        deep_supervision_loss_weight: float = 1.0,
        num_points: int = 12288,
        downsample: bool = False,
        close_vocab: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        if loss_funcs is None:
            loss_funcs = ['mask', 'dice']
        self.relation_loss_weight = relation_loss_weight
        self.loss_funcs = loss_funcs
        self.mask_weight = mask_weight
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.m_dice_weight = m_dice_weight
        self.focal_weight = focal_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.pred_is_logits = pred_is_logits
        self.deep_supervision = deep_supervision
        self.dec_layers = dec_layers
        self.deep_supervision_loss_weight = deep_supervision_loss_weight
        self.eps = eps
        self.num_points = num_points
        self.downsample = downsample
        self.close_vocab = close_vocab

    def get_name(self):
        return "RelationLoss()"

    def get_conf_log(self, x):
        return x, torch.log(x)

    @staticmethod
    def _resize_gt(gt_masks: torch.Tensor, target_hw: tuple) -> torch.Tensor:
        """Resize GT masks (B, H, W) to target_hw using nearest interpolation.
        Preserves dtype — safe for both float binary masks and long class-index maps."""
        H, W = target_hw
        if gt_masks.shape[-2:] == (H, W):
            return gt_masks
        orig_dtype = gt_masks.dtype
        gt_4d = gt_masks.float().unsqueeze(1)            # (B, 1, H_src, W_src)
        gt_4d = F.interpolate(gt_4d, size=(H, W), mode='nearest')
        return gt_4d.squeeze(1).to(orig_dtype)           # (B, H, W)

    def _compute_one(self, pred_masks, gt_masks, channel_mask=None, conditions:dict=None):
        """
        pred_masks: (B,K,H,W) or (B,K,...) logits or probs
        gt_masks:   (B,K,H,W) or (B,K,...) binary; may have different H,W than pred (resolved via point sampling).
        """
        
        pred_logits = _as_logits(pred_masks, self.pred_is_logits, eps=self.eps)
        # gt_bin = _to_binary_float(gt_masks)
        gt_bin = gt_masks.float()
        _shape_debug_print(
            "relation_loss_compute_one_input",
            pred_masks=pred_masks,
            pred_logits=pred_logits,
            gt_masks=gt_masks,
            gt_bin=gt_bin,
            channel_mask=channel_mask,
        )
        
        B, K = pred_logits.shape[:2]
        if channel_mask is not None:
            if channel_mask.dim() == 1 and channel_mask.numel() != K:
                raise ValueError(f"RelationLoss: output_mask shape {channel_mask.shape} incompatible with K={K}")
            if channel_mask.dim() == 2 and (channel_mask.shape[0] != B or channel_mask.shape[1] != K):
                raise ValueError(f"RelationLoss: output_mask shape {channel_mask.shape} incompatible with (B,K)=({B},{K})")

        if len(gt_bin.shape) == 3:
            gt_bin = gt_bin.unsqueeze(1)  # (N, H, W) -> (N, 1, H, W)
            
        if len(pred_logits.shape) == 3:
            pred_logits = pred_logits.unsqueeze(1)  # (N, H, W) -> (N, 1, H, W)

        loss_mask = torch.tensor(0.0, device=pred_logits.device)
        loss_dice = torch.tensor(0.0, device=pred_logits.device)
        loss_ce = torch.tensor(0.0, device=pred_logits.device)
        loss_m_dice = torch.tensor(0.0, device=pred_logits.device)
        loss_focal = torch.tensor(0.0, device=pred_logits.device)
        
        if self.downsample:
            # apply F.interpolate to GT to match pred_logits shape
            gt_bin = F.interpolate(gt_bin, size=pred_logits.shape[-2:], mode='nearest')
            _shape_debug_print("relation_loss_downsampled_gt", gt_bin=gt_bin, pred_logits=pred_logits)
        
        # Mismatched resolution: use point sampling (F.grid_sample) so pred and GT can differ in H,W
        if pred_logits.shape != gt_bin.shape and self.num_points > 0:
            # Random point coords in [0,1] x [0,1] (no uncertainty_func)
            
            point_coords = torch.rand(
                B, self.num_points, 2,
                device=pred_logits.device,
                dtype=pred_logits.dtype,
            )
            
            pred_sampled = point_sample(
                pred_logits, point_coords, align_corners=False
            )   # (B, K, num_points)
            
            gt_sampled = point_sample(
                gt_bin, point_coords, align_corners=False
            )   # (B, K, num_points)

            for loss_func in self.loss_funcs:
                if loss_func == 'mask':
                    loss_mask = _sigmoid_focal_loss_from_logits(
                        pred_sampled, gt_sampled, alpha=self.focal_alpha, gamma=self.focal_gamma,
                        channel_weight=channel_mask, eps=self.eps
                    )
                elif loss_func == 'dice':
                    loss_dice = _dice_loss_from_logits(
                        pred_sampled, gt_sampled, channel_weight=channel_mask, eps=self.eps
                    )
                elif loss_func == 'ce':
                    loss_ce = _cross_entropy_loss_from_logits(
                        pred_sampled, gt_sampled
                    )
                elif loss_func == 'm-dice':
                    loss_m_dice = _multiclass_dice_loss_from_logits(
                        pred_sampled, gt_sampled, num_classes=K, eps=self.eps
                    )
        else:
            pred_logits = pred_logits.reshape(B, K, -1)
            gt_bin = gt_bin.reshape(B, 1, -1)
            _shape_debug_print(
                "relation_loss_flatten_branch",
                pred_logits=pred_logits,
                gt_bin=gt_bin,
            )
            
            for loss_func in self.loss_funcs:
                if loss_func == 'mask':
                    loss_mask = _sigmoid_focal_loss_from_logits(
                        pred_logits, gt_bin, alpha=self.focal_alpha, gamma=self.focal_gamma,
                        channel_weight=channel_mask, eps=self.eps
                    )
                elif loss_func == 'dice':
                    raise NotImplementedError("Dice loss for same-resolution pred/GT is not implemented yet; need to handle ignore_index and channel_weight properly.")
                    # loss_dice = _dice_loss_from_logits(
                    #     pred_logits, gt_bin, channel_weight=channel_mask, eps=self.eps
                    # )
                elif loss_func == 'ce':
                    loss_ce = _cross_entropy_loss_from_logits(pred_logits, gt_bin)
                elif loss_func == 'm-dice':
                    loss_m_dice = _multiclass_dice_loss_from_logits(pred_logits, gt_bin, num_classes=K, eps=self.eps)
                elif loss_func == 'focal':
                    # softmax focal: alpha/gamma from RelationLoss; targets (B, L) class indices
                    # explicitly downweight BG pixels
                    bg_idx = K - 1
                    alpha = self.focal_alpha * torch.ones(K, device=pred_logits.device)
                    alpha[bg_idx] = self.focal_alpha * 1 / (K - 1)
                    loss_focal = softmax_focal_loss(
                        pred_logits,
                        gt_bin.squeeze(1).long(),
                        alpha=alpha,
                        gamma=self.focal_gamma,
                    )
                elif loss_func == 'multi-sigmoid':
                    loss_multi_sigmoid = multi_sigmoid_loss(
                        pred_logits,
                        gt_bin,
                        conditions=conditions)
                elif loss_func == 'multi-dice':
                    loss_multi_dice = multi_dice_loss(
                        pred_logits,
                        gt_bin,
                        conditions=conditions)
                elif loss_func == 'multi-mask-softmax':
                    # TODO: Implement multi-mask-softmax loss
                    loss_multi_mask_softmax = multi_mask_softmax_loss(
                        pred_logits,
                        gt_bin,
                        conditions=conditions)
                elif loss_func == 'multi-sigmoid-focal':
                    loss_multi_sigmoid_focal = multi_sigmoid_focal_loss(
                        pred_logits,
                        gt_bin,
                        conditions=conditions,
                        alpha=self.focal_alpha,
                        gamma=self.focal_gamma)

        total = 0.0
        for loss_func in self.loss_funcs:
            if loss_func == 'mask':
                total += self.mask_weight * loss_mask
            elif loss_func == 'dice':
                total += self.dice_weight * loss_dice
            elif loss_func == 'ce':
                total += self.ce_weight * loss_ce
            elif loss_func == 'm-dice':
                total += self.m_dice_weight * loss_m_dice
            elif loss_func == 'focal':
                total += self.focal_weight * loss_focal
            elif loss_func == 'multi-sigmoid':
                total += self.mask_weight * loss_multi_sigmoid
            elif loss_func == 'multi-mask-softmax':
                total += self.mask_weight * loss_multi_mask_softmax
            elif loss_func == 'multi-sigmoid-focal':
                total += self.mask_weight * loss_multi_sigmoid_focal
            elif loss_func == 'multi-dice':
                total += self.m_dice_weight * loss_multi_dice

        # Inspection (per RelationMMLoss): per-pixel loss, slice by fg/bg (only when same resolution)
        loss_aux_pkg = {}

        # TODO: Update inspection code ... outdated (03/27)
        # if pred_logits.dim() == 3:
        #     # Full-resolution branch: pred_logits (B, K, L), gt_bin (B, 1, L)
        #     with torch.no_grad():
        #         target = gt_bin.clone().squeeze(1).long()  # (B, L)
        #         pred = pred_logits.argmax(1)  # (B, L)
        #         bg_idx = K - 1
        #         bg = (target == bg_idx)
        #         fg = ~bg
        #         valid = (target >= 0) & (target < K)

        #         # Fractions
        #         gt_hist = torch.bincount(target[valid].reshape(-1), minlength=K).float()
        #         pr_hist = torch.bincount(pred.reshape(-1), minlength=K).float()
        #         gt_frac = (gt_hist / gt_hist.sum().clamp_min(1e-6)).cpu()
        #         pr_frac = (pr_hist / pr_hist.sum().clamp_min(1e-6)).cpu()
        #         gt_frac_nonbg = float(gt_frac[:bg_idx].sum())
        #         pred_frac_nonbg_hist = float(pr_frac[:bg_idx].sum())
        #         fg_acc = (pred[fg] == target[fg]).float().mean().item() if fg.any() else float("nan")
        #         fg_frac = fg.float().mean().item()
        #         pred_frac_nonbg = (pred != bg_idx).float().mean().item()

        #         target_idx = target[fg].unique()
        #         iou_score_list = []
        #         for unique_idx in target_idx:
        #             target_binary = (target == unique_idx).float()
        #             pred_binary = (pred == unique_idx).float()
        #             iou_score = get_iou_score(pred_binary, target_binary)
        #             iou_score_list.append(iou_score)
        #         iou_score = torch.mean(torch.stack(iou_score_list)).item()
                
        #         loss_aux_pkg = {
        #             "gt_fg_frac_hist": round(gt_frac_nonbg, 6),
        #             "pred_fg_frac_hist": round(pred_frac_nonbg_hist, 6),
        #             "fg_acc": round(fg_acc, 6) if not (isinstance(fg_acc, float) and np.isnan(fg_acc)) else fg_acc,
        #             "gt_fg_frac": round(fg_frac, 6),
        #             "pred_fg_frac": round(pred_frac_nonbg, 6),
        #             "iou_score": round(iou_score, 6),
        #         }

        #         # Per-pixel focal loss sliced by fg/bg (when focal is used)
        #         if "ce" in self.loss_funcs:
        #             loss_ce_pixel = _cross_entropy_loss_from_logits(pred_logits, target, reduction="none")
        #             loss_ce_pixel = loss_ce_pixel.reshape(B, -1)
        #             ce_bg = loss_ce_pixel[bg].mean().item() if bg.any() else float("nan")
        #             ce_fg = loss_ce_pixel[fg].mean().item() if fg.any() else float("nan")
        #             loss_aux_pkg["bg_ce"] = round(ce_bg, 6) if not (isinstance(ce_bg, float) and np.isnan(ce_bg)) else ce_bg
        #             loss_aux_pkg["fg_ce"] = round(ce_fg, 6) if not (isinstance(ce_fg, float) and np.isnan(ce_fg)) else ce_fg

        #         if "focal" in self.loss_funcs:
        #             alpha = self.focal_alpha * torch.ones(K, device=pred_logits.device)
        #             alpha[bg_idx] = self.focal_alpha * 1 / (K - 1)
        #             loss_focal_pixel = softmax_focal_loss(
        #                 pred_logits,
        #                 target,
        #                 alpha=alpha,
        #                 gamma=self.focal_gamma,
        #                 reduction="none",
        #             )  # (B, L)
        #             loss_map = loss_focal_pixel.reshape(B, -1)
        #             focal_bg = loss_map[bg].mean().item() if bg.any() else float("nan")
        #             focal_fg = loss_map[fg].mean().item() if fg.any() else float("nan")
        #             loss_aux_pkg["bg_focal"] = round(focal_bg, 6) if not (isinstance(focal_bg, float) and np.isnan(focal_bg)) else focal_bg
        #             loss_aux_pkg["fg_focal"] = round(focal_fg, 6) if not (isinstance(focal_fg, float) and np.isnan(focal_fg)) else focal_fg

        #         if "m-dice" in self.loss_funcs:
        #             loss_m_dice_pixel = _multiclass_dice_loss_from_logits(
        #                 pred_logits, gt_bin, num_classes=K, eps=self.eps, reduction="none"
        #             )
        #             loss_m_dice_pixel = loss_m_dice_pixel.reshape(B, -1)
        #             m_dice_bg = loss_m_dice_pixel[bg].mean().item() if bg.any() else float("nan")
        #             m_dice_fg = loss_m_dice_pixel[fg].mean().item() if fg.any() else float("nan")
        #             loss_aux_pkg["bg_dice"] = round(m_dice_bg, 6) if not (isinstance(m_dice_bg, float) and np.isnan(m_dice_bg)) else m_dice_bg
        #             loss_aux_pkg["fg_dice"] = round(m_dice_fg, 6) if not (isinstance(m_dice_fg, float) and np.isnan(m_dice_fg)) else m_dice_fg
        
        return total, loss_mask, loss_dice, loss_ce, loss_m_dice, loss_focal, loss_aux_pkg

    def compute_loss(self, gts, preds, classes=None, **kw):
        """
        gts: batch dict -> contains other conditions
        """
        pred_masks = preds["relout_cosine_similarity"]

        device = pred_masks.device
        # gt_masks = _extract_gt_masks(gts, device=device)
        
        if self.close_vocab:
            gt_masks = gts["verb_label_batch"].to(device=device, dtype=torch.long)
        else:
            gt_masks = gts["o_masks"].to(device)
        _shape_debug_print(
            "relation_loss_compute_loss_raw",
            pred_masks=pred_masks,
            gt_masks=gt_masks,
            predicate_indices_batch=gts.get("predicate_indices_batch"),
            s_masks=gts.get("s_masks"),
            o_masks=gts.get("o_masks"),
        )

        gt_masks = _flatten_gt_masks(gt_masks)  # (B*views, H, W) or (B*pairs*views, H, W)
        _shape_debug_print("relation_loss_compute_loss_flat", pred_masks=pred_masks, gt_masks=gt_masks)

        # main output
        total, loss_mask, loss_dice, loss_ce, loss_m_dice, loss_focal, loss_aux_pkg = self._compute_one(pred_masks, gt_masks, conditions=gts)

        logs = {
            "relation_loss": float((self.relation_loss_weight * total).detach().cpu()),
            "relation_loss_mask": float(loss_mask.detach().cpu()),
            "relation_loss_dice": float(loss_dice.detach().cpu()),
            "relation_loss_ce": float(loss_ce.detach().cpu()),
            "relation_loss_m_dice": float(loss_m_dice.detach().cpu()),
            "relation_loss_focal": float(loss_focal.detach().cpu()),
        }
        
        logs.update(loss_aux_pkg)

        # Deep supervision: iterate aux layers from relout_cosine_list[:-1].
        # relout_cosine_list[-1] == relout_cosine_similarity (already computed above).
        # GT is resized per-layer to match each aux pred's spatial resolution.
        if self.deep_supervision:
            cosine_list = preds.get("relout_cosine_list") or []
            aux_preds = cosine_list[:-1]  # exclude final layer (already the main loss)
            if aux_preds:
                aux_total = total.new_tensor(0.0)
                for i, aux_pred in enumerate(aux_preds):
                    gt_resized = self._resize_gt(gt_masks, aux_pred.shape[-2:])
                    t_i, lm_i, ld_i, lc_i, lm_dice_i, lf_i, loss_aux_pkg_i = self._compute_one(
                        aux_pred, gt_resized, conditions=gts
                    )
                    del gt_resized, lm_i, ld_i, lc_i, lm_dice_i, lf_i
                    aux_total = aux_total + t_i
                    logs[f"relation_loss_aux_{i}"] = float(t_i.detach().cpu())
                    for k, v in loss_aux_pkg_i.items():
                        logs[f"aux_{k}_{i}"] = float(v.detach().cpu()) if isinstance(v, torch.Tensor) else float(v)
                # print(f"[DEBUG] : RelationLoss total = {total.item():.4f}, deep supervision aux_total = {aux_total.item():.4f}")
                total = total + self.deep_supervision_loss_weight * aux_total

        total = self.relation_loss_weight * total
        return total, logs

# # # Legacy
class RelationMMLoss(MultiLoss):
    """
    Binary segmentation supervision (in contrast to RelationLoss which is multi-class).
    - Prediction: (B, 1, h, w) logits for foreground probability
    - GT: (B, 1, H, W) multi-class → converted to binary (bg_idx = gt.max(), FG = gt != bg_idx)
    - Losses: mask (sigmoid focal), dice, bce (binary CE). For binary, 'ce'→BCE, 'm-dice'→dice, 'focal'→mask.
    """
    def __init__(
        self,
        relation_loss_weight: float = 1.0,
        loss_funcs: list = None,
        mask_weight: float = 20.0,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        m_dice_weight: float = 1.0,
        focal_weight: float = 1.0,
        focal_alpha: float = 1.0,
        focal_gamma: float = 2.0,
        pred_is_logits: bool = True,
        deep_supervision: bool = False,
        dec_layers: int = 6,   # deep supervision 시 aux_outputs 개수와 맞추는 용
        num_points: int = 12288,
        downsample: bool = False,
        close_vocab: bool = False,
        eps: float = 1e-6,
        bg_idx: int = None,
    ):
        super().__init__()
        if loss_funcs is None:
            loss_funcs = ['mask', 'dice']
        self.relation_loss_weight = relation_loss_weight
        self.loss_funcs = loss_funcs
        self.mask_weight = mask_weight
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.m_dice_weight = m_dice_weight
        self.focal_weight = focal_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.pred_is_logits = pred_is_logits
        self.deep_supervision = deep_supervision
        self.dec_layers = dec_layers
        self.eps = eps
        self.num_points = num_points
        self.downsample = downsample
        self.close_vocab = close_vocab
        self.bg_idx = bg_idx

    def get_name(self):
        return "RelationMMLoss()"

    def get_conf_log(self, x):
        return x, torch.log(x)

    def _compute_one(self, pred_masks, gt_masks, channel_mask=None, deep_supervision=False):
        """
        pred_masks: (B, 1, h, w) logits or probs for binary foreground
        gt_masks:   (B, 1, H, W) or (B, H, W) multi-class → converted to binary (bg_idx = max, FG = rest)
        """
        pred_logits = _as_logits(pred_masks, self.pred_is_logits, eps=self.eps)
        _shape_debug_print(
            "relation_mm_loss_compute_one_input",
            pred_masks=pred_masks,
            pred_logits=pred_logits,
            gt_masks=gt_masks,
            deep_supervision=deep_supervision,
        )

        # GT → binary: background idx = gt.max(), foreground = (gt != bg_idx)
        # import pdb; pdb.set_trace()
        # gt_raw = gt_masks.float()
        # if len(gt_raw.shape) == 3:
        #     gt_raw = gt_raw.unsqueeze(1)  # (N, H, W) -> (N, 1, H, W)
        # bg_idx = gt_raw.max()
        # gt_bin = (gt_raw != bg_idx).float()  # 1 = FG (target), 0 = BG (not-target)

        B = pred_logits.shape[0]
        if len(pred_logits.shape) == 3:
            pred_logits = pred_logits.unsqueeze(1)  # (N, h, w) -> (N, 1, h, w)

        # Ensure (B, 1, ...) for binary
        if pred_logits.shape[1] != 1:
            pred_logits = pred_logits[:, :1]
        # gt_bin = gt_bin[:, :1]
        gt_bin = gt_masks.unsqueeze(1).float() # (B, 1, H, W)

        loss_mask = torch.tensor(0.0, device=pred_logits.device)
        loss_dice = torch.tensor(0.0, device=pred_logits.device)
        loss_ce = torch.tensor(0.0, device=pred_logits.device)
        loss_m_dice = torch.tensor(0.0, device=pred_logits.device)
        loss_focal = torch.tensor(0.0, device=pred_logits.device)

        if self.downsample or deep_supervision:
            gt_bin = F.interpolate(gt_bin, size=pred_logits.shape[-2:], mode='nearest')
            _shape_debug_print("relation_mm_loss_downsampled_gt", gt_bin=gt_bin, pred_logits=pred_logits)

        # Mismatched resolution: use point sampling (like RelationLoss)
        if pred_logits.shape[-2:] != gt_bin.shape[-2:] and self.num_points > 0:
            point_coords = torch.rand(
                B, self.num_points, 2,
                device=pred_logits.device,
                dtype=pred_logits.dtype,
            )
            pred_sampled = point_sample(pred_logits, point_coords, align_corners=False)  # (B, 1, num_points)
            gt_sampled = point_sample(gt_bin, point_coords, align_corners=False)  # (B, 1, num_points)
            _shape_debug_print(
                "relation_mm_loss_point_sampled",
                pred_sampled=pred_sampled,
                gt_sampled=gt_sampled,
                num_points=self.num_points,
            )
        else:
            pred_sampled = pred_logits.reshape(B, 1, -1)
            gt_sampled = gt_bin.reshape(B, 1, -1)
            _shape_debug_print(
                "relation_mm_loss_flatten_branch",
                pred_sampled=pred_sampled,
                gt_sampled=gt_sampled,
            )

        # Binary losses: mask=sigmoid focal, dice, ce=BCE, m-dice→dice, focal→mask
        for loss_func in self.loss_funcs:
            if loss_func == 'mask':
                loss_mask = _sigmoid_focal_loss_from_logits(
                    pred_sampled, gt_sampled,
                    alpha=self.focal_alpha, gamma=self.focal_gamma,
                    channel_weight=channel_mask, eps=self.eps,
                )
            elif loss_func == 'dice':
                loss_dice = _dice_loss_from_logits(
                    pred_sampled, gt_sampled,
                    channel_weight=channel_mask, eps=self.eps,
                )
            elif loss_func == 'ce':
                loss_ce = _bce_loss_from_logits(pred_sampled, gt_sampled)
            elif loss_func == 'm-dice':
                # For binary, m-dice reduces to dice
                loss_m_dice = _dice_loss_from_logits(
                    pred_sampled, gt_sampled,
                    channel_weight=channel_mask, eps=self.eps,
                )
            elif loss_func == 'focal':
                # For binary, focal = sigmoid focal (same as mask)
                loss_focal = _sigmoid_focal_loss_from_logits(
                    pred_sampled, gt_sampled,
                    alpha=self.focal_alpha, gamma=self.focal_gamma,
                    channel_weight=channel_mask, eps=self.eps,
                )

        total = 0.0
        for loss_func in self.loss_funcs:
            if loss_func == 'mask':
                total += self.mask_weight * loss_mask
            elif loss_func == 'dice':
                # print("[DEBUG] : Dice loss : ", loss_dice.detach().item())
                total += self.dice_weight * loss_dice
            elif loss_func == 'ce':
                # print("[DEBUG] : CE loss : ", loss_ce.detach().item())
                total += self.ce_weight * loss_ce
            elif loss_func == 'm-dice':
                total += self.m_dice_weight * loss_m_dice
            elif loss_func == 'focal':
                total += self.focal_weight * loss_focal

        # Binary inspection stats
        with torch.no_grad():
            # Compute sigmoid once; reuse for pred_bin and focal p_t below
            p = torch.sigmoid(pred_sampled)
            pred_bin = (p > 0.5).float()
            gt_flat = gt_sampled.reshape(B, 1, -1)
            pred_flat = pred_bin.reshape(B, 1, -1)
            fg = gt_flat > 0.5

            fg_mean_prob = pred_flat[fg].mean().item()
            bg_mean_prob = pred_flat[~fg].mean().item()

            # Compute BCE once; reuse for fg/bg stats AND per-pixel focal below
            ce = F.binary_cross_entropy_with_logits(pred_sampled, gt_sampled, reduction="none")
            fg_bce = ce[fg].mean().item()
            bg_bce = ce[~fg].mean().item()

            iou_score = get_iou_score(pred_flat, gt_flat)
            del pred_flat, pred_bin

            dice_per_pixel = _dice_loss_from_logits(pred_sampled, gt_sampled, reduction="none")
            fg_dice = dice_per_pixel[fg].mean().item()
            bg_dice = dice_per_pixel[~fg].mean().item()
            del dice_per_pixel

            fg_acc = (p[fg] > 0.5).float().eq(gt_flat[fg]).float().mean().item() if fg.any() else float("nan")
            gt_fg_frac = gt_flat.float().mean().item()
            pred_fg_frac = (p > 0.5).float().mean().item()

            # Per-pixel focal loss for bg/fg breakdown (reuse p and ce already computed)
            p_t = p * gt_sampled + (1 - p) * (1 - gt_sampled)
            del p
            modulating = (1 - p_t).pow(self.focal_gamma)
            del p_t
            alpha_t = self.focal_alpha * gt_sampled + (1 - self.focal_alpha) * (1 - gt_sampled)
            loss_per_pixel = (alpha_t * modulating * ce).reshape(B, -1)
            del ce, modulating, alpha_t
            fg_flat = fg.reshape(B, -1)
            bg_loss = loss_per_pixel[~fg_flat].mean().item() if (~fg_flat).any() else float("nan")
            fg_loss = loss_per_pixel[fg_flat].mean().item() if fg_flat.any() else float("nan")
            del loss_per_pixel, fg_flat, fg, gt_flat

        loss_aux_pkg = {"gt_fg_frac": gt_fg_frac, "pred_fg_frac": pred_fg_frac, "fg_acc": fg_acc, "bg_loss": bg_loss, "fg_loss": fg_loss, "iou_score": iou_score,
                        "bg_mean_prob": bg_mean_prob, "fg_mean_prob": fg_mean_prob, "bg_bce": bg_bce, "fg_bce": fg_bce, "bg_dice": bg_dice, "fg_dice": fg_dice}
        # round to 6 decimal
        loss_aux_pkg = {k: round(float(v), 6) for k, v in loss_aux_pkg.items()}

        return total, loss_mask, loss_dice, loss_ce, loss_m_dice, loss_focal, loss_aux_pkg

    def compute_loss(self, gts, preds, classes=None, **kw):
        pred_masks = preds["relout"]
        device = pred_masks.device

        # if self.close_vocab:
        #     gt_masks = gts["verb_label_batch"].to(device=device, dtype=torch.long)
        # else:
        gt_masks = gts["o_masks"].to(device)
        _shape_debug_print(
            "relation_mm_loss_compute_loss_raw",
            pred_masks=pred_masks,
            gt_masks=gt_masks,
            predicate_indices_batch=gts.get("predicate_indices_batch"),
            s_masks=gts.get("s_masks"),
            o_masks=gts.get("o_masks"),
        )

        gt_masks = _flatten_gt_masks(gt_masks)  # (B*views, H, W) or (B*pairs*views, H, W)
        _shape_debug_print("relation_mm_loss_compute_loss_flat", pred_masks=pred_masks, gt_masks=gt_masks)

        total, loss_mask, loss_dice, loss_ce, loss_m_dice, loss_focal, loss_aux_pkg = self._compute_one(pred_masks, gt_masks)

        logs = {
            "relation_loss": float((self.relation_loss_weight * total).detach().cpu()),
            "relation_loss_mask": float(loss_mask.detach().cpu()),
            "relation_loss_dice": float(loss_dice.detach().cpu()),
            "relation_loss_ce": float(loss_ce.detach().cpu()),
            "relation_loss_m_dice": float(loss_m_dice.detach().cpu()),
            "relation_loss_focal": float(loss_focal.detach().cpu()),
        }

        # add loss_aux_pkg to logs
        logs.update(loss_aux_pkg)

        if self.deep_supervision and "aux_outputs" in preds and preds["aux_outputs"] is not None:
            aux_total = total.new_tensor(0.0)
            for i, aux in enumerate(preds["aux_outputs"]):
                if "relout" not in aux and "pred_masks" not in aux:
                    continue
                aux_pred = aux.get("relout", aux.get("pred_masks"))
                if aux_pred is None:
                    continue
                t_i, lm_i, ld_i, lc_i, lm_dice_i, lf_i, loss_aux_pkg_i = self._compute_one(aux_pred, gt_masks, deep_supervision=True)
                del lm_i, ld_i, lc_i, lm_dice_i, lf_i
                aux_total = aux_total + t_i
                logs[f"relation_loss_aux_{i}"] = float(t_i.detach().cpu())
                for k, v in loss_aux_pkg_i.items():
                    logs[f"aux_loss_{k}_{i}"] = float(v.detach().cpu()) if isinstance(v, torch.Tensor) else float(v)
            total = total + aux_total

        total = self.relation_loss_weight * total
        return total, logs
