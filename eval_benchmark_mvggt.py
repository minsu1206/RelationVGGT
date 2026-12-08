"""Evaluate mIoU and mAcc on CustomRelLERF / CustomRelReplica benchmark datasets.

Usage:
  python eval_benchmark_mvggt.py \\
    --model_dir /path/to/trained/model \\
    [--data_root ./data/benchmark] \\
    [--threshold 0.3] [--epoch N] [--device cuda]
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from transformers import AutoModel

_PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from dust3r.datasets import *  # noqa: F401,F403  – register dataset classes
from must3r.model import *  # noqa: F401,F403
from panst3r.datasets.custom_testset import CustomRelLERF, CustomRelReplica
from panst3r.model import *  # noqa: F401,F403
from panst3r.criterion import *  # noqa: F401,F403
from panst3r.model.pi3_utils import write_ply
from panst3r.rfvggt import RelationFieldVGGT
from panst3r.rfvggt_mm import RelationFieldMMVGGT


# ── Config / checkpoint helpers ───────────────────────────────────────────────

def parse_obj_config(cfg_node):
    """Convert a DictConfig node to an eval()-able instantiation string."""
    if isinstance(cfg_node, str):
        return f"'{cfg_node}'"
    if not isinstance(cfg_node, DictConfig) or "_target_" not in cfg_node:
        return cfg_node
    cls_name = cfg_node._target_
    args = {k: parse_obj_config(v) for k, v in cfg_node.items() if k != "_target_"}
    return f"{cls_name}({', '.join(f'{k}={v}' for k, v in args.items())})"


def find_checkpoint(model_dir: Path, epoch=None) -> Path:
    if epoch is not None:
        p = model_dir / f"checkpoint-{epoch}.pth"
        assert p.exists(), f"Checkpoint not found: {p}"
        return p
    candidates = []
    for p in model_dir.glob("checkpoint-*.pth"):
        stem_parts = p.stem.split("-")
        if len(stem_parts) == 2 and stem_parts[1].isdigit():
            candidates.append((int(stem_parts[1]), p))
    assert candidates, f"No epoch checkpoints in {model_dir}"
    _, best = max(candidates)
    return best


def _is_mm_config(cfg) -> bool:
    """Detect MM (RelationFieldMMVGGT) config by panoptic_decoder presence
    or RelationMMDecoder relation_decoder target."""
    if hasattr(cfg.model, "panoptic_decoder") and cfg.model.panoptic_decoder is not None:
        return True
    rd = getattr(cfg.model, "relation_decoder", None)
    if rd is not None and isinstance(rd, DictConfig):
        target = rd.get("_target_", "")
        if "RelationMMDecoder" in str(target):
            return True
    return False


def build_model(cfg, device):
    vggt_encoder = eval(parse_obj_config(cfg.model.vggt_encoder))
    relation_decoder = eval(parse_obj_config(cfg.model.relation_decoder))

    if _is_mm_config(cfg):
        panoptic_decoder = eval(parse_obj_config(cfg.model.panoptic_decoder))
        use_vggt_injection = bool(getattr(cfg.model.relation_decoder, "use_vggt_injection", False))
        input_feat_priors = list(getattr(cfg.model, "input_feat_priors", ["2d", "3d"]))
        model = RelationFieldMMVGGT(
            vggt_encoder=vggt_encoder,
            dino_encoder=None,  # internally instantiates DINOv2-large
            panoptic_decoder=panoptic_decoder,
            relation_decoder=relation_decoder,
            use_vggt_injection=use_vggt_injection,
            input_feat_priors=input_feat_priors,
        )
        return model.to(device).eval()

    pointmap_encoder = None
    if hasattr(cfg.model, "pointmap_encoder") and cfg.model.pointmap_encoder is not None:
        pointmap_encoder = eval(parse_obj_config(cfg.model.pointmap_encoder))

    model = RelationFieldVGGT(
        vggt_encoder=vggt_encoder,
        dino_encoder=None,
        relation_decoder=relation_decoder,
        pointmap_encoder=pointmap_encoder,
        input_feat_priors=getattr(cfg.model, "input_feat_priors", ["2d", "3d"]),
        crop_pointmap=getattr(cfg.model, "crop_pointmap", False),
    )
    return model.to(device).eval()


# ── Jina embedding cache ──────────────────────────────────────────────────────

_jina_model = None
_embed_cache: dict = {}


def _load_jina():
    global _jina_model
    if _jina_model is None:
        print("[INFO] Loading jinaai/jina-embeddings-v3 ...")
        _jina_model = AutoModel.from_pretrained(
            "jinaai/jina-embeddings-v3", trust_remote_code=True,
            # pinned: later revisions of the remote code change the embeddings
            revision="ab036b023d30b4d1138c4c3bfa9f0c445ab455d6",
            code_revision="845308d0fd72a8406a3e378450e1a09522790419"
        ).eval()
    return _jina_model


@torch.no_grad()
def get_verb_embed(verb: str) -> torch.Tensor:
    """Return (1, D) float32 embedding for a predicate string."""
    if verb not in _embed_cache:
        emb = _load_jina().encode([verb])
        _embed_cache[verb] = torch.tensor(np.array(emb), dtype=torch.float32)
    return _embed_cache[verb]  # (1, D)


# RelationField-style negative-aware relevancy (mirrors metrics.py::_compute_negative_aware_response).
NEGATIVE_PHRASES = ["next to", "and", "none"]
RELEVANCY_TEMPERATURE = 10.0


@torch.no_grad()
def get_negative_embeds(device, dtype=torch.float32) -> torch.Tensor:
    """Stack jina embeddings for canonical negatives. Returns (M, D)."""
    embs = [get_verb_embed(p) for p in NEGATIVE_PHRASES]
    return torch.cat(embs, dim=0).to(device=device, dtype=dtype)


# ── Metric helpers ────────────────────────────────────────────────────────────

_EPS = 1e-6
ACC_IOU_THRESHOLDS = [0.25, 0.5]  # per-view IoU thresholds for success accuracy


def _per_view_iou(gt: torch.Tensor, pred: torch.Tensor):
    """Return (iou_per_view, valid_mask) tensors of shape (N,)."""
    gt = gt.reshape(gt.shape[0], -1).long()
    pred = pred.reshape(pred.shape[0], -1).long()
    inter = (gt & pred).sum(1).float()
    union = (gt | pred).sum(1).float()
    valid = union > 0
    iou = torch.full_like(union, float("nan"))
    iou[valid] = inter[valid] / union[valid]
    return iou, valid


def _compute_miou(gt: torch.Tensor, pred: torch.Tensor) -> float:
    """gt, pred: (N, H, W) bool. Returns mean-IoU over valid views or nan."""
    iou, valid = _per_view_iou(gt, pred)
    if not valid.any():
        return float("nan")
    return iou[valid].mean().item()


def _compute_macc(gt: torch.Tensor, pred: torch.Tensor,
                  iou_thresholds=ACC_IOU_THRESHOLDS) -> dict:
    """gt, pred: (N, H, W) bool.

    Returns {iou_th: mean over views of (1.0 if view IoU > iou_th else 0.0)}.
    Mirrors the per-threshold success accuracy in compute_binary_iou_acc.
    """
    iou, valid = _per_view_iou(gt, pred)
    if not valid.any():
        return {th: float("nan") for th in iou_thresholds}
    iou_v = iou[valid]
    return {th: (iou_v > th).float().mean().item() for th in iou_thresholds}


# ── Visualization ────────────────────────────────────────────────────────────

_RED   = np.array([255,   0,   0], dtype=np.float32)
_GREEN = np.array([  0, 255,   0], dtype=np.float32)


def _overlay_mask(img_chw: torch.Tensor, mask_hw: torch.Tensor, color: np.ndarray) -> np.ndarray:
    """Blend a binary mask onto an image tensor (C,H,W) float[0,1]. Returns uint8 HWC."""
    img_np = (img_chw.cpu().float().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.float32)
    mask_bool = mask_hw.cpu().numpy().astype(bool)
    out = img_np.copy()
    out[mask_bool] = 0.5 * img_np[mask_bool] + 0.5 * color
    return out.clip(0, 255).astype(np.uint8)


def save_vis_sample(sample, pred_binary: torch.Tensor, save_path: str) -> None:
    """Save a 2-row grid: row 1 = predicted masks, row 2 = GT masks.

    Columns are the 7 target views.  pred_binary / GT masks are (7, H, W) bool.
    """
    subject_img   = sample["subject"]
    target_imgs  = sample["target"]         # (7, 3, H, W) float[0,1]
    gt_binary    = sample["target_masks"].bool()  # (7, H, W)
    gt_subject   = sample["subject_mask"].bool()
    n_views      = target_imgs.shape[0]

    rows = []
    for masks, label_color in [(pred_binary, _RED), (gt_binary, _RED)]:
        row_imgs = []
        row_imgs.append(_overlay_mask(subject_img, gt_subject, _GREEN))
        for v in range(n_views):
            row_imgs.append(_overlay_mask(target_imgs[v], masks[v], label_color))
        rows.append(np.concatenate(row_imgs, axis=1))  # (H, 7*W, 3)

    grid = np.concatenate(rows, axis=0)  # (2*H, 7*W, 3)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    Image.fromarray(grid).save(save_path)


# ── Figure mode (--vis_fig): heatmap PNG + RGB/prob point clouds ──────────────

def _select_indices(dataset, picks):
    """Return dataset indices whose (scene, sample) names contain the given substrings."""
    out = []
    for scene_sub, sample_sub in picks:
        for i, sd in enumerate(dataset.sample_dirs):
            scene = os.path.basename(os.path.dirname(sd))
            sample = os.path.basename(sd)
            if scene_sub in scene and sample_sub in sample:
                out.append(i)
    return sorted(set(out))


def _heatmap_blended(imgs_8_HWC: np.ndarray, sim_8_HW: np.ndarray) -> np.ndarray:
    """Per-view sim_prob viridis blend on RGB. Returns (8, H, W, 3) uint8."""
    cmap = plt.get_cmap("viridis")
    heat_rgb = (cmap(sim_8_HW)[..., :3] * 255).astype(np.float32)  # (8, H, W, 3)
    return (0.5 * imgs_8_HWC.astype(np.float32) + 0.5 * heat_rgb).clip(0, 255).astype(np.uint8)


def _heatmap_grid(imgs_8_HWC: np.ndarray, blended_8_HWC: np.ndarray) -> np.ndarray:
    """Compose a 2-row grid: row 1 = raw RGB, row 2 = sim_prob viridis blended on RGB."""
    row_rgb = np.concatenate([imgs_8_HWC[i] for i in range(imgs_8_HWC.shape[0])], axis=1)
    row_heat = np.concatenate([blended_8_HWC[i] for i in range(blended_8_HWC.shape[0])], axis=1)
    return np.concatenate([row_rgb, row_heat], axis=0)


@torch.no_grad()
def _figure_inference_and_save(model, sample, out_dir: Path,
                               res_H, res_W, device, dtype, conf_thresh: float) -> None:
    """Run prob-mode inference + Pi3 forward_head, save heatmap PNG + 2 PLYs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    subject = F.interpolate(
        sample["subject"].unsqueeze(0), size=(res_H, res_W), mode="bilinear", align_corners=False
    ).squeeze(0)
    target = F.interpolate(
        sample["target"], size=(res_H, res_W), mode="bilinear", align_corners=False
    )
    subject_mask = F.interpolate(
        sample["subject_mask"].unsqueeze(0).unsqueeze(0).float(),
        size=(res_H, res_W), mode="nearest",
    ).squeeze()

    N = 8
    imgs = torch.cat([subject.unsqueeze(0), target], dim=0).unsqueeze(0).to(device)  # (1, 8, 3, H, W)
    true_shape = (
        torch.tensor([[res_H, res_W]], dtype=torch.long, device=device)
        .expand(1, N, 2).contiguous()
    )

    verb_e = get_verb_embed(sample["verb"]).to(device)  # (1, D)
    pred_embeds = verb_e.unsqueeze(1).expand(1, N, -1).contiguous()
    s_masks = (
        subject_mask.to(device).view(1, 1, res_H, res_W).expand(1, N, res_H, res_W).contiguous()
    )
    o_masks = torch.zeros(1, N, res_H, res_W, device=device)
    conditions = {
        "predicate_embeds":        pred_embeds,
        "s_masks":                 s_masks,
        "o_masks":                 o_masks,
        "not_none":                torch.ones(1, N, device=device),
        "chosen_view_idx":         torch.zeros(1, dtype=torch.long, device=device),
        "anno_key_batch":          ["custom_sample"],
        "predicate_indices_batch": torch.zeros(1, N, dtype=torch.long, device=device),
        "verb_label_batch":        torch.zeros(1, 1, N, res_H, res_W, device=device),
    }

    with torch.amp.autocast("cuda", dtype=dtype):
        outputs = model(imgs, true_shape, classes=None, conditions=conditions)
    relout = outputs["relout"]
    verb_d = verb_e.squeeze(0)
    sim = torch.einsum("bdhw,d->bhw", relout, verb_d)  # (8, H_out, W_out)
    sim_prob = torch.sigmoid(sim)                       # prob mode

    sim_full = F.interpolate(
        sim_prob.unsqueeze(0), size=(res_H, res_W), mode="bilinear", align_corners=False,
    ).squeeze(0)  # (8, H, W)

    # --- Pi3 forward_head: pointmap + confidence in shared world frame ---
    patch_h, patch_w = res_H // 14, res_W // 14
    with torch.amp.autocast("cuda", dtype=dtype):
        tokens_w_reg, _, pos_w_reg = model.vggt_encoder(imgs)
    head_out = model.vggt_encoder.model.forward_head(
        tokens_w_reg, pos_w_reg, 1, N, res_H, res_W, patch_h, patch_w,
    )
    points = head_out["points"].squeeze(0)              # (8, H, W, 3)
    conf = head_out["conf"].squeeze(0).squeeze(-1)      # (8, H, W)

    # --- Heatmap PNG (concatenated grid + per-view RGB and overlay) ---
    imgs_HWC = (imgs.squeeze(0).permute(0, 2, 3, 1).cpu().float().numpy() * 255).clip(0, 255).astype(np.uint8)
    sim_np = sim_full.cpu().float().numpy().clip(0.0, 1.0)
    blended = _heatmap_blended(imgs_HWC, sim_np)  # (8, H, W, 3) uint8
    grid = _heatmap_grid(imgs_HWC, blended)
    verb_tag = sample["verb"].replace(" ", "_")
    Image.fromarray(grid).save(out_dir / f"heatmap_{verb_tag}.png")

    views_dir = out_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    # view 0 = subject, views 1..7 = targets
    for v in range(imgs_HWC.shape[0]):
        tag = "subject" if v == 0 else f"target{v - 1}"
        Image.fromarray(imgs_HWC[v]).save(views_dir / f"{v:02d}_{tag}_rgb.png")
        Image.fromarray(blended[v]).save(views_dir / f"{v:02d}_{tag}_heat.png")

    # Subject frame with subject_mask overlaid in green (model resolution to match imgs_HWC)
    subj_overlay = imgs_HWC[0].astype(np.float32)
    subj_mask_bool_res = subject_mask.cpu().numpy().astype(bool)  # (res_H, res_W)
    subj_overlay[subj_mask_bool_res] = (
        0.5 * subj_overlay[subj_mask_bool_res] + 0.5 * _GREEN
    )
    Image.fromarray(subj_overlay.clip(0, 255).astype(np.uint8)).save(
        views_dir / "00_subject_mask_overlay.png"
    )

    # --- Input subject mask (binary 0/255 PNG, original resolution) ---
    subj_mask_u8 = (sample["subject_mask"].cpu().numpy() > 0).astype(np.uint8) * 255
    Image.fromarray(subj_mask_u8, mode="L").save(out_dir / "subject_mask.png")

    # --- Point clouds (RGB + sim_prob viridis), confidence-filtered ---
    mask = (conf > conf_thresh).cpu().numpy()           # (8, H, W) bool
    xyz = points.cpu().float().numpy()[mask]            # (M, 3)
    rgb_col = (imgs_HWC.astype(np.float32) / 255.0)[mask]  # (M, 3) in [0,1]
    cmap = plt.get_cmap("viridis")
    prob_rgb = cmap(sim_np)[..., :3]                    # (8, H, W, 3) in [0,1]
    prob_col = prob_rgb[mask]                           # (M, 3)

    write_ply(xyz, rgb_col, str(out_dir / "pointcloud_rgb.ply"))
    write_ply(xyz, prob_col, str(out_dir / "pointcloud_prob.ply"))

    # glTF 2.0 (.glb) twins. trimesh wants uint8 colors.
    rgb_u8 = (rgb_col * 255).clip(0, 255).astype(np.uint8)
    prob_u8 = (prob_col * 255).clip(0, 255).astype(np.uint8)
    trimesh.PointCloud(xyz, colors=rgb_u8).export(str(out_dir / "pointcloud_rgb.glb"))
    trimesh.PointCloud(xyz, colors=prob_u8).export(str(out_dir / "pointcloud_prob.glb"))

    print(f"  [vis_fig] wrote {out_dir} "
          f"(M={xyz.shape[0]} pts, conf>{conf_thresh}, "
          f"sim range [{sim_np.min():.3f}, {sim_np.max():.3f}])")


def run_vis_fig(model, datasets_with_picks, device, dtype, res_H, res_W,
                vis_root: Path, conf_thresh: float) -> None:
    """Iterate hardcoded (dataset, name, picks) tuples and emit figure artifacts."""
    for ds, name, picks in datasets_with_picks:
        idxs = _select_indices(ds, picks)
        if not idxs:
            print(f"[WARN] --vis_fig: no matches for {name} with picks={picks}")
            continue
        for idx in idxs:
            sample = ds[idx]
            sample_dir = ds.sample_dirs[idx]
            scene = os.path.basename(os.path.dirname(sample_dir))
            sample_name = os.path.basename(sample_dir)
            out_dir = vis_root / name.replace(" ", "_") / scene / sample_name
            print(f"[vis_fig] {name} → {scene}/{sample_name}")
            _figure_inference_and_save(
                model, sample, out_dir, res_H, res_W, device, dtype, conf_thresh,
            )


# ── Per-sample inference ──────────────────────────────────────────────────────

# Mode → (csv suffix, human label). The mode also selects which similarity
# variant evaluate_sample computes; only that one is evaluated.
MODES = ("raw", "norm", "norm_wo_neg", "prob")
MODE_SUFFIX = {
    "raw":         "",
    "norm":        "_norm",
    "norm_wo_neg": "_norm_wo_neg",
    "prob":        "_prob",
}
MODE_LABEL = {
    "raw":         "raw similarity (sim)",
    "norm":        "negative-aware similarity (sim_norm)",
    "norm_wo_neg": "sigmoid(T·sim) without negatives (sim_norm_wo_neg)",
    "prob":        "training-matched probability (sigmoid(sim), T=1)",
}


@torch.no_grad()
def evaluate_sample(model, sample, verb_embed, res_H, res_W, device, dtype, mode):
    """Run one sample through the model; return (target_sim, gt_binary, valid_idx).

    Only the similarity variant selected by `mode` is computed.
    """
    subject = F.interpolate(
        sample["subject"].unsqueeze(0), size=(res_H, res_W), mode="bilinear", align_corners=False
    ).squeeze(0)  # (3, H, W)

    target = F.interpolate(
        sample["target"], size=(res_H, res_W), mode="bilinear", align_corners=False
    )  # (7, 3, H, W)

    subject_mask = F.interpolate(
        sample["subject_mask"].unsqueeze(0).unsqueeze(0).float(),
        size=(res_H, res_W), mode="nearest",
    ).squeeze()  # (H, W)

    target_masks_r = F.interpolate(
        sample["target_masks"].unsqueeze(0).float(),
        size=(res_H, res_W), mode="nearest",
    ).squeeze(0)  # (7, H, W)

    N = 8  # 1 subject + 7 targets
    imgs = torch.cat([subject.unsqueeze(0), target], dim=0).unsqueeze(0).to(device)  # (1, 8, 3, H, W)
    true_shape = (
        torch.tensor([[res_H, res_W]], dtype=torch.long, device=device)
        .expand(1, N, 2).contiguous()
    )  # (1, 8, 2)

    verb_e = verb_embed.to(device)  # (1, D)
    pred_embeds = verb_e.unsqueeze(1).expand(1, N, -1).contiguous()  # (1, 8, D)

    s_masks = (
        subject_mask.to(device)
        .view(1, 1, res_H, res_W)
        .expand(1, N, res_H, res_W)
        .contiguous()
    )  # (1, 8, H, W)

    o_masks = torch.zeros(1, N, res_H, res_W, device=device)
    # o_masks[0, 1:] = target_masks_r.to(device)  # views 1–7 carry GT object masks

    conditions = {
        "predicate_embeds":        pred_embeds,
        "s_masks":                 s_masks,
        "o_masks":                 o_masks,
        "not_none":                torch.ones(1, N, device=device),
        "chosen_view_idx":         torch.zeros(1, dtype=torch.long, device=device),
        "anno_key_batch":          ["custom_sample"],
        "predicate_indices_batch": torch.zeros(1, N, dtype=torch.long, device=device),
        "verb_label_batch":        torch.zeros(1, 1, N, res_H, res_W, device=device),
    }

    with torch.amp.autocast("cuda", dtype=dtype):
        outputs = model(imgs, true_shape, classes=None, conditions=conditions)

    # relout: (B*N=8, D, H_out, W_out)
    relout = outputs["relout"]
    verb_d = verb_e.squeeze(0)  # (D,)
    sim = torch.einsum("bdhw,d->bhw", relout, verb_d)  # (8, H_out, W_out) — pos logits

    if mode == "raw":
        sim_selected = sim
    elif mode == "norm":
        # Negative-aware: softmax([T*pos, T*neg])_pos == sigmoid(T*(pos - neg)); min over negs (hardest).
        neg_embeds = get_negative_embeds(device, dtype=verb_d.dtype)  # (M, D)
        neg_logits = torch.einsum("bdhw,md->bmhw", relout, neg_embeds)  # (8, M, H, W)
        sim_selected = torch.sigmoid(
            RELEVANCY_TEMPERATURE * (sim.unsqueeze(1) - neg_logits)
        ).amin(dim=1)  # (8, H_out, W_out)
    elif mode == "norm_wo_neg":
        sim_selected = torch.sigmoid(RELEVANCY_TEMPERATURE * sim)
    elif mode == "prob":
        # Training-matched calibrated probability (BCE-with-logits → sigmoid at T=1).
        sim_selected = torch.sigmoid(sim)
    else:
        raise ValueError(f"Unknown mode: {mode!r} (expected one of {MODES})")

    target_sim = sim_selected[1:]  # (7, H_out, W_out)
    print(f"  [DEBUG] target_sim[{mode}] range: "
          f"{target_sim.min().item():.4f} to {target_sim.max().item():.4f}")

    orig_H, orig_W = sample["target_masks"].shape[-2:]
    target_sim = F.interpolate(
        target_sim.unsqueeze(0), size=(orig_H, orig_W), mode="bilinear", align_corners=False
    ).squeeze(0)  # (7, orig_H, orig_W)

    gt_binary = sample["target_masks"].bool()
    has_object = sample["has_object"]

    valid_idx = [i for i, h in enumerate(has_object) if h]
    if not valid_idx:
        return None, None, None

    return target_sim.cpu(), gt_binary, valid_idx


def _apply_threshold(target_sim, gt_binary, valid_idx, threshold):
    pred_binary = (target_sim > threshold).cpu()
    miou = _compute_miou(gt_binary[valid_idx], pred_binary[valid_idx])
    accs = _compute_macc(gt_binary[valid_idx], pred_binary[valid_idx])
    return miou, accs, pred_binary


# ── Per-dataset evaluation ────────────────────────────────────────────────────

EVAL_THRESHOLDS = [0.15, 0.3, 0.5, 0.7]


def _new_scene_entry():
    """Per-scene store: ([mious], {acc_iou_th: [accs]})."""
    return ([], {ath: [] for ath in ACC_IOU_THRESHOLDS})


def evaluate_dataset(model, dataset, dataset_name, device, dtype, res_H, res_W, mode, vis_dir=None):
    # per-threshold results: {sim_thr: {scene: ([mious], {acc_th: [accs]})}}
    thr_results: dict = {thr: defaultdict(_new_scene_entry) for thr in EVAL_THRESHOLDS}
    n = len(dataset)
    for idx in tqdm(range(n)):
        sample = dataset[idx]
        sample_dir = dataset.sample_dirs[idx]
        scene = os.path.basename(os.path.dirname(sample_dir))
        sample_name = os.path.basename(sample_dir)

        target_sim, gt_binary, valid_idx = evaluate_sample(
            model, sample, get_verb_embed(sample["verb"]),
            res_H, res_W, device, dtype, mode,
        )
        if target_sim is None:
            continue

        for thr in EVAL_THRESHOLDS:
            miou, accs, pred_binary = _apply_threshold(target_sim, gt_binary, valid_idx, thr)
            thr_results[thr][scene][0].append(miou)
            for ath, av in accs.items():
                thr_results[thr][scene][1][ath].append(av)

            if vis_dir is not None:
                verb = sample["verb"].replace(" ", "_")
                fname = f"{sample_name}_{verb}_miou{miou:.3f}.png"
                save_vis_sample(sample, pred_binary, os.path.join(vis_dir, scene, f"threshold{thr}", fname))

        if (idx + 1) % 10 == 0 or (idx + 1) == n:
            print(f"  [{dataset_name}] {idx+1}/{n}", flush=True)

    return {thr: dict(scene_dict) for thr, scene_dict in thr_results.items()}


# ── Table printing ────────────────────────────────────────────────────────────

def _print_dataset_table(dataset_name, thr_scene_results):
    """Print one table per similarity threshold for this dataset."""
    acc_cols = [f"mAcc@{ath}" for ath in ACC_IOU_THRESHOLDS]
    col_w = 30
    sep = "-" * col_w + "  " + "-" * 5 + "  " + "-" * 8 + ("  " + "-" * 9) * len(ACC_IOU_THRESHOLDS)
    for thr in EVAL_THRESHOLDS:
        scene_results = thr_scene_results[thr]
        print(f"\n{'='*len(sep)}")
        print(f"Dataset: {dataset_name}  |  threshold={thr}")
        header = f"{'Scene':<{col_w}}  {'N':>5}  {'mIoU':>8}"
        for c in acc_cols:
            header += f"  {c:>9}"
        print(header)
        print(sep)
        all_miou = []
        all_acc = {ath: [] for ath in ACC_IOU_THRESHOLDS}
        for scene in sorted(scene_results):
            mious, accs = scene_results[scene]
            sm = float(np.nanmean(mious))
            all_miou.extend(mious)
            row = f"{scene:<{col_w}}  {len(mious):>5}  {sm:>8.4f}"
            for ath in ACC_IOU_THRESHOLDS:
                vals = accs[ath]
                all_acc[ath].extend(vals)
                row += f"  {float(np.nanmean(vals)):>9.4f}"
            print(row)
        print(sep)
        avg_miou = float(np.nanmean(all_miou)) if all_miou else float("nan")
        row = f"{'AVG':<{col_w}}  {len(all_miou):>5}  {avg_miou:>8.4f}"
        for ath in ACC_IOU_THRESHOLDS:
            vals = all_acc[ath]
            avg = float(np.nanmean(vals)) if vals else float("nan")
            row += f"  {avg:>9.4f}"
        print(row)


def _nan():
    return (float("nan"), {ath: float("nan") for ath in ACC_IOU_THRESHOLDS})


def _print_summary(summary_rows):
    """summary_rows: list of (name, n_scenes, {sim_thr: (miou, {acc_th: acc})})"""
    print(f"\n{'='*75}")
    print("SUMMARY")
    header = f"{'Dataset':<22}  {'Scenes':>6}"
    for thr in EVAL_THRESHOLDS:
        header += f"  {'mIoU@'+str(thr):>9}"
        for ath in ACC_IOU_THRESHOLDS:
            header += f"  {'mAcc@'+str(thr)+'/'+str(ath):>14}"
    print(header)
    print("-" * len(header))
    for name, n_scenes, thr_metrics in summary_rows:
        row = f"{name:<22}  {n_scenes:>6}"
        for thr in EVAL_THRESHOLDS:
            miou, acc_d = thr_metrics.get(thr, _nan())
            row += f"  {miou:>9.4f}"
            for ath in ACC_IOU_THRESHOLDS:
                row += f"  {acc_d.get(ath, float('nan')):>14.4f}"
        print(row)
    print("-" * len(header))
    row = f"{'OVERALL':<22}  {'':>6}"
    for thr in EVAL_THRESHOLDS:
        vals = [r[2].get(thr, _nan()) for r in summary_rows]
        avg_m = float(np.nanmean([v[0] for v in vals]))
        row += f"  {avg_m:>9.4f}"
        for ath in ACC_IOU_THRESHOLDS:
            avg_a = float(np.nanmean([v[1].get(ath, float("nan")) for v in vals]))
            row += f"  {avg_a:>14.4f}"
    print(row)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate mIoU/mAcc on custom benchmark")
    parser.add_argument("--model_dir", required=True, help="Path to trained model directory")
    parser.add_argument("--data_root", default="./data/benchmark")
    parser.add_argument("--threshold", type=float, default=0.3, help="Cosine-similarity threshold")
    parser.add_argument("--epoch", type=int, default=None, help="Epoch to load (default: max)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=MODES, default="prob",
                        help="Which similarity variant to evaluate: "
                             "raw=sim, norm=neg-aware, norm_wo_neg=sigmoid(T*sim), "
                             "prob=sigmoid(sim) [training-matched, T=1].")
    parser.add_argument("--vis_dir", default=None,
                        help="Directory to save visualizations (default: <model_dir>/vis_custom_benchmark2_<epoch><mode_suffix>)")
    parser.add_argument("--vis_fig", action="store_true")
    parser.add_argument("--vis_fig_conf_thresh", type=float, default=1.5,
                        help="Pi3 confidence threshold for filtering point clouds in --vis_fig mode")
    args = parser.parse_args()
    if args.vis_fig:
        args.mode = "prob"
        print("[INFO] --vis_fig: mode forced to 'prob'")
    suffix = MODE_SUFFIX[args.mode] + ("_figure" if args.vis_fig else "")

    model_dir = Path(args.model_dir)
    device = torch.device(args.device)

    cfg = OmegaConf.load(model_dir / ".hydra" / "config.yaml")
    ckpt_path = find_checkpoint(model_dir, args.epoch)
    epoch_tag = ckpt_path.stem.split("-")[1]
    print(f"[INFO] Checkpoint : {ckpt_path}")

    res = cfg.data.test_options.resolution[0]
    res_W, res_H = int(res[0]), int(res[1])  # config stores [W, H]
    print(f"[INFO] Resolution  : H={res_H}, W={res_W}")

    model = build_model(cfg, device)
    is_mm = isinstance(model, RelationFieldMMVGGT)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    # MM model re-instantiates DINOv2-large from HF in __init__; those weights
    # are typically absent from the checkpoint, so load non-strictly.
    missing, unexpected = model.load_state_dict(ckpt["weights"], strict=False)
    if not is_mm and (missing or unexpected):
        # Preserve previous strict behavior for the non-MM model.
        raise RuntimeError(
            f"Strict load failed for RelationFieldVGGT: missing={missing[:5]}..., "
            f"unexpected={unexpected[:5]}..."
        )
    if is_mm:
        # Filter dino_encoder.* misses (loaded fresh from HF) for clean reporting.
        non_dino_missing = [k for k in missing if not k.startswith("dino_encoder.")]
        if non_dino_missing:
            print(f"[WARN] non-dino missing keys: {non_dino_missing[:10]}"
                  f"{' ...' if len(non_dino_missing) > 10 else ''}")
        if unexpected:
            print(f"[WARN] unexpected keys: {unexpected[:10]}"
                  f"{' ...' if len(unexpected) > 10 else ''}")
    model.predicate_embeds = None  # similarity computed per-sample via einsum
    del ckpt
    print(f"[INFO] Model ready ({'MM' if is_mm else 'VGGT'})")

    dtype = torch.bfloat16

    vis_root = Path(args.vis_dir) if args.vis_dir else model_dir / f"vis_custom_benchmark2_{epoch_tag}{suffix}"
    print(f"[INFO] Mode          : {args.mode} ({MODE_LABEL[args.mode]})")
    print(f"[INFO] Visualizations → {vis_root}")

    if args.vis_fig:
        fig_datasets = [
            (
                CustomRelLERF(root_dir=args.data_root, mode="easy"),
                "LERF easy",
                [("kitchen", "save8")],
            ),
            (
                CustomRelReplica(
                    root_dir=os.path.join(args.data_root, "scannetpp_rel_ver2"), mode="none"
                ),
                "ScanNet++ Bench",
                [("7b6477cb95", "pair_5"), ("45b0dac5e3", "pair_1")],
            ),
        ]
        print(f"[INFO] --vis_fig: conf_thresh={args.vis_fig_conf_thresh}")
        run_vis_fig(
            model, fig_datasets, device, dtype, res_H, res_W, vis_root,
            args.vis_fig_conf_thresh,
        )
        return

    datasets = [
        (CustomRelLERF(root_dir=args.data_root, mode="easy"), "LERF easy"),
        (
            CustomRelReplica(
                root_dir=os.path.join(args.data_root, "replica_rel"), mode="easy"
            ),
            "Replica easy",
        ),
        (
            CustomRelReplica(
                root_dir=os.path.join(args.data_root, "scannetpp_rel_ver2"), mode="easy"
            ),
            "ScanNet++ Bench",
        ),
        # (
        #     CustomRelReplica(
        #         root_dir=os.path.join(args.data_root, "scannetpp_in_train_dbg"), mode="easy"
        #     ),
        #     "ScanNet++ Bench DBG - in training",
        # )
    ]

    def _build_thr_metrics(thr_scene_res):
        thr_metrics = {}
        for thr in EVAL_THRESHOLDS:
            scene_res = thr_scene_res[thr]
            all_miou = [v for ms, _ in scene_res.values() for v in ms]
            acc_pool = {ath: [] for ath in ACC_IOU_THRESHOLDS}
            for _, accs_d in scene_res.values():
                for ath, vals in accs_d.items():
                    acc_pool[ath].extend(vals)
            miou_val = float(np.nanmean(all_miou)) if all_miou else float("nan")
            acc_vals = {
                ath: (float(np.nanmean(v)) if v else float("nan"))
                for ath, v in acc_pool.items()
            }
            thr_metrics[thr] = (miou_val, acc_vals)
        return thr_metrics

    summary_rows = []
    all_results = {}

    for ds, name in datasets:
        print(f"\n[INFO] Evaluating {name} ({len(ds)} samples) ...")
        ds_vis_dir = str(vis_root / name.replace(" ", "_"))
        thr_scene_res = evaluate_dataset(
            model, ds, name, device, dtype, res_H, res_W, args.mode,
            vis_dir=ds_vis_dir,
        )
        print(f"\n>>> {MODE_LABEL[args.mode]} — {name}")
        _print_dataset_table(f"{name} [{args.mode}]", thr_scene_res)

        n_scenes = len(thr_scene_res[EVAL_THRESHOLDS[0]])
        summary_rows.append((name, n_scenes, _build_thr_metrics(thr_scene_res)))
        all_results[name] = thr_scene_res

    print(f"\n>>> SUMMARY: {MODE_LABEL[args.mode]}")
    _print_summary(summary_rows)

    out_path = model_dir / f"eval_custom_benchmark2_{epoch_tag}{suffix}.json"
    json_data = {
        "epoch": epoch_tag,
        "mode": args.mode,
        "thresholds": EVAL_THRESHOLDS,
        "acc_iou_thresholds": ACC_IOU_THRESHOLDS,
        "summary": [
            {
                "dataset": n,
                "n_scenes": ns,
                "per_threshold": {
                    str(thr): {
                        "mIoU": m,
                        "mAcc": {str(ath): a.get(ath, float("nan")) for ath in ACC_IOU_THRESHOLDS},
                    }
                    for thr, (m, a) in tm.items()
                },
            }
            for n, ns, tm in summary_rows
        ],
        "per_scene": {
            ds_name: {
                str(thr): {
                    scene: {
                        "mIoU": float(np.nanmean(ms)),
                        "mAcc": {
                            str(ath): (float(np.nanmean(accs_d[ath])) if accs_d[ath] else float("nan"))
                            for ath in ACC_IOU_THRESHOLDS
                        },
                        "n_samples": len(ms),
                    }
                    for scene, (ms, accs_d) in scene_res.items()
                }
                for thr, scene_res in thr_scene_res.items()
            }
            for ds_name, thr_scene_res in all_results.items()
        },
    }
    with open(out_path, "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"\n[INFO] Results saved → {out_path}")

    def _write_summary_csv(path, rows):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["Dataset", "Scenes"]
            for thr in EVAL_THRESHOLDS:
                header.append(f"mIoU@{thr}")
                for ath in ACC_IOU_THRESHOLDS:
                    header.append(f"mAcc@{thr}/iou{ath}")
            writer.writerow(header)
            for name, n_scenes, thr_metrics in rows:
                row = [name, n_scenes]
                for thr in EVAL_THRESHOLDS:
                    miou, acc_d = thr_metrics.get(thr, _nan())
                    row.append(f"{miou:.4f}")
                    for ath in ACC_IOU_THRESHOLDS:
                        row.append(f"{acc_d.get(ath, float('nan')):.4f}")
                writer.writerow(row)
            overall = ["OVERALL", ""]
            for thr in EVAL_THRESHOLDS:
                vals = [r[2].get(thr, _nan()) for r in rows]
                avg_m = float(np.nanmean([v[0] for v in vals]))
                overall.append(f"{avg_m:.4f}")
                for ath in ACC_IOU_THRESHOLDS:
                    avg_a = float(np.nanmean([v[1].get(ath, float("nan")) for v in vals]))
                    overall.append(f"{avg_a:.4f}")
            writer.writerow(overall)

    csv_path = model_dir / f"eval_custom_benchmark2_{epoch_tag}{suffix}.csv"
    _write_summary_csv(csv_path, summary_rows)
    print(f"[INFO] CSV saved ({args.mode}) → {csv_path}")


if __name__ == "__main__":
    main()
