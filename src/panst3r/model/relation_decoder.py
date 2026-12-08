# Copyright (C) 2025-present Naver Corporation. All rights reserved.
"""Mask-transformer-style panoptic segmentation head. Built on top of a feature pyramid neck."""

import torch
import torch.nn.functional as F
from torch import nn
import os
import torchvision.transforms.functional as TF

from panst3r.model.text_encoder import TextEncoder
# from panst3r.model.mask_transformer import MaskTransformer
from panst3r.utils import batched_map


def _shape_debug_enabled() -> bool:
    v = os.environ.get("PANST3R_SHAPE_DEBUG", "0").strip().lower()
    return v not in {"0", "false", "off", "no"}


def _shape_debug_max() -> int:
    raw = os.environ.get("PANST3R_SHAPE_DEBUG_MAX", "5").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 5

def dummy_input_mixer(x, pos):
    """Dummy input mixer that does nothing. Used when no input mixer is provided."""
    return x

# # TODO: implement relation decoder ; based on DINOv3 architecture
class RelationDecoder(nn.Module):
    """Relation decoding head: predicts subject/object masks per relation pair by cross-attending
    first-view (query) features to all views (context), with s_masks and o_masks applied as conditioning."""

    def __init__(self, 
                 input_mixer=None, 
                 upscaler=None, 
                 readout=None,
                 fpn_dim=[768], hidden_dim=768, mask_dim=256, ff_dim=2048, num_queries=200, num_heads=8, dec_layers=6, 
                 text_encoder='siglip', fixed_vocab=True, label_mode='sigmoid', close_vocab=False, vocab_size=None,
                 intermediate_layer_index:list = [], 
                 iterative_masking=False,
                 n_storage_tokens: int = 0,
                 attn_mode: str = "per-ca",
                 deep_supervision: bool = False,
                 share_readout_upscaler: bool = False,
                 masking_type:str = "interpolate",
                 input_feat_priors:list = ['2d', '3d'],
                 upsample_mode: str = "",
                 sa_kv_mode: str = "current"):  # ca-sa SA key-mask policy: "current" | "open" (option-3)
        super().__init__()
        assert upscaler is not None, 'Upscaler module must be provided'

        self.input_mixer = input_mixer if input_mixer is not None else dummy_input_mixer
        self.upscaler = upscaler
        self.readout = readout    
        self.share_readout_upscaler = share_readout_upscaler
        if self.share_readout_upscaler:
            del self.readout
            self.readout = self.upscaler
        self.text_encoder = TextEncoder(text_encoder, out_dim=hidden_dim, fixed_vocab=fixed_vocab)
        self.label_mode = label_mode

        # Relation Field Transformer (DINOv3-style). Presets from dinov3/models/vision_transformer.py:
        #   small: embed_dim=384, depth=12, num_heads=6, ffn_ratio=4  -> hidden_dim=384, dec_layers=12, num_heads=6, ff_dim=1536
        #   base:  embed_dim=768, depth=12, num_heads=12, ffn_ratio=4 -> hidden_dim=768, dec_layers=12, num_heads=12, ff_dim=3072
        #   large: embed_dim=1024, depth=24, num_heads=16, ffn_ratio=4 -> hidden_dim=1024, dec_layers=24, num_heads=16, ff_dim=4096
        self.deep_supervision = deep_supervision
        self.patch_size = getattr(upscaler, "patch_size", 14)  # for feature grid size (e.g. 14 from encoder)
        self.intermediate_layer_index = intermediate_layer_index
        
        if self.deep_supervision and len(self.intermediate_layer_index) < 1:
            raise ValueError(f"deep_supervision is enabled but intermediate_layer_index={self.intermediate_layer_index} is invalid. Must be len()>= 1.")
        
        self.attn_mode = attn_mode
        self.masking_type = masking_type
        if not self.masking_type in {"interpolate", "soft_bias", "avg_pool", "max_pool", "soft_bias_max"}:
            raise ValueError(f"Unsupported masking_type='{self.masking_type}'. Supported types: 'interpolate', 'soft_bias', 'avg_pool', 'max_pool', 'soft_bias_max'.")
        self.close_vocab = close_vocab
        self.vocab_size = vocab_size
        self._shape_debug_count = 0
        self._supported_attn_modes = {"per-ca", "ca", "alternating", "ca-sa", "alternating-reorder"}

        """
        per-ca      : query=(B*N, P, D), context=(B*N, P, D) ; per-frame cross-attention
        ca          : query=(B, N*P, D), context=(B, P, D)   ; global cross-attention
        alternating : even blocks → frame-level (B*N, P, D) × (B*N, P, D)
                      odd  blocks → global      (B, N*P, D) × (B,   P, D)
        ca-sa       : even blocks → global cross-attention   (B, N*P, D) × (B, P, D)
                      odd  blocks → global self-attention    (B, N*P, D)
        """

        if self.attn_mode not in self._supported_attn_modes:
            raise ValueError(
                f"Unsupported attn_mode='{self.attn_mode}'. "
                f"Supported modes: {sorted(self._supported_attn_modes)}"
            )
        self.input_feat_priors = input_feat_priors
        self.sa_kv_mode = sa_kv_mode

        self.decoder = RelationFieldTransformer(
            embed_dim=hidden_dim,
            depth=dec_layers,
            num_heads=num_heads,
            ffn_ratio=ff_dim / hidden_dim,
            qkv_bias=True,
            drop_path_rate=0.0,
            norm_layer="layernorm",
            ffn_layer="mlp",
            iterative_masking=iterative_masking,
            n_storage_tokens=n_storage_tokens,
            readout=self.readout,
            attn_mode=attn_mode,
            sa_kv_mode=sa_kv_mode,
        )
        
        if close_vocab:
            if self.label_mode == "instance": # instance/panoptic segmentation
                raise NotImplementedError("[ERROR] : Close-vocab setting ver.Instance/Panoptic is not supported yet.")
            elif self.label_mode == "semantic": # semantic segmentation
                pass

    def _shape_debug_print(self, stage: str, **shapes):
        if not _shape_debug_enabled():
            return
        if self._shape_debug_count >= _shape_debug_max():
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
        print(f"[shape-debug][relation-decoder][rank={rank}] {stage}: " + ", ".join(parts))
        self._shape_debug_count += 1
            
    def _upscale_single_level(self, tokens, imgs, true_shape):
        """Landscape-aware upscaler call.

        Assumes the batch was canonicalized so that H = min(height, width) and
        W = max(height, width).  Portrait images are transposed before calling
        the upscaler and the result is transposed back.

        Args:
            tokens    : (B*N, P, D)
            imgs      : (B*N, C, H_img, W_img)
            true_shape: (B*N, 2) — each row is (h, w) in landscape convention
        Returns:
            same as self.upscaler(...)
        """
        H = int(true_shape.min())
        W = int(true_shape.max())
        height, width = true_shape.T              # each (B*N,)
        is_landscape = width >= height
        is_portrait  = ~is_landscape

        if is_landscape.all():
            return self.upscaler((tokens, imgs), (H, W))
        else:
            raise ImplementError("Mixed landscape/portrait batch is not supported yet.")
        # if is_portrait.all():
        #     out = self.upscaler((tokens, imgs), (W, H))
        #     return tuple(v.swapaxes(2, 3) if isinstance(v, torch.Tensor) else v for v in out)

        # # Mixed landscape/portrait batch: split, process, recombine.
        # l_out = self.upscaler(([tokens[is_landscape], imgs[is_landscape]]), (H, W))
        # p_out = self.upscaler(([tokens[is_portrait],  imgs[is_portrait]]),  (W, H))
        # p_out = tuple(v.swapaxes(2, 3) if isinstance(v, torch.Tensor) else v for v in p_out)
        # B = tokens.shape[0]
        # result = []
        # for l, p in zip(l_out, p_out):
        #     r = l.new_empty(B, *l.shape[1:])
        #     r[is_landscape] = l
        #     r[is_portrait]  = p
        #     result.append(r)
        # return tuple(result)

    def forward(self, in_feats, in_imgs, pos, true_shape, classes, max_bs=None, outdevice=None, memory_queries=None, multi_ar=False, **kwargs):

        # in_feats[0] : (B, N, num_patches, 1024)
        # in_feats[1] : (B, N, num_patches, 2048)
        # Concat -> (B, N, num_patches, dim)
        
        # --- Input extraction ---
        rel_embeds = kwargs['conditions']['predicate_embeds']  # (B, N_views, predicate_dim)
        s_masks = kwargs['conditions']['s_masks']              # (B, N_views, H, W)
        o_masks = kwargs['conditions']['o_masks']              # (B, N_views, H, W)
        not_none = kwargs['conditions']['not_none']            # (B, N_views)
        chosen_view_idx = kwargs['conditions']['chosen_view_idx']  # (B,)

        # --- Input validation ---
        if rel_embeds.ndim != 3 or s_masks.ndim != 4 or o_masks.ndim != 4 or not_none.ndim != 2:
            raise ValueError(
                "Expected single-pair tensors only: "
                f"rel={tuple(rel_embeds.shape)}, s={tuple(s_masks.shape)}, "
                f"o={tuple(o_masks.shape)}, not_none={tuple(not_none.shape)}"
            )
        if in_imgs.ndim != 5:
            raise ValueError(f"`in_imgs` must be (B,N,3,H,W), got {tuple(in_imgs.shape)}")
        b, n = in_imgs.shape[:2]
        if rel_embeds.shape[0] != b or rel_embeds.shape[1] != n:
            raise ValueError(
                f"`predicate_embeds` mismatch with images: in_imgs={tuple(in_imgs.shape)}, rel_embeds={tuple(rel_embeds.shape)}"
            )
        if s_masks.shape[0] != b or s_masks.shape[1] != n:
            raise ValueError(
                f"`s_masks` mismatch with images: in_imgs={tuple(in_imgs.shape)}, s_masks={tuple(s_masks.shape)}"
            )
        if o_masks.shape[0] != b or o_masks.shape[1] != n:
            raise ValueError(
                f"`o_masks` mismatch with images: in_imgs={tuple(in_imgs.shape)}, o_masks={tuple(o_masks.shape)}"
            )
        if not_none.shape[0] != b or not_none.shape[1] != n:
            raise ValueError(
                f"`not_none` mismatch with images: in_imgs={tuple(in_imgs.shape)}, not_none={tuple(not_none.shape)}"
            )
        self._shape_debug_print(
            "input",
            in_feats_0=in_feats[0] if isinstance(in_feats, (tuple, list)) and len(in_feats) > 0 else None,
            in_feats_1=in_feats[1] if isinstance(in_feats, (tuple, list)) and len(in_feats) > 1 else None,
            in_imgs=in_imgs,
            true_shape=true_shape,
            rel_embeds=rel_embeds,
            s_masks=s_masks,
            o_masks=o_masks,
            not_none=not_none,
        )

        # --- Feature preparation: concat encoder features + project via input_mixer ---
        if multi_ar:
            cat_feats = [torch.cat(tensors, dim=-1) for tensors in zip(*in_feats)]
        else:
            cat_feats = torch.cat(in_feats, dim=-1)
        B, N, num_patches, raw_dim = cat_feats.shape
        multiview = N > 1

        def _process_fn(cat_feats, pos, true_shape):
            cat_feats = self.input_mixer(cat_feats, pos)
            return cat_feats

        cat_feats = batched_map(
            _process_fn,
            (cat_feats, pos, true_shape),
            flatten_dims=(0, 1),
            batch_size=max_bs,
            multi_ar=multi_ar,
        )  # (B, N, P, D) — InputMixer projects raw_dim -> D
        dim = cat_feats.shape[-1]
        self._shape_debug_print("after_input_mixer", cat_feats=cat_feats, pos=pos)

        # --- NaN diagnostic (first-forward debug) ---
        def check_finite(name, x):
            finite_check = os.environ.get("PANST3R_CHECK_FINITE", "0").strip().lower()
            if x is None:
                return
            if finite_check in {"1", "true", "yes", "on"}:
                print(name, torch.isfinite(x).all().item(), x.dtype, x.shape,
                    x.nan_to_num().min().item(), x.nan_to_num().max().item())
                
        check_finite("cat_feats", cat_feats)
        check_finite("rel_embeds", rel_embeds)
        check_finite("s_masks", s_masks)
        check_finite("o_masks", o_masks)

        # --- Geometry: feature-grid size for RoPE + flattened upscaler inputs ---
        true_shape_cpu = true_shape if true_shape.device.type == "cpu" else true_shape.cpu()  # (B, N, 2)
        H = int(true_shape_cpu[0, 0, 0].item())
        W = int(true_shape_cpu[0, 0, 1].item())
        H_f = max(1, H // self.patch_size)
        W_f = max(1, W // self.patch_size)
        hw_query = (H_f, W_f)

        in_imgs_for_upscaler = in_imgs.flatten(0, 1)           # (B*N, C, H, W)
        true_shape_for_upscaler = true_shape.reshape(B * N, 2)

        # --- Reference view selection ---
        # train: randomly sampled valid view from dataset; val/test: fixed index 0
        chosen_view = chosen_view_idx  # (B,)
        b_idx = torch.arange(B, device=cat_feats.device)

        # --- Mask tokenization ---
        s_masks_tokens = self.prepare_masks_for_attn(
            s_masks, true_shape, patch_size=self.patch_size, flatten=False
        )  # (B, N, P)
        o_masks_tokens = self.prepare_masks_for_attn(
            1 - s_masks, true_shape, patch_size=self.patch_size, flatten=False
        )  # (B, N, P)

        # --- Attention shape adaptation ---
        if self.attn_mode == "ca":
            # query=(B, N*P, D), context=(B, P, D)
            reference_tokens = cat_feats[b_idx, chosen_view, :, :]       # (B, P, D)
            target_tokens    = cat_feats.reshape(B, N * num_patches, dim) # (B, N*P, D)
            s_masks_attn = s_masks_tokens[b_idx, chosen_view, :]          # (B, P)
            o_masks_attn = None if multiview else o_masks_tokens.reshape(B, num_patches)
        elif self.attn_mode == "per-ca":
            # query=(B*N, P, D), context=(B*N, P, D) — reference broadcast to all views
            reference_tokens = cat_feats[b_idx, chosen_view, :, :]  # (B, P, D)
            reference_tokens = reference_tokens.reshape(B, 1, num_patches, dim).expand(B, N, num_patches, dim)
            target_tokens    = cat_feats                             # (B, N, P, D)
            reference_tokens = reference_tokens.reshape(-1, num_patches, dim)
            target_tokens    = target_tokens.reshape(-1, num_patches, dim)
            s_masks_attn = s_masks_tokens.reshape(-1, num_patches)
            o_masks_attn = None if multiview else o_masks_tokens.reshape(-1, num_patches)
        elif self.attn_mode == "alternating" or self.attn_mode == "alternating-reorder":
            # Pure self-attention (Pi3-style): context/reference is NOT used by the SA blocks.
            # target_tokens holds all N frames; even blocks attend per-frame, odd blocks globally.
            reference_tokens = cat_feats[b_idx, chosen_view, :, :]        # (B, P, D) — unused by SA
            target_tokens    = cat_feats.reshape(B * N, num_patches, dim)  # (B*N, P, D)
            s_masks_attn     = s_masks_tokens[b_idx, chosen_view, :]       # (B, P) — unused by SA
            o_masks_attn     = None if multiview else o_masks_tokens.reshape(B * N, num_patches)  # (B*N, P) — unused by SA
        elif self.attn_mode == "ca-sa":
            # Even blocks: global cross-attention (B, N*P, D) × (B, P, D)
            # Odd  blocks: global self-attention  (B, N*P, D)
            reference_tokens = cat_feats[b_idx, chosen_view, :, :]       # (B, P, D)
            target_tokens    = cat_feats.reshape(B, N * num_patches, dim) # (B, N*P, D)
            s_masks_attn = s_masks_tokens[b_idx, chosen_view, :]          # (B, P)
            o_masks_attn = None if multiview else o_masks_tokens.reshape(B, num_patches)
        else:
            raise AssertionError(f"Unexpected attn_mode={self.attn_mode}")

        check_finite("reference_tokens", reference_tokens)
        check_finite("target_tokens", target_tokens)

        self._shape_debug_print(
            "attn_tokens",
            attn_mode=self.attn_mode,
            chosen_view=chosen_view,
            reference_tokens=reference_tokens,
            target_tokens=target_tokens,
            s_masks_attn=s_masks_attn,
            o_masks_attn=o_masks_attn,
        )

        # --- Decoder ---
        dec_out, intermediate_outputs, intermediate_readout = self.decoder(
            target_tokens, reference_tokens, hw_query=hw_query,
            query_masks=o_masks_attn, key_masks=s_masks_attn,
            return_intermediate=True,
            rel_embeds=rel_embeds,
            in_imgs_for_upscaler=in_imgs_for_upscaler,
            true_shape_for_upscaler=true_shape_for_upscaler,
            deep_supervision=self.deep_supervision,
            N=N,
            chosen_view=chosen_view,  # (B,) reference-view index; needed by sa_kv_mode="open"
        )

        if self.attn_mode == "ca" or self.attn_mode == "ca-sa":
            dec_out = dec_out.reshape(B, N, num_patches, dim).flatten(0, 1)
            intermediate_outputs = [x.reshape(B, N, num_patches, dim).flatten(0, 1) for x in intermediate_outputs]
        
        # intermediate_outputs: one normed tensor per block (last entry duplicates dec_out).
        # intermediate_readout: feature-level (B, D, hf, wf) for blocks 0..n-2 only.
        # dec_out: final block output, upscaled below to full resolution by _upscale.

        # --- Build ordered lists: [aux_0, ..., aux_k, final] ---
        
        if hasattr(self.upscaler, 'tag') and self.upscaler.tag == "DPTHead":  # feature pyramid style
            H = int(true_shape_for_upscaler.min())
            W = int(true_shape_for_upscaler.max())
            # intermediate_outputs: list of (B*N, P, D), one per decoder block.
            # DPT selects layers via intermediate_layer_idx and fuses them internally.
            final_upsampled = self.upscaler.forward_for_upscaler(
                intermediate_outputs, in_imgs_for_upscaler, (H, W)
            )                                    # (B*N, features, H, W)
            all_layers_hidden    = [dec_out]
            all_layers_upsampled = [final_upsampled]

        else:  # no feature pyramid style
            final_upsampled = self._upscale_single_level(dec_out, in_imgs_for_upscaler, true_shape_for_upscaler)[1]

            if len(self.intermediate_layer_index) > 0:
                # intermediate_outputs[:-1] drops the last entry that duplicates dec_out
                aux_hidden   = [intermediate_outputs[:-1][i] for i in self.intermediate_layer_index]
                aux_upsampled = [intermediate_readout[i] for i in self.intermediate_layer_index]
                all_layers_hidden    = aux_hidden + [dec_out]
                all_layers_upsampled = aux_upsampled + [final_upsampled]
            else:
                all_layers_hidden    = [dec_out]
                all_layers_upsampled = [final_upsampled]

        self._shape_debug_print(
            "output",
            n_layers=len(all_layers_upsampled),
            final_upsampled=all_layers_upsampled[-1],
        )
        return all_layers_upsampled, all_layers_hidden
        # List[(B,D,H,W)] for final + List[(B,D,hf,wf)] for aux; List[(B,N*P,D) or (B*N,P,D)]

    def prepare_masks_for_attn(self, masks, true_shape, patch_size=14, block=False, flatten=True):
        
        if block:
            return None
        if masks.ndim != 4:
            raise ValueError(f"`masks` must be (B,N,H,W), got {tuple(masks.shape)}")
        B, N, H, W = masks.shape
        h_t = max(1, H // patch_size)
        w_t = max(1, W // patch_size)
        masks_2d = masks.reshape(-1, 1, H, W)  # (B*N, 1, H, W)
        
        if self.masking_type == "interpolate":
            masks_2d = F.interpolate(masks_2d, size=(h_t, w_t), mode='bilinear', align_corners=False)
            masks_2d = (masks_2d > 0).bool()
        elif self.masking_type == "avg_pool":
            masks_2d = F.avg_pool2d(masks_2d, kernel_size=patch_size, stride=patch_size)
            masks_2d = (masks_2d > 0.0).bool()
        elif self.masking_type == "max_pool":
            masks_2d = F.max_pool2d(masks_2d, kernel_size=patch_size, stride=patch_size)
            masks_2d = (masks_2d > 0.0).bool()
        elif self.masking_type == "soft_bias":
            # Gaussian blur then avg-pool → smooth float mask in [0, 1]
            k = patch_size if patch_size % 2 == 1 else patch_size + 1
            sigma = patch_size / 3.0
            masks_2d = TF.gaussian_blur(masks_2d, kernel_size=k, sigma=sigma)
            masks_2d = F.avg_pool2d(masks_2d, kernel_size=patch_size, stride=patch_size)
            masks_2d = masks_2d.float()
        elif self.masking_type == "soft_bias_max":
            # Gaussian blur then max-pool → smooth float mask in [0, 1]
            k = patch_size if patch_size % 2 == 1 else patch_size + 1
            sigma = patch_size / 3.0
            masks_2d = TF.gaussian_blur(masks_2d, kernel_size=k, sigma=sigma)
            masks_2d = F.max_pool2d(masks_2d, kernel_size=patch_size, stride=patch_size)
            masks_2d = masks_2d.float()

        masks_2d = masks_2d.reshape(B, N, h_t, w_t)        
        masks_tok = masks_2d.reshape(B, N, h_t * w_t)
        
        if flatten:
            return masks_tok.reshape(-1, h_t * w_t)
        return masks_tok

import logging
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn.init
from torch import Tensor, nn

from panst3r.model.dinov3.layers import (
    LayerScale,
    Mlp,
    PatchEmbed,
    RMSNorm,
    RopePositionEmbedding,
    SwiGLUFFN,
    CrossAttentionBlock,
    SelfAttentionBlock,
)
from panst3r.model.dinov3.utils import named_apply

logger = logging.getLogger("dinov3")

ffn_layer_dict = {
    "mlp": Mlp,
    "swiglu": SwiGLUFFN,
    "swiglu32": partial(SwiGLUFFN, align_to=32),
    "swiglu64": partial(SwiGLUFFN, align_to=64),
    "swiglu128": partial(SwiGLUFFN, align_to=128),
}

norm_layer_dict = {
    "layernorm": partial(nn.LayerNorm, eps=1e-6),
    "layernormbf16": partial(nn.LayerNorm, eps=1e-5),
    "rmsnorm": RMSNorm,
}

dtype_dict = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def init_weights_vit(module: nn.Module, name: str = ""):
    if isinstance(module, nn.Linear):
        torch.nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        if hasattr(module, "bias_mask") and module.bias_mask is not None:
            o = module.out_features
            module.bias_mask.fill_(1)
            module.bias_mask[o // 3 : 2 * o // 3].fill_(0)
    if isinstance(module, nn.LayerNorm):
        module.reset_parameters()
    if isinstance(module, LayerScale):
        module.reset_parameters()
    if isinstance(module, PatchEmbed):
        module.reset_parameters()
    if isinstance(module, RMSNorm):
        module.reset_parameters()

# DINOv3-based cross-attention decoder (no patch_embed; query/context tokens only).
class RelationFieldTransformer(nn.Module):
    """Cross-attention stack: query tokens attend to context (key/value) tokens. Used as relation decoder."""

    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        pos_embed_rope_base: float = 100.0,
        pos_embed_rope_min_period: float | None = None,
        pos_embed_rope_max_period: float | None = None,
        pos_embed_rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        pos_embed_rope_shift_coords: float | None = None,
        pos_embed_rope_jitter_coords: float | None = None,
        pos_embed_rope_rescale_coords: float | None = None,
        pos_embed_rope_dtype: str = "bf16",
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        layerscale_init: float | None = None,
        norm_layer: str = "layernorm",
        ffn_layer: str = "mlp",
        ffn_bias: bool = True,
        proj_bias: bool = True,
        n_storage_tokens: int = 0,
        mask_k_bias: bool = False,
        untie_cls_and_patch_norms: bool = False,
        untie_global_and_local_cls_norm: bool = False,
        device: Any | None = None,
        iterative_masking: bool = False,
        iterative_mask_threshold: float = 0.0,
        iterative_mask_start_layer: int = 0,
        iterative_mask_min_keep_ratio: float = 0.1,
        readout: Optional[nn.Module] = None,
        attn_mode: str = "per-ca",
        sa_kv_mode: str = "current",  # ca-sa SA key-mask policy: "current" | "open" (option-3)
        **ignored_kwargs,
    ):
        super().__init__()
        if len(ignored_kwargs) > 0:
            logger.warning(f"Ignored kwargs: {ignored_kwargs}")
        del ignored_kwargs

        norm_layer_cls = norm_layer_dict[norm_layer]

        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            flatten_embedding=False,
        )

        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, device=device))
        self.n_storage_tokens = n_storage_tokens
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(torch.empty(1, n_storage_tokens, embed_dim, device=device))
        else:
            self.storage_tokens = None
        logger.info(f"using base={pos_embed_rope_base} for rope new")
        logger.info(f"using min_period={pos_embed_rope_min_period} for rope new")
        logger.info(f"using max_period={pos_embed_rope_max_period} for rope new")
        logger.info(f"using normalize_coords={pos_embed_rope_normalize_coords} for rope new")
        logger.info(f"using shift_coords={pos_embed_rope_shift_coords} for rope new")
        logger.info(f"using rescale_coords={pos_embed_rope_rescale_coords} for rope new")
        logger.info(f"using jitter_coords={pos_embed_rope_jitter_coords} for rope new")
        logger.info(f"using dtype={pos_embed_rope_dtype} for rope new")
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=pos_embed_rope_base,
            min_period=pos_embed_rope_min_period,
            max_period=pos_embed_rope_max_period,
            normalize_coords=pos_embed_rope_normalize_coords,
            shift_coords=pos_embed_rope_shift_coords,
            jitter_coords=pos_embed_rope_jitter_coords,
            rescale_coords=pos_embed_rope_rescale_coords,
            dtype=dtype_dict[pos_embed_rope_dtype],
            device=device,
        )
        ffn_layer_cls = ffn_layer_dict[ffn_layer]
        ffn_ratio_sequence = [ffn_ratio] * depth
        
        if attn_mode in ["per-ca", "ca"]:
            blocks_list = [CrossAttentionBlock(
                                dim=embed_dim,
                                num_heads=num_heads,
                                ffn_ratio=ffn_ratio_sequence[i],
                                qkv_bias=qkv_bias,
                                proj_bias=proj_bias,
                                ffn_bias=ffn_bias,
                                drop_path=drop_path_rate,
                                norm_layer=norm_layer_cls,
                                act_layer=nn.GELU,
                                ffn_layer=ffn_layer_cls,
                                init_values=layerscale_init,
                                # mask_k_bias=mask_k_bias,
                                device=device,
                            ) for i in range(depth)]
        elif attn_mode == "alternating" or attn_mode == "alternating-reorder":
            # Mirrors Pi3's BlockRope-based alternating decoder (pure self-attention):
            #   even blocks → per-frame self-attention:  (B*N, P, D)
            #   odd  blocks → global  self-attention:    (B, N*P, D)
            # No separate context tensor — tokens from all views communicate via reshape.
            blocks_list = [SelfAttentionBlock(
                                dim=embed_dim,
                                num_heads=num_heads,
                                ffn_ratio=ffn_ratio_sequence[i],
                                qkv_bias=qkv_bias,
                                proj_bias=proj_bias,
                                ffn_bias=ffn_bias,
                                drop_path=drop_path_rate,
                                norm_layer=norm_layer_cls,
                                act_layer=nn.GELU,
                                ffn_layer=ffn_layer_cls,
                                init_values=layerscale_init,
                                device=device,
                            ) for i in range(depth)]
        elif attn_mode == "ca-sa":
            blocks_list_ca = [CrossAttentionBlock(
                                dim=embed_dim,
                                num_heads=num_heads,
                                ffn_ratio=ffn_ratio_sequence[i],
                                qkv_bias=qkv_bias,
                                proj_bias=proj_bias,
                                ffn_bias=ffn_bias,
                                drop_path=drop_path_rate,
                                norm_layer=norm_layer_cls,
                                act_layer=nn.GELU,
                                ffn_layer=ffn_layer_cls,
                                init_values=layerscale_init,
                                device=device,
                            ) for i in range(depth // 2)]
            blocks_list_sa = [SelfAttentionBlock(
                                dim=embed_dim,
                                num_heads=num_heads,
                                ffn_ratio=ffn_ratio_sequence[i],
                                qkv_bias=qkv_bias,
                                proj_bias=proj_bias,
                                ffn_bias=ffn_bias,
                                drop_path=drop_path_rate,
                                norm_layer=norm_layer_cls,
                                act_layer=nn.GELU,
                                ffn_layer=ffn_layer_cls,
                                init_values=layerscale_init,
                                device=device,
                            ) for i in range(depth // 2)]
            blocks_list = []
            for i in range(depth // 2):
                blocks_list.append(blocks_list_ca[i])
                blocks_list.append(blocks_list_sa[i])

        self.chunked_blocks = False
        self.blocks = nn.ModuleList(blocks_list)
        self.iterative_masking = iterative_masking
        self.iterative_mask_threshold = iterative_mask_threshold # 0 acts as sigmoid
        self.iterative_mask_start_layer = iterative_mask_start_layer
        self.iterative_mask_min_keep_ratio = iterative_mask_min_keep_ratio
        # This norm is applied to everything, or when untying, to patch and mask tokens.
        self.norm = norm_layer_cls(embed_dim)
        self.attn_mode = attn_mode
        self.sa_kv_mode = sa_kv_mode
        self.readout = readout

    def init_weights(self):
        self.rope_embed._init_weights()
        if self.n_storage_tokens > 0:
            nn.init.normal_(self.storage_tokens, std=0.02)
        named_apply(init_weights_vit, self)

    @staticmethod
    def _build_sa_attn_mask(query_mask, key_mask):
        """Build a (B, 1, Nq, Nq) attention mask/bias for self-attention from separate
        query and key masks.

        Args:
            query_mask: (B, Nq) — tokens that may ATTEND (e.g. object region).  Float or bool.
            key_mask:   (B, Nq) — tokens that may BE ATTENDED TO (e.g. subject region).  Float or bool.
        Returns:
            attn_mask: (B, 1, Nq, Nq) bool (hard gating) when masks are bool,
                       (B, 1, Nq, Nq) float (additive log-space bias) when masks are float,
                       or None if query_mask is None.
        """
        if query_mask is None:
            if key_mask is None:
                return None
            # All queries attend freely, but key masking must still be applied.
            query_mask = torch.ones_like(key_mask)
        B, Nq = query_mask.shape
        
        if query_mask.dtype == torch.bool:
            # --- Hard bool mask path (binary -inf gating) ---
            q_keep = query_mask
            if key_mask is None:
                k_keep = torch.ones(B, Nq, device=query_mask.device, dtype=torch.bool)
            else:
                if key_mask.dtype == torch.bool:
                    pass
                
                elif key_mask.dtype in [torch.float16, torch.float32, torch.bfloat16]:
                    raise NotImplementedError("float key_mask with bool query_mask is not implemented yet")
                    # for softmasking
                    
                k_keep = key_mask if key_mask.dtype == torch.bool else (key_mask > 0)

            attn_mask = q_keep[:, None, :, None] & k_keep[:, None, None, :]  # (B, 1, Nq, Nq)

            # Prevent NaN: if a row has no valid keys, force key[0] to be kept
            no_key = ~k_keep.any(dim=-1)
            if no_key.any():
                k_keep = k_keep.clone()
                k_keep[no_key, 0] = True
                attn_mask = q_keep[:, None, :, None] & k_keep[:, None, None, :]

            # Masked-out query positions still need at least one key to avoid NaN
            q_off = ~q_keep
            if q_off.any():
                attn_mask = attn_mask.clone()
                attn_mask[:, :, :, 0] |= q_off[:, None, :]

            # print("q_keep min/max/sum", q_keep.sum(-1))
            # print("k_keep min/max/sum", k_keep.sum(-1))

            # Convert bool → float additive bias required by xformers memory_efficient_attention.
            # xformers does NOT accept bool attn_bias; passing bool causes it to treat
            # True→1.0 / False→0.0 (inverted masking) which destroys attention with large N.
            # Convention: 0.0 = attend, -inf = block.
            # attn_mask = torch.zeros_like(attn_mask, dtype=torch.float32).masked_fill(~attn_mask, float('-inf'))
            # print("has non-finite?", ~torch.isfinite(attn_mask).all(), attn_mask.dtype, attn_mask.shape)
            if ~torch.isfinite(attn_mask).all():
                raise ValueError("Non-finite values in attention mask; check masking logic.")
        else:
            # --- Soft float bias path: mask ∈ [0,1] → log-space additive bias ∈ (-∞, 0] ---
            eps = 1e-6
            bias_q = torch.log(query_mask.float().clamp(min=eps))  # (B, Nq)
            if key_mask is not None:
                bias_k = torch.log(key_mask.float().clamp(min=eps))  # (B, Nq)
            else:
                bias_k = torch.zeros(B, Nq, device=query_mask.device, dtype=torch.float32)
            attn_mask = (bias_q[:, None, :, None] + bias_k[:, None, None, :])  # (B, 1, Nq, Nq)

        return attn_mask

    @staticmethod
    def _build_sa_attn_bias(query_mask, key_mask):
        """Alias for _build_sa_attn_mask for float soft-bias masks.
        Returns a (B, 1, Nq, Nq) float additive attention bias."""
        return RelationFieldTransformer._build_sa_attn_mask(query_mask, key_mask)

    def _prepend_storage_to_query(
        self, query: Tensor, query_masks: Optional[Tensor]
    ) -> Tuple[Tensor, Optional[Tensor], int]:
        """Prepend learnable register (storage) tokens to the query sequence.

        RoPE in CrossAttention skips the first ``n_storage_tokens`` positions (see
        ``CrossAttention._apply_rope_single``), so registers are not position-encoded.
        """
        r = self.n_storage_tokens
        if r <= 0 or self.storage_tokens is None:
            return query, query_masks, 0
        b = query.shape[0]
        reg = self.storage_tokens.expand(b, r, -1).to(device=query.device, dtype=query.dtype)
        x = torch.cat([reg, query], dim=1)
        if query_masks is not None:
            if query_masks.dtype == torch.bool:
                reg_mask = torch.ones(b, r, device=query_masks.device, dtype=torch.bool)
            else:
                reg_mask = torch.ones(b, r, device=query_masks.device, dtype=query_masks.dtype)
            query_masks = torch.cat([reg_mask, query_masks], dim=1)
        return x, query_masks, r

    @staticmethod
    def _strip_storage_from_query(x: Tensor, n_storage: int) -> Tensor:
        if n_storage <= 0:
            return x
        return x[:, n_storage:, :]

    def _readout_and_mask(
        self,
        x: Tensor,
        rel_embeds,
        n_storage: int = 0,
        in_imgs_for_upscaler=None,
        true_shape_for_upscaler=None,
        readout: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Upscale intermediate tokens to feature-grid resolution and optionally build an attention mask.

        Always returns ``(upsampled, mask)`` where:
          - ``upsampled`` : (B, D, hf, wf)  — feature-level projection of patch tokens.
          - ``mask``      : (B, n_st + Nq) bool, or None when ``readout=False``.

        When ``readout=True``, the mask is derived from cosine similarity between upsampled
        tokens and the relation embedding; tokens above ``iterative_mask_threshold`` are kept.
        A min-keep fallback prevents fully-masked rows.

        Args:
            x          : (B, n_st + Nq, D)  current decoder tokens (storage prepended).
            rel_embeds : (B, N_views, D) or (B, D)  relation embeddings.
            n_storage  : number of prepended storage tokens.
            readout    : if True, also compute and return the boolean attention mask.
        """
        B, N = rel_embeds.shape[:2]
        
        if self.attn_mode in ["per-ca", "ca"]:
            rel_embeds = rel_embeds.flatten(0, 1)
            x = x.reshape(B * N, -1, x.shape[-1])
        
        # Strip storage tokens; detach so the mask carries no gradient
        x_patch = x[:, n_storage:, :].detach()  # (B, Nq, D)

        H_it = int(true_shape_for_upscaler.min())
        W_it = int(true_shape_for_upscaler.max())
        height_it, width_it = true_shape_for_upscaler.T
        hw_it = (H_it, W_it) if (width_it >= height_it).all() else (W_it, H_it)
        
        readout_map = self.readout((x_patch, in_imgs_for_upscaler), hw_it, no_upsample=True)[1]
        # ca mode : (BN, D, Hf, Wf)

        if not readout or rel_embeds is None:
            return readout_map, None

        # Cosine similarity between each spatial token and the relation embedding
        readout_map_flat = readout_map.flatten(-2, -1)  # (B, D, hf*wf)
        sim = torch.einsum('bdp,bd->bp', readout_map_flat, rel_embeds)  # (B, hf*wf)

        mask_patch = sim > self.iterative_mask_threshold  # (B, Nq) bool

        # Fallback: if too few tokens survive, keep all to avoid NaN attention
        keep_ratio = mask_patch.float().mean(dim=-1)  # (B,)
        fallback = keep_ratio < self.iterative_mask_min_keep_ratio
        if fallback.any():
            mask_patch = mask_patch.clone()
            mask_patch[fallback] = True

        # Prepend always-kept mask for storage tokens
        if n_storage > 0:
            storage_mask = torch.ones(B, n_storage, device=x.device, dtype=torch.bool)
            mask_patch = torch.cat([storage_mask, mask_patch], dim=1)  # (B, n_st + Nq)

        if self.attn_mode in ["per-ca", "ca"] and readout:
            mask_patch = mask_patch.reshape(B, N * mask_patch.shape[-1])
            
        return readout_map, mask_patch

    def forward(
        self,
        query: Tensor,
        context: Tensor,
        hw_query: Optional[Tuple[int, int]] = None,
        query_masks=None,
        key_masks=None,
        return_intermediate: bool = False,
        rel_embeds=None,
        in_imgs_for_upscaler=None,
        true_shape_for_upscaler=None,
        deep_supervision: Optional[bool] = False,
        N: Optional[int] = None,
        chosen_view: Optional[Tensor] = None,  # (B,) reference-view index; required by sa_kv_mode="open"
    ) -> Tensor | Tuple[Tensor, List[Tensor]]:
        """
        Args:
            query: (BN, Nq, embed_dim) — query tokens ; target views
            context: (B, Nkv, embed_dim) — key/value tokens ; subject view
            hw_query: (H, W) of the query grid for RoPE; optional.
            return_intermediate: If True, return (final_output, intermediate_outputs) for deep supervision.
            query_masks: (B, Nq)
            rel_embeds: (B, N_views, predicate_dim)
        Returns:
            (B, Nq, embed_dim) — decoded query tokens, or (final, [intermediate_0, ...]) if return_intermediate.
        """
        rope = None
        if hw_query is not None:
            H, W = hw_query
            rope = self.rope_embed(H=H, W=W)
        x, query_masks, n_st = self._prepend_storage_to_query(query, query_masks)
        intermediate_outputs = [] if return_intermediate else None
        intermediate_readout = []
        n_blocks = len(self.blocks)
        seq_q = x.shape[1]  # n_st + P (used for alternating reshapes)

        # --- Pre-compute per-frame key mask for alternating mode ---
        # key_masks (s_masks) arrives as (B, P); broadcast to (B*N, n_st+P) once.
        if self.attn_mode == "alternating" or self.attn_mode == "alternating-reorder" and N is not None:
            _BN = x.shape[0]
            _B  = _BN // N
            if key_masks is not None:
                _km = key_masks  # (B, P)
                if n_st > 0:  # prepend always-True storage mask to match query_masks shape
                    _km = torch.cat([
                        torch.ones(_B, n_st, device=_km.device, dtype=_km.dtype),
                        _km,
                    ], dim=1)  # (B, n_st+P)
                # broadcast reference-frame mask to all N views: (B*N, n_st+P)
                _km_frame = _km.reshape(_B, 1, -1).expand(_B, N, -1).reshape(_BN, -1)
            else:
                _km_frame = None
        else:
            _km_frame = None

        # Single CropAug // batch 3
        # (Pdb) x.shape
        # [02:34:17.646231] torch.Size([3, 1776, 384])
        # (Pdb) context.shape
        # [02:34:19.231383] torch.Size([3, 888, 384])
        
        # MV setting // batch 2 ; src + tgt = 5
        # (Pdb) x.shape
        # [02:45:22.098849] torch.Size([2, 4440, 384])
        # (Pdb) context.shape
        # [02:45:23.972739] torch.Size([2, 888, 384])

        for i, blk in enumerate(self.blocks):
            if self.attn_mode == "alternating" or self.attn_mode == "alternating-reorder":
                # Mirrors Pi3's BlockRope alternating decoder — pure self-attention.
                # context is not used: all cross-view information flows via reshape.
                assert N is not None, "alternating mode requires N (num views per scene)"
                BN, seq_q_i, D_i = x.shape
                B_alt = BN // N
                n_hw = seq_q_i - n_st  # patch tokens per frame (storage excluded)

                reorder = int(self.attn_mode == "alternating-reorder")
                per_frame = ((i+ reorder) % 2 == 0)
                if per_frame:
                    # ---- per-frame self-attention: (B*N, seq_q, D) ----
                    # query_masks: (B*N, n_st+P)  key_masks broadcast: (B*N, n_st+P)
                    attn_mask_even = self._build_sa_attn_mask(query_masks, _km_frame)
                    x = blk(x, rope, attn_bias=attn_mask_even)
                else:
                    # ---- global self-attention: (B, N*seq_q, D) ----
                    # Tile rope N times so every frame's patches share the same spatial positions
                    # (mirrors Pi3: pos.reshape(B, N*hw, 2) keeps each frame's (row,col) intact).
                    sin, cos = rope
                    rope_g = (sin.repeat(N, 1), cos.repeat(N, 1))  # (N*HW, D_head)

                    if n_st > 0:
                        # Reorder to [all_storage | all_patches] so apply_rope prefix = N*n_st
                        # correctly covers all storage tokens (they are interleaved in the raw
                        # reshape but apply_rope only skips a contiguous leading prefix).
                        x_r = x.reshape(B_alt, N, seq_q_i, D_i)
                        x_s = x_r[:, :, :n_st, :].reshape(B_alt, N * n_st, D_i)
                        x_p = x_r[:, :, n_st:, :].reshape(B_alt, N * n_hw, D_i)
                        # Also reorder masks: [all_storage | all_patches]
                        if query_masks is not None:
                            qm_r = query_masks.reshape(B_alt, N, seq_q_i)
                            qm_g = torch.cat([qm_r[:, :, :n_st].reshape(B_alt, N*n_st),
                                              qm_r[:, :, n_st:].reshape(B_alt, N*n_hw)], dim=1)
                        else:
                            qm_g = None
                        if _km_frame is not None:
                            km_r = _km_frame.reshape(B_alt, N, seq_q_i)
                            km_g = torch.cat([km_r[:, :, :n_st].reshape(B_alt, N*n_st),
                                              km_r[:, :, n_st:].reshape(B_alt, N*n_hw)], dim=1)
                        else:
                            km_g = None
                        attn_mask_odd = self._build_sa_attn_mask(qm_g, km_g)
                        x_global = blk(torch.cat([x_s, x_p], dim=1), rope_g, attn_bias=attn_mask_odd)
                        # Restore interleaved [storage | patches] order per frame
                        x_s_o = x_global[:, :N * n_st, :].reshape(B_alt, N, n_st, D_i)
                        x_p_o = x_global[:, N * n_st:, :].reshape(B_alt, N, n_hw, D_i)
                        x = torch.cat([x_s_o, x_p_o], dim=2).reshape(BN, seq_q_i, D_i)
                    else:
                        # No storage tokens — simple reshape + tiled rope + reshaped masks
                        qm_g = query_masks.reshape(B_alt, N * seq_q_i) if query_masks is not None else None
                        km_g = _km_frame.reshape(B_alt, N * seq_q_i) if _km_frame is not None else None
                        attn_mask_odd = self._build_sa_attn_mask(qm_g, km_g)
                        x = blk(x.reshape(B_alt, N * seq_q_i, D_i), rope_g, attn_bias=attn_mask_odd)
                        x = x.reshape(BN, seq_q_i, D_i)
            elif self.attn_mode == "ca-sa":
                # Even blocks: global cross-attention (B, n_st+N*P, D) → context (B, P, D)
                # Odd  blocks: global self-attention  (B, n_st+N*P, D)
                assert N is not None, "ca-sa mode requires N (num views per scene)"
                sin, cos = rope

                if i % 2 == 0:
                    # ---- cross-attention: query (B, n_st+N*P, D) × context (B, P, D) ----
                    rope_q = (sin.repeat(N, 1), cos.repeat(N, 1))  # (N*HW, D_head)
                    rope_k = (sin, cos)                              # (HW, D_head)
                    x = blk(x, context, (rope_q, rope_k),
                            query_mask_or_query_mask_list=query_masks,
                            key_mask_or_key_mask_list=key_masks)
                else:
                    # ---- global self-attention: (B, n_st+N*P, D) ----
                    rope_g = (sin.repeat(N, 1), cos.repeat(N, 1))  # (N*HW, D_head)
                    # Expand key_masks (B, P) → (B, n_st+N*P) to match the global sequence
                    if key_masks is not None:
                        if self.sa_kv_mode == "open":
                            # option-3 (open): reference(chosen) view → subject-only keys;
                            # all non-reference views → fully open keys (every patch is a valid key).
                            # Fixes the current behavior that replicates the reference-view subject
                            # mask onto every view (view0 subject coords propagated to view1~N).
                            assert chosen_view is not None, "sa_kv_mode='open' requires chosen_view (B,)"
                            Bk, P = key_masks.shape
                            b_idx_sa = torch.arange(Bk, device=key_masks.device)
                            km_g = key_masks.new_ones(Bk, N, P)      # all views open
                            km_g[b_idx_sa, chosen_view] = key_masks  # reference view: subject only
                            km_g = km_g.reshape(Bk, N * P)           # (B, N*P)
                        else:
                            # prev (current): replicate chosen-view subject mask onto every view slot.
                            km_g = key_masks.repeat(1, N)  # (B, N*P)
                        if n_st > 0:
                            km_g = torch.cat([
                                torch.ones(x.shape[0], n_st, device=km_g.device, dtype=km_g.dtype),
                                km_g,
                            ], dim=1)  # (B, n_st+N*P)
                    else:
                        km_g = None
                    attn_mask_sa = self._build_sa_attn_mask(query_masks, km_g)
                    x = blk(x, rope_g, attn_bias=attn_mask_sa)

            else:
                # prev: has RoPE Error ; just provide rope directly to cross-attention, which makes strange embedding allocation
                # Fix
                sin, cos = rope
                rope_q = (sin.repeat(N, 1), cos.repeat(N, 1))
                rope_k = (sin, cos)
                
                x = blk(x, context, (rope_q, rope_k),
                        query_mask_or_query_mask_list=query_masks,
                        key_mask_or_key_mask_list=key_masks)  # (B, n_st+Nq, D)

            # Capture intermediate token output for deep supervision
            if return_intermediate:
                xi = self.norm(x)
                intermediate_outputs.append(self._strip_storage_from_query(xi, n_st))

            is_last = (i == n_blocks - 1)
            # readout: update query mask for the NEXT block (skip warmup layers and last block)
            readout = self.iterative_masking and i >= self.iterative_mask_start_layer and not is_last
            # Skip upscaling on the last block: RelationDecoder will upscale dec_out itself
            if readout or (deep_supervision and not is_last):
                upsampled, new_mask = self._readout_and_mask(
                    x, rel_embeds,
                    n_storage=n_st,
                    in_imgs_for_upscaler=in_imgs_for_upscaler,
                    true_shape_for_upscaler=true_shape_for_upscaler,
                    readout=readout,
                )
                
                if readout:
                    query_masks = new_mask # (BN, Nq) bool
                if deep_supervision and not is_last:
                    intermediate_readout.append(upsampled)

        out = self.norm(x)
        out = self._strip_storage_from_query(out, n_st)
        # intermediate_outputs has one entry per block; the last duplicates `out` after norm.
        # intermediate_readout has n_blocks-1 entries (last block excluded, read out by caller).
        # RelationDecoder is responsible for slicing these lists.
        return out, intermediate_outputs, intermediate_readout

    def forward_features_list(
        self,
        query_list: List[Tensor],
        context_list: List[Tensor],
        hw_list: Optional[List[Tuple[int, int]]] = None,
    ) -> List[Tensor]:
        if hw_list is None:
            hw_list = [None] * len(query_list)
        out_list = []
        for q, c, hw in zip(query_list, context_list, hw_list):
            out_list.append(self.forward(q, c, hw_query=hw))
        return out_list

    def forward_features(
        self,
        query: Tensor | List[Tensor],
        context: Tensor | List[Tensor],
        hw_query: Optional[Tuple[int, int]] | Optional[List[Tuple[int, int]]] = None,
    ) -> Tensor | List[Tensor]:
        if isinstance(query, Tensor):
            return self.forward(query, context, hw_query=hw_query)
        return self.forward_features_list(query, context, hw_list=hw_query)

    def _get_intermediate_layers_not_chunked(
        self,
        query: Tensor,
        context: Tensor,
        n: int = 1,
        hw_query: Optional[Tuple[int, int]] = None,
    ) -> List[Tensor]:
        rope = self.rope_embed(H=hw_query[0], W=hw_query[1]) if hw_query else None
        output, total = [], len(self.blocks)
        blocks_to_take = range(total - n, total) if isinstance(n, int) else n
        x, _, n_st = self._prepend_storage_to_query(query, None)
        for i, blk in enumerate(self.blocks):
            x = blk(x, context, rope)
            if i in blocks_to_take:
                output.append(self._strip_storage_from_query(x, n_st))
        return output

    def _get_intermediate_layers(
        self,
        query: Tensor,
        context: Tensor,
        n: Union[int, Sequence[int]] = 1,
        hw_query: Optional[Tuple[int, int]] = None,
        norm: bool = True,
    ) -> Tuple[Tensor, ...]:
        outputs = self._get_intermediate_layers_not_chunked(query, context, n=n, hw_query=hw_query)
        if norm:
            outputs = [self.norm(out) for out in outputs]
        return tuple(outputs)