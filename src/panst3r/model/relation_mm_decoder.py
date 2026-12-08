# Copyright (C) 2025-present Naver Corporation. All rights reserved.
"""Relation MM Decoder with text conditioning via cross-attention (PWAM-style)."""

import torch
import torch.nn.functional as F
from torch import nn

from panst3r.model.text_encoder import TextEncoder
from panst3r.utils import transpose_to_landscape, batched_map

def dummy_input_mixer(x, pos):
    """Dummy input mixer that does nothing. Used when no input mixer is provided."""
    return x


class SpatialImageLanguageAttention(nn.Module):
    """Spatial Image-Language Attention: cross-attention between visual (query) and text (key/value).
    Reference: MVGGT's spatial image-language attention for referring segmentation."""

    def __init__(self, v_in_channels, l_in_channels, key_channels, value_channels, out_channels=None, num_heads=1):
        super().__init__()
        self.v_in_channels = v_in_channels
        self.l_in_channels = l_in_channels
        self.out_channels = out_channels or value_channels
        self.key_channels = key_channels
        self.value_channels = value_channels
        self.num_heads = num_heads

        self.f_key = nn.Sequential(nn.Conv1d(self.l_in_channels, self.key_channels, kernel_size=1, stride=1))
        self.f_query = nn.Sequential(
            nn.Conv1d(self.v_in_channels, self.key_channels, kernel_size=1, stride=1),
            nn.InstanceNorm1d(self.key_channels),
        )
        self.f_value = nn.Sequential(nn.Conv1d(self.l_in_channels, self.value_channels, kernel_size=1, stride=1))
        self.W = nn.Sequential(
            nn.Conv1d(self.value_channels, self.out_channels, kernel_size=1, stride=1),
            nn.InstanceNorm1d(self.out_channels),
        )

    def forward(self, x, l, l_mask):
        # x : (B, N_views * patch_dim, ch)
        # l : (B, N_views, ch)
        # l_mask: (B, 1, N_views)
        B, HW = x.size(0), x.size(1)
        x = x.permute(0, 2, 1)  #  (B, N_views * patch_dim, ch) -> (B, ch, N_views * patch_dim)
        l = l.permute(0, 2, 1)  # (B, N_views, ch) -> (B, ch, N_views)
        # l_mask = l_mask.permute(0, 2, 1)  # (B, 1, N_l)

        query = self.f_query(x).permute(0, 2, 1)  # (B, H*W, key_channels)
        key = self.f_key(l) # (B, patch_dim, N_views)
        value = self.f_value(l) # (B, patch_dim, N_views)
        key = key * l_mask # (B, patch_dim, N_views)
        value = value * l_mask # (B, patch_dim, N_views)
        n_l = value.size(-1)

        query = query.reshape(B, HW, self.num_heads, self.key_channels // self.num_heads).permute(0, 2, 1, 3)
        key = key.reshape(B, self.num_heads, self.key_channels // self.num_heads, n_l)
        value = value.reshape(B, self.num_heads, self.value_channels // self.num_heads, n_l)
        l_mask = l_mask.unsqueeze(1)  # (B, 1, 1, N_l)

        sim_map = torch.matmul(query, key) * (self.key_channels ** -0.5)
        sim_map = sim_map + (1e4 * l_mask - 1e4)
        sim_map = F.softmax(sim_map, dim=-1)

        out = torch.matmul(sim_map, value.permute(0, 1, 3, 2)) # (B, num_heads, HW, self.value_channels//self.num_heads)
        out = out.permute(0, 2, 1, 3).contiguous().reshape(B, HW, self.value_channels)
        out = out.permute(0, 2, 1)
        out = self.W(out)
        out = out.permute(0, 2, 1)  # (B, H*W, out_channels)
        return out


class PWAM(nn.Module):
    """Pixel-Word Alignment Module: fuses visual features with text via cross-attention.
    Reference: MVGGT's PWAM for referring segmentation."""

    def __init__(self, dim, v_in_channels, l_in_channels, key_channels, value_channels, num_heads=0, dropout=0.0):
        super().__init__()
        self.vis_project = nn.Sequential(
            nn.Conv1d(dim, dim, 1, 1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.image_lang_att = SpatialImageLanguageAttention(
            v_in_channels, l_in_channels, key_channels, value_channels,
            out_channels=value_channels, num_heads=num_heads,
        )
        self.project_mm = nn.Sequential(
            nn.Conv1d(value_channels, value_channels, 1, 1),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x, l, l_mask):
        vis = self.vis_project(x.permute(0, 2, 1))  # (B, dim, H*W)
        # print("[DEBUG] PWAM : ", x.shape, l.shape, l_mask.shape)
        lang = self.image_lang_att(x, l, l_mask)  # (B, H*W, dim)
        lang = lang.permute(0, 2, 1)  # (B, dim, H*W)
        mm = torch.mul(vis, lang)
        mm = self.project_mm(mm)
        mm = mm.permute(0, 2, 1)  # (B, H*W, dim)
        return mm


class RelationMMDecoder(nn.Module):
    """Relation decoding head with text conditioning via cross-attention (PWAM-style).
    Predicts relation masks per relation pair by cross-attending query features to context,
    with predicate (text) embeddings applied as conditioning through cross-attention.
    Optionally injects vggt_encoder features (ControlNet-style)."""

    def __init__(
        self,
        input_mixer=None,
        upscaler=None,
        fpn_dim: list = None,
        hidden_dim: int = 768,
        mask_dim: int = 256,
        ff_dim: int = 2048,
        num_queries: int = 200,
        num_heads: int = 8,
        dec_layers: int = 6,
        text_encoder: str = 'siglip',
        fixed_vocab: bool = True,
        label_mode: str = 'sigmoid',
        close_vocab: bool = False,
        vocab_size: int = None,
        landscape_only: bool = True,
        deep_supervision: bool = False,
        predicate_dim: int = 1024,
        use_text_condition: bool = True,
        use_vggt_injection: bool = False,
        num_fusion_layers: int = 6,
        vggt_inject_dim: int = None,
        deep_supervision_no_upsample: bool = True,
        attn_mode: str = "per-ca",
        **unused_kwargs,
    ):
        super().__init__()
        if fpn_dim is None:
            fpn_dim = [768]
        assert upscaler is not None, 'Upscaler module must be provided'

        self._supported_attn_modes = {"per-ca", "ca", "alternating", "ca-sa", "alternating-reorder"}
        if attn_mode not in self._supported_attn_modes:
            raise ValueError(
                f"Unsupported attn_mode='{attn_mode}'. "
                f"Supported modes: {sorted(self._supported_attn_modes)}"
            )
        self.attn_mode = attn_mode

        self.input_mixer = input_mixer if input_mixer is not None else dummy_input_mixer
        self.upscaler = upscaler
        self._upscaler_wrapper = transpose_to_landscape(upscaler, activate=landscape_only, dims=(2, 3))
        self.text_encoder = TextEncoder(text_encoder, out_dim=hidden_dim, fixed_vocab=fixed_vocab)
        self.label_mode = label_mode
        self.hidden_dim = hidden_dim
        self.use_text_condition = use_text_condition
        self.use_vggt_injection = use_vggt_injection
        self.predicate_dim = predicate_dim
        self.dec_layers = dec_layers
        self.num_fusion_layers = num_fusion_layers

        self.decoder = RelationFieldMMTransformer(
            embed_dim=hidden_dim,
            depth=dec_layers,
            num_heads=num_heads,
            ffn_ratio=ff_dim / hidden_dim,
            qkv_bias=True,
            drop_path_rate=0.0,
            norm_layer="layernorm",
            ffn_layer="mlp",
            use_text_condition=use_text_condition,
            num_fusion_layers=num_fusion_layers,
            num_heads_fusion=num_heads,
            attn_mode=attn_mode,
        )
        self.patch_size = getattr(upscaler, "patch_size", 14)
        self.deep_supervision = deep_supervision
        self.close_vocab = close_vocab
        self.vocab_size = vocab_size
        self.deep_supervision_no_upsample = deep_supervision_no_upsample

        if use_text_condition:
            self.text_proj = nn.Linear(predicate_dim, hidden_dim)
            start_index = dec_layers - num_fusion_layers
            self.layer_indices = list(range(start_index, dec_layers))
            self.layer_indices_map = {global_idx: local_idx for local_idx, global_idx in enumerate(self.layer_indices)}
            self.fusion_modules = nn.ModuleList([
                PWAM(
                    dim=hidden_dim,
                    v_in_channels=hidden_dim,
                    l_in_channels=hidden_dim,
                    key_channels=hidden_dim,
                    value_channels=hidden_dim,
                    num_heads=num_heads,
                )
                for _ in range(num_fusion_layers)
            ])
            self.res_gate = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim, bias=False),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim, bias=False),
                nn.Tanh(),
            )

        if use_vggt_injection:
            inject_in_dim = vggt_inject_dim if vggt_inject_dim is not None else hidden_dim
            self.vggt_injectors = nn.ModuleList()
            for _ in range(num_fusion_layers):
                zero_conv = nn.Linear(inject_in_dim, hidden_dim)
                nn.init.zeros_(zero_conv.weight)
                nn.init.zeros_(zero_conv.bias)
                self.vggt_injectors.append(zero_conv)

        if close_vocab:
            if self.label_mode == "instance":
                raise NotImplementedError("[ERROR] : Close-vocab setting ver.Instance/Panoptic is not supported yet.")
            elif self.label_mode == "semantic":
                pass

    def forward(
        self,
        in_feats,
        in_imgs,
        pos,
        true_shape,
        classes,
        max_bs=None,
        outdevice=None,
        memory_queries=None,
        multi_ar=False,
        vggt_features=None,
        **kwargs,
    ):
        rel_embeds = kwargs['conditions']['predicate_embeds']  # (B, N_views, predicate_dim)
        s_masks = kwargs['conditions']['s_masks']              # (B, N_views, H, W)
        o_masks = kwargs['conditions']['o_masks']              # (B, N_views, H, W)
        not_none = kwargs['conditions']['not_none']            # (B, N_views)
        chosen_view = kwargs['conditions']['chosen_view_idx']  # (B,)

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
        )
        dim = cat_feats.shape[-1]

        true_shape_cpu = true_shape if true_shape.device.type == "cpu" else true_shape.cpu()
        H = int(true_shape_cpu[0, 0, 0].item())
        W = int(true_shape_cpu[0, 0, 1].item())
        H_f = max(1, H // self.patch_size)
        W_f = max(1, W // self.patch_size)
        hw_query = (H_f, W_f)

        expected_p = H_f * W_f
        if expected_p != num_patches:
            raise ValueError(
                f"Patch grid mismatch: encoder produced num_patches={num_patches}, "
                f"but self.patch_size={self.patch_size} on true_shape ({H},{W}) gives {expected_p}. "
                f"Check upscaler.patch_size."
            )

        in_imgs_for_upscaler = in_imgs.flatten(0, 1)              # (B*N, C, H, W)
        true_shape_for_upscaler = true_shape.reshape(B * N, 2)

        b_idx = torch.arange(B, device=cat_feats.device)

        s_masks_tokens = self.prepare_masks_for_attn(
            s_masks, true_shape, patch_size=self.patch_size, flatten=False
        )  # (B, N, P)
        o_masks_tokens = self.prepare_masks_for_attn(
            o_masks, true_shape, patch_size=self.patch_size, flatten=False
        )  # (B, N, P)

        # --- Attention shape adaptation (mirrors relation_decoder.py) ---
        # query/context naming follows existing mm_decoder convention:
        # query = reference (chosen-view, broadcast), context = target (multi-view).
        if self.attn_mode == "per-ca":
            # query=(B*N, P, D), context=(B*N, P, D); per-frame cross-attention
            reference_tokens = cat_feats[b_idx, chosen_view, :, :]                     # (B, P, D)
            reference_tokens = reference_tokens.reshape(B, 1, num_patches, dim).expand(B, N, num_patches, dim)
            reference_tokens = reference_tokens.reshape(B * N, num_patches, dim)
            target_tokens = cat_feats.reshape(B * N, num_patches, dim)
            s_masks_attn = s_masks_tokens.reshape(B * N, num_patches)
            o_masks_attn = None if multiview else o_masks_tokens.reshape(B * N, num_patches)
        elif self.attn_mode == "ca":
            # query=(B, N*P, D)=target-global, context=(B, P, D)=reference
            reference_tokens = cat_feats[b_idx, chosen_view, :, :]                     # (B, P, D)
            target_tokens = cat_feats.reshape(B, N * num_patches, dim)                 # (B, N*P, D)
            s_masks_attn = s_masks_tokens.reshape(B, N * num_patches)
            o_masks_attn = None if multiview else o_masks_tokens.reshape(B, N * num_patches)
        elif self.attn_mode in ("alternating", "alternating-reorder"):
            # Pure self-attention: context unused; target holds all N frames flattened to (B*N, P, D).
            reference_tokens = cat_feats[b_idx, chosen_view, :, :]                     # (B, P, D) — unused
            target_tokens = cat_feats.reshape(B * N, num_patches, dim)                 # (B*N, P, D)
            s_masks_attn = s_masks_tokens.reshape(B * N, num_patches)
            o_masks_attn = None if multiview else o_masks_tokens.reshape(B * N, num_patches)
        elif self.attn_mode == "ca-sa":
            # Even blocks: global cross-attention (B, N*P, D) × (B, P, D)
            # Odd  blocks: global self-attention  (B, N*P, D)
            reference_tokens = cat_feats[b_idx, chosen_view, :, :]                     # (B, P, D)
            target_tokens = cat_feats.reshape(B, N * num_patches, dim)                 # (B, N*P, D)
            s_masks_attn = s_masks_tokens.reshape(B, N * num_patches)
            o_masks_attn = None if multiview else o_masks_tokens.reshape(B, N * num_patches)
        else:
            raise AssertionError(f"Unexpected attn_mode={self.attn_mode}")

        # Text embeds: prepare both shapes; transformer picks based on x's leading dim.
        # - per-frame shape (B*N, 1, D) when x is (B*N, P, D)
        # - global shape   (B,   N, D) when x is (B,  N*P, D)
        text_embeds_per_frame = None
        text_mask_per_frame = None
        text_embeds_global = None
        text_mask_global = None
        if self.use_text_condition and rel_embeds is not None:
            proj = self.text_proj(rel_embeds)                                          # (B, N, D)
            text_embeds_per_frame = proj.reshape(B * N, 1, self.hidden_dim)            # (B*N, 1, D)
            text_mask_per_frame = torch.ones(B * N, 1, 1, device=proj.device, dtype=proj.dtype)
            text_embeds_global = proj                                                  # (B, N, D)
            text_mask_global = torch.ones(B, 1, N, device=proj.device, dtype=proj.dtype)

        vggt_inject_feats = None
        if self.use_vggt_injection and vggt_features is not None:
            if isinstance(vggt_features, dict):
                vggt_feats = vggt_features['vggt_tokens']
            else:
                vggt_feats = vggt_features
            if vggt_feats is not None:
                vggt_feats = vggt_feats.reshape(B, N, num_patches, -1).reshape(B * N, num_patches, -1)
                vggt_inject_feats = vggt_feats

        # Decoder query/context selection per mode:
        #  per-ca:        query=reference-broadcast(B*N,P,D), context=target(B*N,P,D)
        #  ca / ca-sa:    query=target(B,N*P,D),              context=reference(B,P,D)
        #  alternating*:  query=target(B*N,P,D)               (context unused)
        if self.attn_mode in ("ca", "ca-sa", "alternating", "alternating-reorder"):
            decoder_query = target_tokens
            decoder_context = reference_tokens
        else:  # per-ca
            decoder_query = reference_tokens
            decoder_context = target_tokens

        # Always request intermediates so DPTHead has per-block hidden states available.
        dec_out, intermediate_outputs = self.decoder(
            decoder_query,
            decoder_context,
            hw_query=hw_query,
            query_masks=s_masks_attn,
            key_masks=o_masks_attn,
            text_embeds_per_frame=text_embeds_per_frame,
            text_mask_per_frame=text_mask_per_frame,
            text_embeds_global=text_embeds_global,
            text_mask_global=text_mask_global,
            fusion_modules=self.fusion_modules if self.use_text_condition else None,
            res_gate=self.res_gate if self.use_text_condition else None,
            layer_indices_map=self.layer_indices_map if self.use_text_condition else None,
            vggt_inject_feats=vggt_inject_feats,
            vggt_injectors=self.vggt_injectors if self.use_vggt_injection else None,
            return_intermediate=True,
            N=N,
        )

        if self.attn_mode in ("ca", "ca-sa"):
            dec_out = dec_out.reshape(B, N, num_patches, dim).flatten(0, 1)
            intermediate_outputs = [x.reshape(B, N, num_patches, dim).flatten(0, 1) for x in intermediate_outputs]

        if hasattr(self.upscaler, 'tag') and self.upscaler.tag == "DPTHead":
            H_img = int(true_shape_for_upscaler.min())
            W_img = int(true_shape_for_upscaler.max())
            rel_out = self.upscaler.forward_for_upscaler(
                intermediate_outputs, in_imgs_for_upscaler, (H_img, W_img)
            )
            if self.deep_supervision:
                return {"relout": rel_out, "aux_outputs": []}
            return rel_out

        dim = dec_out.shape[-1]
        dec_out = dec_out.reshape(-1, num_patches, dim)

        def _dec_out_to_rel_out(dec_out_flat, no_upsample=False):
            dim_d = dec_out_flat.shape[-1]
            dec_flat = dec_out_flat.reshape(-1, num_patches, dim_d)
            _, mask_f = self._upscaler_wrapper(
                (dec_flat, in_imgs_for_upscaler), true_shape_for_upscaler, no_upsample=no_upsample
            )
            return mask_f

        rel_out = _dec_out_to_rel_out(dec_out)

        if self.deep_supervision:
            dec_aux_list = intermediate_outputs[:-1]
            aux_outputs = [
                {"relout": _dec_out_to_rel_out(aux_dec, no_upsample=self.deep_supervision_no_upsample)}
                for aux_dec in dec_aux_list
            ]
            return {"relout": rel_out, "aux_outputs": aux_outputs}
        return rel_out

    def prepare_masks_for_attn(self, masks, true_shape, patch_size=14, block=False, flatten=True):
        if block:
            return None
        if masks.ndim != 4:
            raise ValueError(f"`masks` must be (B,N,H,W), got {tuple(masks.shape)}")
        B, N, H, W = masks.shape
        h_t = max(1, H // patch_size)
        w_t = max(1, W // patch_size)
        masks_2d = masks.reshape(-1, 1, H, W)
        masks_2d = F.max_pool2d(masks_2d, kernel_size=patch_size, stride=patch_size)
        masks_2d = (masks_2d > 0.0).bool()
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


class RelationFieldMMTransformer(nn.Module):
    """Cross-attention stack with optional text conditioning via PWAM fusion.
    Query tokens attend to context tokens. At selected layers, applies text fusion
    (cross-attention between hidden state and projected text embedding) and optionally
    vggt feature injection (ControlNet-style)."""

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
        use_text_condition: bool = True,
        num_fusion_layers: int = 6,
        num_heads_fusion: int = 12,
        attn_mode: str = "per-ca",
        **ignored_kwargs,
    ):
        super().__init__()
        if len(ignored_kwargs) > 0:
            logger.warning(f"Ignored kwargs: {ignored_kwargs}")
        del ignored_kwargs

        norm_layer_cls = norm_layer_dict[norm_layer]

        self.num_features = self.embed_dim = embed_dim
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.use_text_condition = use_text_condition
        self.num_fusion_layers = num_fusion_layers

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

        self.attn_mode = attn_mode
        if attn_mode in ("per-ca", "ca"):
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
                                device=device,
                            ) for i in range(depth)]
        elif attn_mode in ("alternating", "alternating-reorder"):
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
        else:
            raise ValueError(f"Unsupported attn_mode={attn_mode}")

        self.chunked_blocks = False
        self.blocks = nn.ModuleList(blocks_list)
        self.norm = norm_layer_cls(embed_dim)

    @staticmethod
    def _build_sa_attn_mask(query_mask, key_mask):
        """Build (B, 1, Nq, Nq) attention mask/bias for self-attention. Mirrors RelationFieldTransformer."""
        if query_mask is None:
            if key_mask is None:
                return None
            query_mask = torch.ones_like(key_mask)
        B, Nq = query_mask.shape

        if query_mask.dtype == torch.bool:
            q_keep = query_mask
            if key_mask is None:
                k_keep = torch.ones(B, Nq, device=query_mask.device, dtype=torch.bool)
            else:
                k_keep = key_mask if key_mask.dtype == torch.bool else (key_mask > 0)

            attn_mask = q_keep[:, None, :, None] & k_keep[:, None, None, :]
            no_key = ~k_keep.any(dim=-1)
            if no_key.any():
                k_keep = k_keep.clone()
                k_keep[no_key, 0] = True
                attn_mask = q_keep[:, None, :, None] & k_keep[:, None, None, :]
            q_off = ~q_keep
            if q_off.any():
                attn_mask = attn_mask.clone()
                attn_mask[:, :, :, 0] |= q_off[:, None, :]
            if ~torch.isfinite(attn_mask).all():
                raise ValueError("Non-finite values in attention mask; check masking logic.")
        else:
            eps = 1e-6
            bias_q = torch.log(query_mask.float().clamp(min=eps))
            if key_mask is not None:
                bias_k = torch.log(key_mask.float().clamp(min=eps))
            else:
                bias_k = torch.zeros(B, Nq, device=query_mask.device, dtype=torch.float32)
            attn_mask = (bias_q[:, None, :, None] + bias_k[:, None, None, :])
        return attn_mask

    def init_weights(self):
        self.rope_embed._init_weights()
        named_apply(init_weights_vit, self)

    def forward(
        self,
        query: Tensor,
        context: Tensor,
        hw_query: Optional[Tuple[int, int]] = None,
        query_masks=None,
        key_masks=None,
        text_embeds_per_frame: Optional[Tensor] = None,
        text_mask_per_frame: Optional[Tensor] = None,
        text_embeds_global: Optional[Tensor] = None,
        text_mask_global: Optional[Tensor] = None,
        fusion_modules: Optional[nn.ModuleList] = None,
        res_gate: Optional[nn.Module] = None,
        layer_indices_map: Optional[dict] = None,
        vggt_inject_feats: Optional[Tensor] = None,
        vggt_injectors: Optional[nn.ModuleList] = None,
        return_intermediate: bool = False,
        N: Optional[int] = None,
    ) -> Tensor | Tuple[Tensor, List[Tensor]]:
        rope = None
        if hw_query is not None:
            H, W = hw_query
            rope = self.rope_embed(H=H, W=W)

        x = query
        intermediate_outputs = [] if return_intermediate else None
        n_blocks = len(self.blocks)

        # Pre-broadcast per-frame key mask once for alternating mode (mirrors relation_decoder).
        if self.attn_mode in ("alternating", "alternating-reorder") and N is not None:
            _BN = x.shape[0]
            _B = _BN // N
            if key_masks is not None:
                _km_frame = key_masks.reshape(_B, 1, -1).expand(_B, N, -1).reshape(_BN, -1)
            else:
                _km_frame = None
        else:
            _km_frame = None

        for i, blk in enumerate(self.blocks):
            if self.attn_mode in ("alternating", "alternating-reorder"):
                assert N is not None, "alternating mode requires N (num views per scene)"
                BN, seq_q_i, D_i = x.shape
                B_alt = BN // N

                reorder = int(self.attn_mode == "alternating-reorder")
                per_frame = ((i + reorder) % 2 == 0)
                if per_frame:
                    attn_mask_even = self._build_sa_attn_mask(query_masks, _km_frame)
                    x = blk(x, rope, attn_bias=attn_mask_even)
                else:
                    sin, cos = rope
                    rope_g = (sin.repeat(N, 1), cos.repeat(N, 1))
                    qm_g = query_masks.reshape(B_alt, N * seq_q_i) if query_masks is not None else None
                    km_g = _km_frame.reshape(B_alt, N * seq_q_i) if _km_frame is not None else None
                    attn_mask_odd = self._build_sa_attn_mask(qm_g, km_g)
                    x = blk(x.reshape(B_alt, N * seq_q_i, D_i), rope_g, attn_bias=attn_mask_odd)
                    x = x.reshape(BN, seq_q_i, D_i)

            elif self.attn_mode == "ca-sa":
                assert N is not None, "ca-sa mode requires N (num views per scene)"
                sin, cos = rope
                if i % 2 == 0:
                    # Global cross-attention: query (B, N*P, D) × context (B, P, D)
                    rope_q = (sin.repeat(N, 1), cos.repeat(N, 1))
                    rope_k = (sin, cos)
                    x = blk(x, context, (rope_q, rope_k),
                            query_mask_or_query_mask_list=query_masks,
                            key_mask_or_key_mask_list=key_masks)
                else:
                    # Global self-attention
                    rope_g = (sin.repeat(N, 1), cos.repeat(N, 1))
                    if key_masks is not None:
                        km_g = key_masks  # already (B, N*P) from caller
                    else:
                        km_g = None
                    attn_mask_sa = self._build_sa_attn_mask(query_masks, km_g)
                    x = blk(x, rope_g, attn_bias=attn_mask_sa)

            elif self.attn_mode == "ca":
                # Global cross-attention: query (B, N*P, D) × context (B, P, D)
                assert N is not None, "ca mode requires N (num views per scene)"
                sin, cos = rope
                rope_q = (sin.repeat(N, 1), cos.repeat(N, 1))
                rope_k = (sin, cos)
                x = blk(x, context, (rope_q, rope_k),
                        query_mask_or_query_mask_list=query_masks,
                        key_mask_or_key_mask_list=key_masks)

            else:  # per-ca
                x = blk(
                    x,
                    context,
                    rope,
                    query_mask_or_query_mask_list=query_masks,
                    key_mask_or_key_mask_list=key_masks,
                )

            # --- Text fusion (PWAM) + optional vggt injection ---
            if self.use_text_condition and fusion_modules is not None and res_gate is not None and layer_indices_map is not None:
                if i in layer_indices_map:
                    # Pick text variant matching x's leading batch dim.
                    if x.shape[0] == (text_embeds_per_frame.shape[0] if text_embeds_per_frame is not None else -1):
                        t_emb, t_mask = text_embeds_per_frame, text_mask_per_frame
                    elif x.shape[0] == (text_embeds_global.shape[0] if text_embeds_global is not None else -1):
                        t_emb, t_mask = text_embeds_global, text_mask_global
                    else:
                        t_emb, t_mask = None, None

                    if t_emb is not None and t_mask is not None:
                        local_idx = layer_indices_map[i]
                        fusion_module = fusion_modules[local_idx]
                        x_residual = fusion_module(x, t_emb, t_mask)
                        x = x + (res_gate(x_residual) * x_residual)
                        if vggt_inject_feats is not None and vggt_injectors is not None and local_idx < len(vggt_injectors):
                            # vggt_inject_feats arrives as (B*N, P, D); reshape if x is (B, N*P, D).
                            inj = vggt_inject_feats
                            if inj.shape[0] != x.shape[0] and N is not None:
                                inj = inj.reshape(x.shape[0], -1, inj.shape[-1])
                            control_signal = vggt_injectors[local_idx](inj)
                            x = x + control_signal

            if return_intermediate:
                intermediate_outputs.append(self.norm(x))

        out = self.norm(x)
        if return_intermediate:
            # Full-length list (n_blocks); last entry duplicates `out`.
            # Caller slices for aux supervision or passes whole list to DPTHead.
            return out, intermediate_outputs
        return out
