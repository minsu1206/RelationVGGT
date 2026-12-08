# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
from typing import List, Tuple

import torch
import torch.nn.functional as F
from ..utils import cat_keep_shapes, uncat_with_shapes
from torch import Tensor, nn


# RoPE-related functions:
def rope_rotate_half(x: Tensor) -> Tensor:
    # x:   [ x0  x1  x2  x3  x4  x5]
    # out: [-x3 -x4 -x5  x0  x1  x2]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    # x:   [..., D], eg [x0,     x1,   x2,   x3,   x4,   x5]
    # sin: [..., D], eg [sin0, sin1, sin2, sin0, sin1, sin2]
    # cos: [..., D], eg [cos0, cos1, cos2, cos0, cos1, cos2]
    return (x * cos) + (rope_rotate_half(x) * sin)


class LinearKMaskedBias(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            self.register_buffer("bias_mask", torch.full_like(self.bias, fill_value=math.nan))

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = self.bias * self.bias_mask.to(self.bias.dtype) if self.bias is not None else None
        return F.linear(input, self.weight, masked_bias)


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        linear_class = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(self, q: Tensor, k: Tensor, rope: Tensor | Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        # All operations will use the dtype of rope, the output is cast back to the dtype of q and k
        q_dtype = q.dtype
        k_dtype = k.dtype
        sin, cos = rope
        rope_dtype = sin.dtype
        q = q.to(dtype=rope_dtype)
        k = k.to(dtype=rope_dtype)
        N = q.shape[-2]
        prefix = N - sin.shape[-2]
        assert prefix >= 0
        q_prefix = q[:, :, :prefix, :]
        q = rope_apply(q[:, :, prefix:, :], sin, cos)  # [B, head, hw, D//head]
        q = torch.cat((q_prefix, q), dim=-2)  # [B, head, N, D//head]
        k_prefix = k[:, :, :prefix, :]
        k = rope_apply(k[:, :, prefix:, :], sin, cos)  # [B, head, hw, D//head]
        k = torch.cat((k_prefix, k), dim=-2)  # [B, head, N, D//head]
        q = q.to(dtype=q_dtype)
        k = k.to(dtype=k_dtype)
        return q, k

    def forward(self, x: Tensor, attn_bias=None, rope: Tensor = None) -> Tensor:
        qkv = self.qkv(x)
        attn_v = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def forward_list(self, x_list, attn_bias=None, rope_list=None) -> List[Tensor]:
        assert len(x_list) == len(rope_list)  # should be enforced by the Block
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        qkv_flat = self.qkv(x_flat)
        qkv_list = uncat_with_shapes(qkv_flat, shapes, num_tokens)
        att_out = []
        for _, (qkv, _, rope) in enumerate(zip(qkv_list, shapes, rope_list)):
            att_out.append(self.compute_attention(qkv, attn_bias=attn_bias, rope=rope))
        x_flat, shapes, num_tokens = cat_keep_shapes(att_out)
        x_flat = self.proj(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)

    def compute_attention(self, qkv: Tensor, attn_bias=None, rope=None) -> Tensor:
        B, N, _ = qkv.shape
        C = self.qkv.in_features

        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        x = x.transpose(1, 2)
        return x.reshape([B, N, C])


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def init_weights(
        self, init_attn_std: float | None = None, init_proj_std: float | None = None, factor: float = 1.0
    ) -> None:
        init_attn_std = init_attn_std or (self.dim**-0.5)
        init_proj_std = init_proj_std or init_attn_std * factor
        nn.init.normal_(self.qkv.weight, std=init_attn_std)
        nn.init.normal_(self.proj.weight, std=init_proj_std)
        if self.qkv.bias is not None:
            nn.init.zeros_(self.qkv.bias)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, is_causal: bool = True) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        x = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.attn_drop if self.training else 0, is_causal=is_causal
        )
        x = x.transpose(1, 2).contiguous().view(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x

class CrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        q_bias: bool = False,
        kv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        device=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.q = nn.Linear(dim, dim, bias=q_bias, device=device)
        self.kv = nn.Linear(dim, dim * 2, bias=kv_bias, device=device)

        # Kept for style-consistency with SelfAttention (even if not explicitly used with SDPA).
        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def _apply_rope_single(self, t: Tensor, rope: Tuple[Tensor, Tensor]) -> Tensor:
        # t: [B, head, N, D]
        t_dtype = t.dtype
        sin, cos = rope
        rope_dtype = sin.dtype

        t = t.to(dtype=rope_dtype)
        N = t.shape[-2]
        prefix = N - sin.shape[-2]
        assert prefix >= 0

        t_prefix = t[:, :, :prefix, :]
        t_main = rope_apply(t[:, :, prefix:, :], sin, cos)
        t = torch.cat((t_prefix, t_main), dim=-2)

        return t.to(dtype=t_dtype)

    def apply_rope(
        self,
        q: Tensor,
        k: Tensor,
        rope: Tuple[Tensor, Tensor] | Tuple[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor]],
    ) -> Tuple[Tensor, Tensor]:
        # Supports:
        #  - rope = (sin, cos) applied to both q and k
        #  - rope = ((sin_q, cos_q), (sin_k, cos_k)) applied separately
        if rope is None:
            return q, k

        rope_q: Tuple[Tensor, Tensor]
        rope_k: Tuple[Tensor, Tensor]

        if isinstance(rope[0], Tensor):
            rope_q = rope  # type: ignore[assignment]
            rope_k = rope  # type: ignore[assignment]
        else:
            rope_q, rope_k = rope  # type: ignore[misc]

        q = self._apply_rope_single(q, rope_q)
        k = self._apply_rope_single(k, rope_k)
        return q, k

    def forward(self, x: Tensor, context: Tensor, attn_bias=None, rope=None, query_mask=None, key_mask=None) -> Tensor:
        q = self.q(x)               # [B, Nq, C]
        kv = self.kv(context)       # [B, Nk, 2C]
        attn_v = self.compute_attention(q=q, kv=kv, attn_bias=attn_bias, rope=rope, query_mask=query_mask, key_mask=key_mask)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def forward_list(self, x_list, context_list, attn_bias=None, rope_list=None, query_mask_list=None, key_mask_list=None) -> List[Tensor]:
        assert len(x_list) == len(context_list)
        if rope_list is not None:
            assert len(x_list) == len(rope_list)

        x_flat, x_shapes, x_num_tokens = cat_keep_shapes(x_list)
        ctx_flat, ctx_shapes, ctx_num_tokens = cat_keep_shapes(context_list)
        assert len(x_shapes) == len(ctx_shapes)

        q_flat = self.q(x_flat)
        kv_flat = self.kv(ctx_flat)

        q_list = uncat_with_shapes(q_flat, x_shapes, x_num_tokens)
        kv_list = uncat_with_shapes(kv_flat, ctx_shapes, ctx_num_tokens)

        att_out = []
        if rope_list is None:
            rope_list = [None] * len(q_list)

        for q, kv, rope, query_mask, key_mask in zip(q_list, kv_list, rope_list, query_mask_list, key_mask_list):
            att_out.append(self.compute_attention(q=q, kv=kv, attn_bias=attn_bias, rope=rope, query_mask=query_mask, key_mask=key_mask))

        out_flat, _, _ = cat_keep_shapes(att_out)
        out_flat = self.proj(out_flat)
        return uncat_with_shapes(out_flat, x_shapes, x_num_tokens)

    def compute_attention(self, q: Tensor, kv: Tensor, attn_bias=None, rope=None, query_mask=None, key_mask=None) -> Tensor:
        assert attn_bias is None
        B, Nq, C = q.shape
        _, Nk, _ = kv.shape

        q = q.reshape(B, Nq, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, h, Nq, d]
        kv = kv.reshape(B, Nk, 2, self.num_heads, C // self.num_heads)
        k, v = torch.unbind(kv, 2)
        k = k.transpose(1, 2)  # [B, h, Nk, d]
        v = v.transpose(1, 2)  # [B, h, Nk, d]

        if rope is not None:
            q, k = self.apply_rope(q, k, rope)

        # query_mask : (BN, Nq)

        if query_mask is None and key_mask is not None:
            # All queries attend freely, but key masking must still be applied.
            query_mask = torch.ones(B, Nq, device=q.device, dtype=key_mask.dtype)

        if query_mask is not None: # query_mask = (B * Num_views * Num_rel_pairs, num_patches)
            if query_mask.dtype == torch.bool:
                # --- Hard bool mask path (binary -inf gating) ---
                q_keep = query_mask
                if key_mask is None:
                    k_keep = torch.ones((B, Nk), device=q.device, dtype=torch.bool)
                else:
                    k_keep = key_mask if key_mask.dtype == torch.bool else (key_mask > 0)

                attn_mask = q_keep[:, None, :, None] & k_keep[:, None, None, :]  # (B,1,Nq,Nk)

                # prevent NaN (?)
                no_key = ~k_keep.any(dim=-1)
                if no_key.any():
                    k_keep = k_keep.clone()
                    k_keep[no_key, 0] = True
                    attn_mask = (q_keep[:, None, :, None] & k_keep[:, None, None, :])

                q_off = ~q_keep
                if q_off.any():
                    attn_mask = attn_mask.clone()
                    attn_mask[:, :, :, 0] |= q_off[:, None, :]
            else:
                # --- Soft float bias path: mask ∈ [0,1] → log-space additive bias ∈ (-∞, 0] ---
                eps = 1e-6
                bias_q = torch.log(query_mask.float().clamp(min=eps))  # (B, Nq)
                if key_mask is not None:
                    bias_k = torch.log(key_mask.float().clamp(min=eps))  # (B, Nk)
                else:
                    bias_k = torch.zeros(B, Nk, device=q.device, dtype=torch.float32)
                attn_mask = (bias_q[:, None, :, None] + bias_k[:, None, None, :])  # (B,1,Nq,Nk)
                attn_mask = attn_mask.to(q.dtype)
        else:
            attn_mask = None

        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x.transpose(1, 2)  # [B, Nq, h, d]
        return x.reshape(B, Nq, C)
