# Copyright (C) 2025-present Naver Corporation. All rights reserved.

import torch
import torch.nn.functional as F
from torch import nn
from contextlib import nullcontext
import numpy as np
import os
from tqdm import tqdm
import torchvision.transforms as T

from must3r.model import *
from must3r.demo.inference import farthest_point_sampling
from must3r.engine.inference import inference_multi_ar, stack_views

from panst3r.model import *
from panst3r.engine.pi3 import inference_encoder
from panst3r.engine.dino import inference_dino
from panst3r.utils import batched_map, unstack_tensors, get_dtype

# From pi3 - for debugging
def depth_edge(depth: torch.Tensor, atol: float = None, rtol: float = None, kernel_size: int = 3, mask: torch.Tensor = None) -> torch.BoolTensor:
    """
    Compute the edge mask of a depth map. The edge is defined as the pixels whose neighbors have a large difference in depth.
    
    Args:
        depth (torch.Tensor): shape (..., height, width), linear depth map
        atol (float): absolute tolerance
        rtol (float): relative tolerance

    Returns:
        edge (torch.Tensor): shape (..., height, width) of dtype torch.bool
    """
    shape = depth.shape
    depth = depth.reshape(-1, 1, *shape[-2:])
    if mask is not None:
        mask = mask.reshape(-1, 1, *shape[-2:])

    if mask is None:
        diff = (F.max_pool2d(depth, kernel_size, stride=1, padding=kernel_size // 2) + F.max_pool2d(-depth, kernel_size, stride=1, padding=kernel_size // 2))
    else:
        diff = (F.max_pool2d(torch.where(mask, depth, -torch.inf), kernel_size, stride=1, padding=kernel_size // 2) + F.max_pool2d(torch.where(mask, -depth, -torch.inf), kernel_size, stride=1, padding=kernel_size // 2))

    edge = torch.zeros_like(depth, dtype=torch.bool)
    if atol is not None:
        edge |= diff > atol
    if rtol is not None:
        edge |= (diff / depth).nan_to_num_() > rtol
    edge = edge.reshape(*shape)
    return edge

def _shape_debug_enabled() -> bool:
    v = os.environ.get("PANST3R_SHAPE_DEBUG", "0").strip().lower()
    return v not in {"0", "false", "off", "no"}


def _shape_debug_max() -> int:
    raw = os.environ.get("PANST3R_SHAPE_DEBUG_MAX", "5").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 5

def get_dino_encoder(size='large'):
    if size == 'large': 
        from panst3r.model.pi3.models.dinov2.hub.backbones import dinov2_vitl14_reg
        print("Loading DINOv2 large encoder ; pretrained = True ; from Hugging Face")
        return dinov2_vitl14_reg(pretrained=True)
    

class RelationFieldVGGT(nn.Module):
    def __init__(self,
                 vggt_encoder: nn.Module, 
                 dino_encoder: nn.Module,
                 da3_encoder: nn.Module = None,
                #  panoptic_decoder: CLIPSpaceDecoder,
                 relation_decoder: RelationDecoder = None, # TODO: Implement
                 predicate_projector: nn.Module = None,
                 retrieval = None, preserve_gpu_mem: bool = False,
                 postprocess_default: str = 'standard', qubo_enabled: bool = False,
                 input_feat_priors: list = ['2d', '3d'], # ['2d', '3d', 'pointmap']
                 pointmap_encoder: nn.Module = None,
                 crop_pointmap: bool = False,
                 verbose: bool = False):
        super().__init__()

        self.vggt_encoder = vggt_encoder # Instead, use Pi3X encoder (Pi3XEncoder)
        self.dino_encoder = get_dino_encoder(size='large')
        self.da3_encoder = da3_encoder  # optional; None disables DA3 features
        if 'pointmap' in input_feat_priors:
            assert pointmap_encoder is not None, (
                "pointmap_encoder must be provided when 'pointmap' is in input_feat_priors"
            )
        self.pointmap_encoder = pointmap_encoder
        # When crop_pointmap is on, the pointmap encoder receives crops sampled
        # from a single orig-image pointmap and is z-normalized externally with
        # orig-image stats. Disable the embedder's internal z-norm if it has a
        # flag; for encoders without one, the external normalization makes the
        # internal z-norm approximately identity.
        if crop_pointmap and pointmap_encoder is not None and hasattr(pointmap_encoder, "normalize"):
            pointmap_encoder.normalize = False
        # Raw DINOv2 backbone has no internal normalization; match DinoV2Encoder convention.
        # Input imgs are [0, 1] (T.ToTensor); apply ImageNet stats before the backbone.
        self.dino_norm = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

        self.relation_decoder = relation_decoder
        self.predicate_projector = predicate_projector

        self.deep_supervision = self.relation_decoder.deep_supervision
        self.retrieval = retrieval
        self.preserve_gpu_mem = preserve_gpu_mem
        self.verbose = verbose

        self.postprocess_default = postprocess_default
        self.qubo_enabled = qubo_enabled
        self.predicate_embeds = None
        self.input_feat_priors = input_feat_priors
        self.crop_pointmap = crop_pointmap
        self._shape_debug_count = 0

    def _shape_debug_print(self, stage: str, **shapes) -> None:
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
        print(f"[shape-debug][rfvggt][rank={rank}] {stage}: " + ", ".join(parts))
        self._shape_debug_count += 1

    def forward(self, imgs, true_shape, classes, max_bs=None, outdevice=None,
                conditions:dict={}):
        """Forward pass using VGGT encoder (Pi3XEncoder) instead of must3r encoder/decoder."""
        # Forward through VGGT encoder: returns (tokens, dino_feats, pos)
        # tokens: decoder output tokens (B, N, num_patches, dim)
        # dino_feats: encoder output features before decoder (B*N, num_patches, dim) - needs reshape
        # pos: positional encodings (B*N, num_patches, dim) - needs reshape
        # vggt_tokens_w_registers, vggt_dino_feats, pos_vggt_w_registers = self.vggt_encoder(imgs)
        # vggt_dino_feats_ = self.forward_dino(imgs, true_shape, max_bs, verbose=self.verbose)
        # import pdb; pdb.set_trace()
        # batch, n, c, h, w = imgs.shape
        self._shape_debug_print(
            "input",
            imgs=imgs,
            true_shape=true_shape,
            predicate_embeds=conditions.get("predicate_embeds"),
            s_masks=conditions.get("s_masks"),
            o_masks=conditions.get("o_masks"),
            not_none=conditions.get("not_none"),
        )

        vggt_tokens_w_registers, _, pos_vggt_w_registers = self.vggt_encoder(imgs)



        batch, n, c, h, w = imgs.shape
        imgs_flat = imgs.reshape(batch * n, c, h, w)
        vggt_dino_feats = self.dino_encoder(self.dino_norm(imgs_flat), is_training=True)["x_norm_patchtokens"]
        
        vggt_tokens = vggt_tokens_w_registers[:, 5:, :] # remove the last 5 registers
        pos_vggt = pos_vggt_w_registers[:, 5:, :] # remove the last 5 registers
        
        # vggt_tokens = (16, 893, 2048) = (B * N , num_patches, dim) # num_patches = (518 // 14) * (336 // 14) + 5 (registers) # dim = concat[1024, 1024]
        # vggt_dino_feats = (16, 888, 1024)
        # pos_vggt = (16, 893, 2)
        
        # Reshape vggt_dino_feats and pos_vggt to match vggt_tokens shape
        # vggt_dino_feats: (B*N, num_patches, dim) -> (B, N, num_patches, dim)
        # pos_vggt: (B*N, num_patches, dim) -> (B, N, num_patches, dim)
        B, N = true_shape.shape[:2] # (B, N, 2)
        num_patches, dim = vggt_dino_feats.shape[-2:]
        
        vggt_dino_feats = vggt_dino_feats.reshape(B, N, num_patches, dim)
        vggt_tokens = vggt_tokens.reshape(B, N, num_patches, -1)
        pos_vggt = pos_vggt.reshape(B, N, num_patches, -1)
        
        # ----------------------------------------------------------------- #
        multiview_feats = []
        pointmap_feats = None

        if '2d' in self.input_feat_priors:
            multiview_feats.append(vggt_dino_feats)
        if '3d' in self.input_feat_priors:
            multiview_feats.append(vggt_tokens)
        if 'pointmap' in self.input_feat_priors:
            # Per-sample dispatch between two pointmap sources:
            #   * crop-from-orig: ADE20K with crop_aug=True — N crops sampled
            #       from a single orig-image pointmap (shared scene frame).
            #   * per-view forward_head: every other sample (ScanNet++ MV,
            #       ADE20K crop_aug=False) — each view gets its own pointmap.
            # Batches are mixed (both datasets in one batch) under the loader's
            # WeightedRandomSampler path. Each branch operates ONLY on its own
            # sample subset — no wasted forward_head/encoder passes on rows
            # whose pointmaps would be discarded.
            is_crop_aug = conditions.get('is_crop_aug')
            has_orig = (
                self.crop_pointmap
                and 'orig_image' in conditions
                and 'crop_boxes_norm' in conditions
                and is_crop_aug is not None
            )
            if has_orig:
                crop_mask = is_crop_aug.bool().to(imgs.device)  # (B,)
                ade_idx = torch.where(crop_mask)[0]
                sn_idx = torch.where(~crop_mask)[0]
            else:
                # No flag (eval/legacy): treat the whole batch as per-view.
                ade_idx = torch.empty(0, dtype=torch.long, device=imgs.device)
                sn_idx = torch.arange(batch, device=imgs.device)

            points = None  # lazily allocated once we know output dtype/device

            # --- Per-view forward_head: only the sn_idx subset ---
            if sn_idx.numel() > 0:
                patch_h, patch_w = h // 14, w // 14
                # vggt_*_w_registers is (B*N, P, D); pick the (sn_idx, :) rows.
                flat_idx = (
                    sn_idx.view(-1, 1) * n
                    + torch.arange(n, device=sn_idx.device).view(1, -1)
                ).reshape(-1)  # (B_s*N,)
                sub_tokens = vggt_tokens_w_registers.index_select(0, flat_idx)
                sub_pos = pos_vggt_w_registers.index_select(0, flat_idx)
                with torch.no_grad():
                    head_out = self.vggt_encoder.model.forward_head(
                        sub_tokens, sub_pos,
                        int(sn_idx.numel()), n, h, w, patch_h, patch_w,
                    )
                points_per_view = head_out['points']  # (B_s, N, h, w, 3)
                points = torch.empty(
                    batch, n, h, w, 3,
                    device=points_per_view.device, dtype=points_per_view.dtype,
                )
                points[sn_idx] = points_per_view
                # print("[DEBUG] : ScanNet++ samples - ", points_per_view.shape)
                
            # --- Crop-from-orig: only the ade_idx subset ---
            if ade_idx.numel() > 0:
                orig_image_sel = conditions['orig_image'].index_select(0, ade_idx)  # (B_a, 3, H_o, W_o)
                boxes_sel = conditions['crop_boxes_norm'].index_select(0, ade_idx)  # (B_a, N, 4)
                B_a, _, H_o, W_o = orig_image_sel.shape
                patch_h_o, patch_w_o = H_o // 14, W_o // 14
                orig_input = orig_image_sel.unsqueeze(1)  # (B_a, 1, 3, H_o, W_o)
                with torch.no_grad():
                    orig_tokens_w_reg, _, orig_pos_w_reg = self.vggt_encoder(orig_input)
                    orig_head_out = self.vggt_encoder.model.forward_head(
                        orig_tokens_w_reg, orig_pos_w_reg,
                        B_a, 1, H_o, W_o, patch_h_o, patch_w_o,
                    )
                orig_points = orig_head_out['points']  # (B_a, 1, H_o, W_o, 3)

                B_b, N_b = boxes_sel.shape[:2]
                ys = torch.linspace(0.0, 1.0, h, device=boxes_sel.device, dtype=boxes_sel.dtype)
                xs = torch.linspace(0.0, 1.0, w, device=boxes_sel.device, dtype=boxes_sel.dtype)
                gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                gy = gy.view(1, 1, h, w)
                gx = gx.view(1, 1, h, w)
                x0 = boxes_sel[..., 0:1].unsqueeze(-1)
                y0 = boxes_sel[..., 1:2].unsqueeze(-1)
                x1 = boxes_sel[..., 2:3].unsqueeze(-1)
                y1 = boxes_sel[..., 3:4].unsqueeze(-1)
                sample_x = x0 + (x1 - x0) * gx
                sample_y = y0 + (y1 - y0) * gy
                grid = torch.stack([sample_x * 2 - 1, sample_y * 2 - 1], dim=-1)
                grid_flat = grid.reshape(B_b * N_b, h, w, 2)

                pts_BCHW = orig_points[:, 0].permute(0, 3, 1, 2).contiguous()
                pts_repeated = pts_BCHW.unsqueeze(1).expand(-1, N_b, -1, -1, -1).contiguous()
                pts_repeated = pts_repeated.reshape(B_b * N_b, 3, H_o, W_o)
                cropped = F.grid_sample(
                    pts_repeated.to(grid_flat.dtype), grid_flat,
                    mode='bilinear', align_corners=False,
                )
                points_crop = cropped.view(B_b, N_b, 3, h, w).permute(0, 1, 3, 4, 2).contiguous()

                if points is None:
                    points = torch.empty(
                        batch, n, h, w, 3,
                        device=points_crop.device, dtype=points_crop.dtype,
                    )
                points[ade_idx] = points_crop.to(dtype=points.dtype)
                # print("[DEBUG] : ADE samples - ", points_crop.shape)

            pointmap_feats = self.pointmap_encoder(points)
            multiview_feats.append(pointmap_feats)

        # --- DA3 features (frozen, no grad) ---
        if self.da3_encoder is not None:
            da3_feats = self.da3_encoder(imgs)  # (B, N, num_patches, 1024)
            assert da3_feats.shape[2] == vggt_dino_feats.shape[2], (
                f"DA3 patch count {da3_feats.shape[2]} != DINOv2 patch count {vggt_dino_feats.shape[2]}"
            )
            multiview_feats.append(da3_feats)
        else:
            da3_feats = None

        multiview_feats = tuple(multiview_feats)
        # ----------------------------------------------------------------- #

        self._shape_debug_print(
            "encoder_out",
            vggt_tokens_w_registers=vggt_tokens_w_registers,
            pos_vggt_w_registers=pos_vggt_w_registers,
            vggt_dino_feats_raw=vggt_dino_feats,
            vggt_tokens=vggt_tokens,
            pos_vggt=pos_vggt,
            da3_feats=da3_feats,
            pointmap_feats=pointmap_feats,
        )

        ### Be replaced by SAM 
        # panout_s_noun = self.panoptic_decoder(multiview_feats, imgs, pos_vggt, true_shape, 
        #                                s_noun_embeddings, outdevice=outdevice)
        # panout_o_noun = self.panoptic_decoder(multiview_feats, imgs, pos_vggt, true_shape,
        #                                o_noun_embeddings, outdevice=outdevice)
        # upsampled_list : per-layer feature maps — aux layers (B,D,hf,wf), final layer (B,D,H,W)
        # hidden_list    : per-layer raw decoder tokens (B,N*P,D) or (B*N,P,D)
        upsampled_list, hidden_list = self.relation_decoder(
            multiview_feats, imgs, pos_vggt, true_shape, classes,
            outdevice=outdevice, conditions=conditions,
        )

        # --- Predicate projection: (K, D_in) -> (K, D) ---
        if self.predicate_projector is not None:
            predicate_embeds = self.predicate_projector(self.predicate_embeds)
        else:
            predicate_embeds = self.predicate_embeds  # (K, D) or None

        self._shape_debug_print(
            "decoder_out",
            n_layers=len(upsampled_list),
            relout_final=upsampled_list[-1],
            predicate_embeds=predicate_embeds,
        )

        # --- Cosine similarity: (B,D,H,W) x (K,D) -> (B,K,H,W) ---
        if predicate_embeds is not None:
            layers_for_cosine = upsampled_list if self.deep_supervision else [upsampled_list[-1]]
            relout_cosine_list = [
                torch.einsum('bdhw,kd->bkhw', r, predicate_embeds)
                for r in layers_for_cosine
            ]
        else:
            relout_cosine_list = []

        # VGGT doesn't produce pointmaps; kept as None for downstream compatibility
        outputs = {
            "relout": upsampled_list[-1],
            "relout_list": upsampled_list,
            "hidden_list": hidden_list,
            "relout_cosine_similarity": relout_cosine_list[-1] if relout_cosine_list else None,
            "relout_cosine_list": relout_cosine_list,
            "pointmaps": None,
        }
        return outputs

    # def set_vocab(self, class_names, device=None):
    #     self.panoptic_decoder.text_encoder.set_vocab(class_names, device=device)
        
    @classmethod
    def from_checkpoint(cls, checkpoint_path, retrieval_path=None):
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        assert 'args' in ckpt, "Checkpoint must contain 'args' with model parameters."

        vggt_encoder = eval(ckpt['args'].vggt_encoder)
        dino_encoder = eval(ckpt['args'].dino_encoder)
        da3_encoder = eval(ckpt['args'].da3_encoder) if hasattr(ckpt['args'], 'da3_encoder') and ckpt['args'].da3_encoder else None
        pointmap_encoder = eval(ckpt['args'].pointmap_encoder) if hasattr(ckpt['args'], 'pointmap_encoder') and ckpt['args'].pointmap_encoder else None
        # panoptic_decoder = eval(ckpt['args'].panoptic_decoder)
        relation_decoder = eval(ckpt['args'].relation_decoder)
        retrieval = ckpt['retrieval'] if 'retrieval' in ckpt else None

        kwargs = {}
        if hasattr(ckpt['args'], 'input_feat_priors') and ckpt['args'].input_feat_priors is not None:
            kwargs['input_feat_priors'] = ckpt['args'].input_feat_priors
        if hasattr(ckpt['args'], 'crop_pointmap') and ckpt['args'].crop_pointmap is not None:
            kwargs['crop_pointmap'] = ckpt['args'].crop_pointmap

        model = RelationFieldVGGT(
            vggt_encoder=vggt_encoder,
            dino_encoder=dino_encoder,
            da3_encoder=da3_encoder,
            # panoptic_decoder=panoptic_decoder,
            relation_decoder=relation_decoder,
            pointmap_encoder=pointmap_encoder,
            **kwargs,
        )

        model.load_state_dict(ckpt['weights'], strict=False)

        return model
