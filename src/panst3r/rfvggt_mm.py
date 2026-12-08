# Copyright (C) 2025-present Naver Corporation. All rights reserved.

import torch
import torch.nn.functional as F
from torch import nn
from contextlib import nullcontext
import numpy as np
from tqdm import tqdm

from must3r.model import *
from must3r.demo.inference import farthest_point_sampling
from must3r.engine.inference import inference_multi_ar, stack_views

from panst3r.model import *
from panst3r.model.relation_mm_decoder import RelationMMDecoder
from panst3r.engine.pi3 import inference_encoder
from panst3r.engine.dino import inference_dino
from panst3r.utils import batched_map, unstack_tensors, get_dtype

def get_dino_encoder(size='large'):
    if size == 'large': 
        from panst3r.model.pi3.models.dinov2.hub.backbones import dinov2_vitl14_reg
        print("Loading DINOv2 large encoder ; pretrained = True ; from Hugging Face")
        return dinov2_vitl14_reg(pretrained=True)
    

class RelationFieldMMVGGT(nn.Module):
    def __init__(self, vggt_encoder: nn.Module, dino_encoder: nn.Module,
                 panoptic_decoder: CLIPSpaceDecoder,
                 relation_decoder: RelationMMDecoder,
                 retrieval=None, preserve_gpu_mem: bool = False,
                 postprocess_default: str = 'standard', qubo_enabled: bool = False,
                 input_feat_priors: list = ['2d', '3d'],
                 verbose: bool = False,
                 use_vggt_injection: bool = False):
        super().__init__()

        # No use anymore
        # self.must3r_encoder = must3r_encoder
        # self.must3r_decoder = must3r_decoder
        self.vggt_encoder = vggt_encoder # Instead, use Pi3X encoder (Pi3XEncoder)
        # self.dino_encoder = dino_encoder # DINOv3 (optional separate encoder)
        # Use DINOv2 from vggt_encoder's encoder, or use provided dino_encoder
        
        # self.dino_encoder = self.vggt_encoder.model.encoder # dinov2_vitl14_reg from Pi3X
        self.dino_encoder = get_dino_encoder(size='large')
        # del self.dino_encoder.mask_token
        self.panoptic_decoder = panoptic_decoder
        self.relation_decoder = relation_decoder

        self.retrieval = retrieval
        self.preserve_gpu_mem = preserve_gpu_mem
        self.verbose = verbose

        # self.must3r_params = dict(
        #     init_num_views=2,
        #     batch_num_views=1,
        #     render_iterations=1,
        # ) # NO use anymore

        # Disable
        # self.must3r_encoder_requires_grad = must3r_encoder_requires_grad
        # self.must3r_decoder_requires_grad = must3r_decoder_requires_grad

        self.postprocess_default = postprocess_default
        self.qubo_enabled = qubo_enabled
        self.predicate_embeds = None
        self.use_vggt_injection = self.relation_decoder.use_vggt_injection
        for p in input_feat_priors:
            assert p in ('2d', '3d'), (
                f"RelationFieldMMVGGT only supports '2d' and '3d' priors; got {p!r}"
            )
        self.input_feat_priors = input_feat_priors

    def forward_dino(self, imgs, true_shape, max_bs=None, verbose=None):
        """DINOv2 forward pass"""

        if verbose is None:
            verbose = self.verbose

        x_dino = inference_dino(self.dino_encoder, imgs, true_shape, max_bs, requires_grad=False, verbose=verbose)
        return x_dino

    def forward_vggt_encoder(self, imgs, true_shape, max_bs=None):
        """Forward pass through the VGGT encoder (Pi3XEncoder)"""
        # Pi3XEncoder expects imgs in shape (B, N, 3, H, W)
        tokens, dino_feats, pos = inference_encoder(self.vggt_encoder, imgs, true_shape, max_bs,
                                                    requires_grad=False, verbose=self.verbose)
        return tokens, dino_feats, pos

    def forward(self, imgs, true_shape, classes, max_bs=None, outdevice=None,
                conditions:dict={}):
        """Forward pass using VGGT encoder (Pi3XEncoder) instead of must3r encoder/decoder."""
        
        # uncomment for debugging inputs
        # import pdb; pdb.set_trace()
        # return None, None
    
        # Forward through VGGT encoder: returns (tokens, dino_feats, pos)
        # tokens: decoder output tokens (B, N, num_patches, dim)
        # dino_feats: encoder output features before decoder (B*N, num_patches, dim) - needs reshape
        # pos: positional encodings (B*N, num_patches, dim) - needs reshape
        vggt_tokens_w_registers, _, pos_vggt_w_registers = self.vggt_encoder(imgs)
        batch, n, c, h, w = imgs.shape
        vggt_dino_feats = self.dino_encoder(imgs.reshape(batch*n, c, h, w), is_training=True)["x_norm_patchtokens"]
        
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
        
        # FIXME: reshape here ?!
        vggt_dino_feats = vggt_dino_feats.reshape(B, N, num_patches, dim)
        vggt_tokens = vggt_tokens.reshape(B, N, num_patches, -1)
        pos_vggt = pos_vggt.reshape(B, N, num_patches, -1)
        
        # Use vggt_dino_feats from vggt_encoder instead of calling forward_dino() again
        # vggt_dino_feats is already the output from self.vggt_encoder.model.encoder (Pi3's image encoder)
        
        # Prepare features for panoptic decoder
        # panoptic_decoder expects pan_feats = (x_encoder, y_decoder, x_dino)
        # For VGGT:
        # - x_encoder: vggt_dino_feats (encoder output before decoder)
        # - y_decoder: vggt_tokens (decoder output tokens)
        multiview_feats = []
        if '2d' in self.input_feat_priors:
            multiview_feats.append(vggt_dino_feats)
        if '3d' in self.input_feat_priors:
            multiview_feats.append(vggt_tokens)
        multiview_feats = tuple(multiview_feats)

        # Panoptic decoder expects pos in format compatible with features
        # pos_vggt is from VGGT encoder and should match the feature dimensions
        ### Be replaced by SAM
        # panout_s_noun = self.panoptic_decoder(multiview_feats, imgs, pos_vggt, true_shape, 
        #                                s_noun_embeddings, outdevice=outdevice)
        # panout_o_noun = self.panoptic_decoder(multiview_feats, imgs, pos_vggt, true_shape,
        #                                o_noun_embeddings, outdevice=outdevice)
        # TODO: Insert SAM here ; for inference
        
        # TODO: How to get intermediate layers results? they are necessary to implement MVGGT style branch
        # now, i think it only returns last 2 layer tokens , so 2048 dim
        # Relation decoder with text conditioning (predicate_embeds) and optional vggt injection
        vggt_features = None
        if self.use_vggt_injection:
            vggt_features = {
                'vggt_tokens': vggt_tokens,
                'vggt_dino_feats': vggt_dino_feats,
            }
        relout_result = self.relation_decoder(
            multiview_feats, imgs, pos_vggt, true_shape, classes,
            outdevice=outdevice, conditions=conditions,
            vggt_features=vggt_features,
        )  # (B, 1, H, W) or dict with relout + aux_outputs
        # Handle dict return (deep_supervision) or tensor
        if isinstance(relout_result, dict):
            relout = relout_result["relout"]
            aux_outputs = relout_result.get("aux_outputs", [])
        else:
            relout = relout_result
            aux_outputs = []
        # VGGT doesn't produce pointmaps like must3r decoder
        pointmaps = None  # TODO: extract pointmaps from vggt if needed ; only for inference & visualization
        outputs = {
            "relout": relout,
            "pointmaps": pointmaps,
        }
        if aux_outputs:
            outputs["aux_outputs"] = aux_outputs
        return outputs

    def set_vocab(self, class_names, device=None):
        self.panoptic_decoder.text_encoder.set_vocab(class_names, device=device)
        
    @classmethod
    def from_checkpoint(cls, checkpoint_path, retrieval_path=None):
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        assert 'args' in ckpt, "Checkpoint must contain 'args' with model parameters."

        vggt_encoder = eval(ckpt['args'].vggt_encoder)
        dino_encoder = eval(ckpt['args'].dino_encoder)
        panoptic_decoder = eval(ckpt['args'].panoptic_decoder)
        relation_decoder = eval(ckpt['args'].relation_decoder)
        retrieval = ckpt['retrieval'] if 'retrieval' in ckpt else None
        use_vggt_injection = getattr(ckpt['args'], 'use_vggt_injection', False)

        kwargs = {}
        if hasattr(ckpt['args'], 'input_feat_priors') and ckpt['args'].input_feat_priors is not None:
            kwargs['input_feat_priors'] = ckpt['args'].input_feat_priors

        model = RelationFieldMMVGGT(
            vggt_encoder=vggt_encoder,
            dino_encoder=dino_encoder,
            panoptic_decoder=panoptic_decoder,
            relation_decoder=relation_decoder,
            use_vggt_injection=use_vggt_injection,
            **kwargs,
        )

        model.load_state_dict(ckpt['weights'], strict=False)

        return model
