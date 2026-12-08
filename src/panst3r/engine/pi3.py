import torch
from contextlib import nullcontext
from panst3r.utils import batched_map
from must3r.engine.inference import encoder_multi_ar

def inference_encoder(encoder, imgs, true_shape, max_bs=None, requires_grad=False, verbose=False):
    context = nullcontext if requires_grad else torch.no_grad

    with context():
        if isinstance(imgs, list):  # multiple image size
            tokens, dino_feats, pos = encoder_multi_ar(encoder, imgs, true_shape, verbose=verbose, max_bs=max_bs,
                                      device=true_shape.device, preserve_gpu_mem=True)
        else:
            tokens, dino_feats, pos = batched_map(
                encoder,
                (imgs, true_shape),
                batch_size=max_bs,
                flatten_dims=(0, 1),
                verbose=verbose,
                desc="Pi3X Encoder"
            )

    return tokens, dino_feats, pos