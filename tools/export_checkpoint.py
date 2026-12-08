"""Export a release checkpoint from a training checkpoint.

A training checkpoint also stores the frozen Pi3X and DINOv2 encoders and the optimizer state (~5.8 GB).
The release checkpoint keeps only the trained weights (the relation decoder, ~200 MB); the frozen encoders
are loaded from their original pretrained weights at run time.

Usage: python tools/export_checkpoint.py <checkpoint-N.pth> <out.pth> [--verify --config configs/relationvggt.yaml]
"""
import argparse
import sys
from pathlib import Path

import torch

FROZEN_PREFIXES = ("vggt_encoder.", "dino_encoder.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--verify", action="store_true",
                   help="check that the frozen encoder weights in the checkpoint equal the pretrained ones")
    p.add_argument("--config", default="configs/relationvggt.yaml")
    args = p.parse_args()

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    weights = ckpt["weights"]
    trained = {k: v for k, v in weights.items() if not k.startswith(FROZEN_PREFIXES)}
    frozen = {k: v for k, v in weights.items() if k.startswith(FROZEN_PREFIXES)}
    print(f"{len(trained)} trained tensors kept, {len(frozen)} frozen-encoder tensors dropped")

    if args.verify:
        root = Path(__file__).resolve().parent.parent
        sys.path[:0] = [str(root), str(root / "src")]
        from omegaconf import OmegaConf
        import eval_benchmark as eb
        model = eb.build_model(OmegaConf.load(args.config), torch.device("cpu"))
        ref = model.state_dict()
        bad = [k for k, v in frozen.items() if k not in ref or not torch.equal(v, ref[k].to(v.dtype))]
        assert not bad, f"{len(bad)} frozen tensors differ from the pretrained weights, e.g. {bad[:3]}"
        missing = [k for k in ref if k not in weights]
        assert not missing, f"model has tensors absent from the checkpoint: {missing[:3]}"
        print(f"verified: all {len(frozen)} frozen-encoder tensors equal the pretrained weights")

    torch.save({"weights": trained, "epoch": ckpt.get("epoch")}, args.dst)
    print(f"wrote {args.dst} ({Path(args.dst).stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
