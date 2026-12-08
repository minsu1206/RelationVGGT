<div align="center">

# RelationVGGT: Visual Geometry Transformers for 3D Spatial Relation Segmentation

**NeurIPS 2026**

[Minsu Kim](https://minsu1206.github.io/)<sup>1</sup> · Jaesung Choe<sup>2</sup> · Jiwoo Lee<sup>1</sup> · Yu-Chiang Frank Wang<sup>2</sup> · Seon Joo Kim<sup>1</sup>

<sup>1</sup>Yonsei University &nbsp;&nbsp; <sup>2</sup>NVIDIA

[![Project Page](https://img.shields.io/badge/Project-Page-16A34A)](https://relationvggt.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2610.00970-b31b1b)](https://arxiv.org/abs/2610.00970)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-6B46C1)](https://neurips.cc/virtual/2026/poster/149148)
[![Hugging Face Paper](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-FFD21E)](https://huggingface.co/papers/2610.00970)
[![X](https://img.shields.io/badge/X-Post-000000?logo=x&logoColor=white)](https://x.com/minsu_1206_/status/2113149158865641650)

</div>

<p align="center">
  <img src="assets/teaser.webp" width="100%" alt="RelationVGGT teaser">
</p>

**TL;DR** Find *what an object is related to* in 3D, from images alone, in a single forward pass. Given a subject mask on one view and a relation (e.g., *"What is ■ lying on?"*), RelationVGGT segments the target across unposed multi-view images, without the target's name, camera poses, or per-scene optimization.

## 📢 News

- **2026.12** Training and evaluation code, checkpoints and the benchmark annotations are released.
- **2026.9** RelationVGGT is accepted to **NeurIPS 2026**! See you in Sydney.

## 🗂️ Release Plan

- [x] Inference code
- [x] Pretrained checkpoints
- [x] Training code
- [ ] Automated relation annotation pipeline & data

## Overview

A frozen [Pi3X](https://github.com/yyfz/Pi3) geometry backbone and a frozen
[DINOv2](https://github.com/facebookresearch/dinov2) encoder provide multi-view features, and a trainable
relation decoder (52M parameters) predicts the mask of the related object in every view.
This code is built on top of [PanSt3R](https://github.com/naver/panst3r) (NAVER LABS Europe) and is
released under the same non-commercial license, see [License](#license).

## Installation

```bash
git clone https://github.com/minsu1206/RelationVGGT.git && cd RelationVGGT
conda create -n relationvggt python=3.11 -y && conda activate relationvggt

# PyTorch (the released numbers were produced with torch 2.10.0 / CUDA 12.x)
pip install torch==2.10.0 torchvision==0.25.0 xformers==0.0.35
pip install -r requirements.txt
pip install --no-deps -e .
```

The pretrained backbones are downloaded from the Hugging Face Hub on first use:
`yyfz233/Pi3X`, `facebook/dinov2-large`, `google/siglip-base-patch16-224`, `jinaai/jina-embeddings-v3`.

## Checkpoints

The checkpoints hold only the trained relation decoder (208 MB each); the frozen backbones are loaded
from their original sources.

| Checkpoint | Description | mIoU | mAcc@0.25 | mAcc@0.5 |
|---|---|---|---|---|
| `relationvggt_best.pth` | epoch 120, best on the benchmark | 40.5 | 60.2 | 43.0 |
| `relationvggt_reproduce.pth` | epoch 195, same schedule as the paper | 39.1 | 57.3 | 41.4 |
| *paper* | numbers reported in the paper | 38.2 | 54.9 | 37.9 |

Per-dataset results (mIoU / mAcc@0.25 / mAcc@0.5):

| Checkpoint | LERF | Replica | ScanNet++ |
|---|---|---|---|
| `relationvggt_best.pth` | 29.8 / 45.2 / 31.3 | 45.0 / 64.0 / 48.5 | 46.6 / 71.4 / 49.3 |
| `relationvggt_reproduce.pth` | 28.2 / 42.4 / 30.9 | 42.8 / 59.8 / 44.6 | 46.2 / 69.6 / 48.6 |

Both checkpoints come from one training run of `configs/relationvggt.yaml` (seed 777). Compared with
the model in the paper, the released code makes one change to the self-attention key mask
(`sa_kv_mode: open`): the subject mask restricts the keys of the reference view only, and the other
views are left unmasked. Set `sa_kv_mode: current` to get the behaviour used for the paper. A second
seed (1234) gives 38.6 mIoU at epoch 195 and 40.4 at epoch 120.

Download them from the [Hugging Face Hub](https://huggingface.co/minsu1206/RelationVGGT) into `checkpoints/`:

```bash
huggingface-cli download minsu1206/RelationVGGT --local-dir checkpoints
```

## Evaluation

Prepare the benchmark as described in [docs/DATA.md](docs/DATA.md), then:

```bash
python eval_benchmark.py --checkpoint checkpoints/relationvggt_best.pth --data_root ./data/benchmark
```

This writes `eval_custom_benchmark2_<epoch>_prob.{csv,json}` next to the checkpoint (or to `--out_dir`)
and prints mIoU, mAcc@IoU>0.25 and mAcc@IoU>0.5 per dataset and overall. To evaluate a training run of
your own, use `--model_dir outputs/<run_name> --epoch <N>` instead of `--checkpoint`.

## Training

Prepare the training data as described in [docs/DATA.md](docs/DATA.md), then:

```bash
torchrun --nproc_per_node=4 train.py run_name=relationvggt _data_root=./data/scannetpp_processed
```

The paper setting is 4 GPUs × batch size 7, 200 epochs, bf16 autocast.
Configs are [Hydra](https://hydra.cc) files; any key can be overridden on the command line, e.g.
`_seed=1234` or `training.logger=wandb`. Outputs go to `./outputs/<run_name>`.

To turn a training checkpoint into a slim release checkpoint (decoder weights only):

```bash
python tools/export_checkpoint.py outputs/<run_name>/checkpoint-195.pth my_model.pth --verify
```

### Ablations

The configs of the ablations in the paper are in `configs/ablation/`:

| Config | Ablation |
|---|---|
| `attn_ca.yaml` | cross-attention only |
| `attn_alternating.yaml` | alternating attention |
| `no_dino.yaml` | without DINOv2 features |
| `no_vggt.yaml` | without geometry-backbone features |
| `pointmap_embed.yaml` | point-map embedding as input |
| `mvggt.yaml` | MVGGT-style decoder (train with `train_mvggt.py`, evaluate with `eval_benchmark_mvggt.py`) |
| `hard_select.yaml` | `hard_select: true` when sampling training relations |
| `no_llm_rephrase.yaml` | training annotations without LLM rephrasing |
| `no_postprocess.yaml` | training annotations without post-processing |

```bash
torchrun --nproc_per_node=4 train.py --config-path configs/ablation --config-name attn_ca run_name=abl_attn_ca
```

These configs keep the settings of the runs reported in the paper, including `sa_kv_mode: current`.

## 📖 Citation

```bibtex
@inproceedings{kim2026relationvggt,
  title     = {RelationVGGT: Visual Geometry Transformers for
               3D Spatial Relation Segmentation},
  author    = {Kim, Minsu and Choe, Jaesung and Lee, Jiwoo and
               Wang, Yu-Chiang Frank and Kim, Seon Joo},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

The code is distributed under the PanSt3R Non-Commercial License, see [LICENSE](LICENSE). It includes
code from PanSt3R, Pi3, VGGT, DINOv2, DINOv3, and Mask2Former, and the checkpoints
are trained on ScanNet++; their terms are listed in [NOTICE](NOTICE) and also apply.
