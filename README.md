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

- **2026.9** RelationVGGT is accepted to **NeurIPS 2026**! See you in Sydney.
- **Code release:** 🚧 The code is being cleaned up and will be released **around the CVPR 2027 submission deadline**. Please ⭐ star or watch this repository to get notified.

## 🗂️ Release Plan

- [ ] Inference code
- [ ] Pretrained checkpoints
- [ ] Training code
- [ ] Automated relation annotation pipeline & data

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
