# Data

## Benchmark

The benchmark has 119 relation queries over 833 target views, taken from LERF (31 queries), Replica (48)
and ScanNet++ (40). The licenses of these datasets do not allow us to redistribute their images, so we
release the annotations (queries and masks) and a script that restores the images from your own copies
of the datasets.

**1. Download the annotations** into `./data/benchmark`:

```bash
huggingface-cli download minsu1206/RelationVGGT-benchmark relationvggt_benchmark_annotations.zip \
    --repo-type dataset --local-dir ./data
unzip ./data/relationvggt_benchmark_annotations.zip -d ./data/benchmark
```

```
data/benchmark/
  sources.json                      # source frame of every benchmark image
  lerf_rel_easy/<scene>/pair_<k>/
  replica_rel/<scene>/pair_<k>/
  scannetpp_rel_ver2/<scene>/pair_<k>/
    meta_easy.json                  # relation ("verb"), subject / object names, file names
    src_mask/image.npy              # subject mask in the reference view
    target_mask/<i>.npy             # ground-truth mask of the related object in view i
```

**2. Get the source datasets.**

| Dataset | Where | Expected layout |
|---|---|---|
| ScanNet++ | [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) (application required). Scenes: `25f3b7a318 40aec5fffa 45b0dac5e3 5eb31827b7 6115eddb86 7831862f02 7b6477cb95 a24f64f7fb` | `<root>/data/<scene>/dslr/resized_undistorted_images/*.JPG` |
| Replica | [Replica pre-processed by NICE-SLAM](https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip) | `<root>/<scene>/results/frame*.jpg` |
| LERF | [LERF datasets](https://www.lerf.io/) (`ramen`, `teatime`, `waldo_kitchen`) | `<root>/<scene>/images/frame_*.jpg` |

For Replica, the nerfstudio-format folder made by the pre-processing script of
[RelationField](https://github.com/boschresearch/relationfield) / [OpenNeRF](https://github.com/opennerf/opennerf)
(`<root>/replica_<scene>/images/frame_*.jpg`) also works.

**3. Restore the images:**

```bash
python tools/prepare_benchmark.py --annotations ./data/benchmark \
    --scannetpp /path/to/scannetpp --replica /path/to/Replica --lerf /path/to/lerf
```

This writes `src/image.png` and `target/<i>.png` into every `pair_<k>` folder and checks each image
against the size and a coarse signature stored in `sources.json`. A dataset whose path is not given is
skipped, and `eval_benchmark.py` needs all three.

Notes on exactness:

- ScanNet++ and LERF images are restored bit-exactly, except three LERF views
  (`waldo_kitchen/pair_7`, targets 5-7) that we had stored at another resolution; they are replaced by
  the original LERF frames, with the masks resampled. This does not change the results
  (LERF mIoU 0.2983 -> 0.2982 for `relationvggt_best.pth`).
- For Replica, the numbers in the README were computed on the nerfstudio-format frames, which are
  JPEG re-encodings of the NICE-SLAM frames (mean absolute difference of about 1 gray level). With the
  NICE-SLAM frames the Replica results change slightly: mIoU 0.4498 -> 0.4520 for
  `relationvggt_best.pth` and 0.4284 -> 0.4269 for `relationvggt_reproduce.pth`
  (average 0.4048 -> 0.4055 and 0.3908 -> 0.3903).

## Training data

Training uses ScanNet++ scenes with relation annotations that we generate with a VLM/LLM pipeline.
The generated data is too large to host; the code that generates it will be released.

<!-- TODO(before publishing): link to the data-generation code -->

`_data_root` expects:

```
<_data_root>/
  parsed_edges_postprocessed_v3_augment_fill_gpt5.2_r4.json   # relation annotations (all scenes)
  test_ids.txt                                                # held-out scene ids
  semantics_2d/undistorted/<scene_id>/<frame>.JPG             # undistorted ScanNet++ DSLR images
  full0406/<scene_id>/
    frame_mask_maps/<frame>_final_map.npy                     # per-frame object-id map
    frame_intermediate/<frame>_intermediate.json              # per-frame object list
```

The folder and file names can be changed in the config (`scene_subdir`, `image_subdir`,
`parsed_edges_path`).
