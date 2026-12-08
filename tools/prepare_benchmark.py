"""Restore the images of the RelationVGGT benchmark from the source datasets.

The benchmark annotations (relation queries and masks) are distributed without images,
because the licenses of the source datasets do not allow us to redistribute them.
This script copies the frames listed in the annotation package's ``sources.json``
from your own copies of the source datasets into the benchmark folder.

Example:
    python tools/prepare_benchmark.py --annotations ./data/benchmark \
        --scannetpp /path/to/scannetpp \
        --replica   /path/to/Replica \
        --lerf      /path/to/lerf \
        --lerf_ovs  /path/to/lerf_ovs

Expected layouts of the source datasets (see docs/DATA.md):
    --scannetpp  <root>/data/<scene_id>/dslr/resized_undistorted_images/<frame>.JPG
    --replica    <root>/<scene>/results/frame<XXXXXX>.jpg           (NICE-SLAM Replica), or
                 <root>/replica_<scene>/images/frame_<XXXXX>.jpg    (nerfstudio format, 200 frames per scene)
    --lerf       <root>/<scene>/images/frame_<XXXXX>.jpg            (original LERF datasets)
    --lerf_ovs   <root>/waldo_kitchen/images/frame_<XXXXX>.jpg      (LERF-OVS from LangSplat; 3 views only)

A dataset whose root is not given is skipped. Every restored image is checked against
the size and a coarse 8x8 signature stored in ``sources.json``.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

SIGNATURE_TOLERANCE = 4.0  # mean absolute difference of the 8x8 gray-level signature


def signature(img):
    """8x8 block-mean gray levels of an RGB image, as a list of 64 ints."""
    small = img.convert("L").resize((8, 8), Image.BOX)
    return [int(v) for v in np.asarray(small).reshape(-1)]


def candidates(entry, roots):
    """Possible locations of the source frame of one benchmark image."""
    root = roots.get(entry["dataset"])
    if root is None:
        return None
    scene, frame = entry["scene"], entry["frame"]
    if entry["dataset"] == "scannetpp":
        sub = os.path.join("dslr", "resized_undistorted_images", frame)
        return [os.path.join(root, "data", scene, sub), os.path.join(root, scene, sub)]
    if entry["dataset"] == "replica":
        return [
            os.path.join(root, scene, "results", entry["nice_slam_frame"]),
            os.path.join(root, f"replica_{scene}", "images", frame),
            os.path.join(root, scene, "images", frame),
        ]
    return [os.path.join(root, scene, "images", frame)]  # lerf, lerf_ovs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", required=True, help="Extracted annotation package (contains sources.json)")
    parser.add_argument("--out", default=None, help="Output benchmark folder (default: fill --annotations in place)")
    parser.add_argument("--scannetpp", default=None, help="ScanNet++ root")
    parser.add_argument("--replica", default=None, help="Replica root (NICE-SLAM or nerfstudio format)")
    parser.add_argument("--lerf", default=None, help="Original LERF datasets root")
    parser.add_argument("--lerf_ovs", default=None, help="LERF-OVS (LangSplat) root")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite images that already exist")
    args = parser.parse_args()

    out = args.out or args.annotations
    roots = {"scannetpp": args.scannetpp, "replica": args.replica, "lerf": args.lerf, "lerf_ovs": args.lerf_ovs}
    with open(os.path.join(args.annotations, "sources.json")) as f:
        entries = json.load(f)["images"]

    if os.path.abspath(out) != os.path.abspath(args.annotations):
        shutil.copytree(args.annotations, out, dirs_exist_ok=True)

    stats = {name: {"done": 0, "skipped": 0, "problems": []} for name in roots}
    for entry in entries:
        stat = stats[entry["dataset"]]
        dst = os.path.join(out, entry["image"])
        paths = candidates(entry, roots)
        if paths is None:
            stat["skipped"] += 1
            continue
        if os.path.exists(dst) and not args.overwrite:
            stat["done"] += 1
            continue
        src = next((p for p in paths if os.path.exists(p)), None)
        if src is None:
            stat["problems"].append(f"{entry['image']}: source frame not found, tried {paths}")
            continue
        img = Image.open(src).convert("RGB")
        if list(img.size) != entry["size"]:
            stat["problems"].append(f"{entry['image']}: {src} is {img.size}, expected {tuple(entry['size'])}")
            continue
        diff = float(np.abs(np.array(signature(img)) - np.array(entry["signature"])).mean())
        if diff > SIGNATURE_TOLERANCE:
            stat["problems"].append(f"{entry['image']}: {src} is not the expected frame (signature differs by {diff:.1f})")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        img.save(dst)
        stat["done"] += 1

    failed = False
    for name, stat in stats.items():
        total = stat["done"] + stat["skipped"] + len(stat["problems"])
        if total == 0:
            continue
        if stat["skipped"]:
            print(f"[{name}] skipped {stat['skipped']} images (no --{name} given)")
            continue
        print(f"[{name}] {stat['done']}/{total} images ready")
        for line in stat["problems"][:5]:
            print("   ", line)
        if len(stat["problems"]) > 5:
            print(f"    ... and {len(stat['problems']) - 5} more")
        failed = failed or bool(stat["problems"])
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
