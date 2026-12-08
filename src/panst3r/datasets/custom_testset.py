import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import glob
from PIL import Image
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset


def _resize_to(img, size):
    if img.shape[-2:] == size:
        return img
    return F.interpolate(img.unsqueeze(0), size=size, mode="bilinear", align_corners=False)[0]


def _resize_mask_to(mask, size):
    if mask.shape[-2:] == size:
        return mask
    return F.interpolate(mask.unsqueeze(0).unsqueeze(0), size=size, mode="nearest")[0, 0]


class CustomRelLERF(Dataset):
    def __init__(self, root_dir, mode: str = "easy"):
        assert mode in ["easy", "hard", "none"]
        self.root_dir = os.path.join(root_dir, f"lerf_rel_{mode}")
        self.json_file_format = f"meta_{mode}.json" if mode != "none" else "meta.json"
        self.scenes = glob.glob(f"{self.root_dir}/*")

        self.sample_dirs = []
        for scene in self.scenes:
            self.sample_dirs += list(glob.glob(f"{scene}/*"))

    def __len__(self):
        return len(self.sample_dirs)

    def __getitem__(self, idx):
        sample_dir = self.sample_dirs[idx]
        with open(os.path.join(sample_dir, self.json_file_format)) as f:
            meta = json.load(f)

        subject = TF.to_tensor(Image.open(os.path.join(sample_dir, meta["src_image"])).convert("RGB"))
        subject_mask = torch.from_numpy(np.load(os.path.join(sample_dir, meta["src_mask"]))).float()
        ref_size = subject.shape[-2:]

        target_imgs, target_masks, has_object = [], [], []
        for t in meta["targets"]:
            img = TF.to_tensor(Image.open(os.path.join(sample_dir, t["image"])).convert("RGB"))
            mask = torch.from_numpy(np.load(os.path.join(sample_dir, t["mask"]))).float()
            target_imgs.append(_resize_to(img, ref_size))
            target_masks.append(_resize_mask_to(mask, ref_size))
            has_object.append(t["has_object"])

        return {
            "subject": subject,
            "subject_mask": subject_mask,
            "target": torch.stack(target_imgs),
            "target_masks": torch.stack(target_masks),
            "verb": meta["verb"],
            "src_object": meta["src_object"],
            "tgt_object": meta["tgt_object"],
            "has_object": has_object,
        }

class CustomRelReplica(Dataset):
    def __init__(self, root_dir, mode: str = "easy"):
        assert mode in ["easy", "hard", "none"]
        self.root_dir = root_dir
        self.json_file_format = f"meta_{mode}.json" if mode != "none" else "meta.json"

        self.sample_dirs = []
        self.scenes = glob.glob(f"{self.root_dir}/*")
        for scene in self.scenes:
            self.sample_dirs += list(glob.glob(f"{scene}/*"))

    def __len__(self):
        return len(self.sample_dirs)

    def __getitem__(self, idx):
        sample_dir = self.sample_dirs[idx]
        with open(os.path.join(sample_dir, self.json_file_format)) as f:
            meta = json.load(f)

        subject = TF.to_tensor(Image.open(os.path.join(sample_dir, meta["src_image"])).convert("RGB"))
        subject_mask = torch.from_numpy(np.load(os.path.join(sample_dir, meta["src_mask"]))).float()
        ref_size = subject.shape[-2:]

        target_imgs, target_masks, has_object = [], [], []
        for t in meta["targets"]:
            img = TF.to_tensor(Image.open(os.path.join(sample_dir, t["image"])).convert("RGB"))
            mask = torch.from_numpy(np.load(os.path.join(sample_dir, t["mask"]))).float()
            target_imgs.append(_resize_to(img, ref_size))
            target_masks.append(_resize_mask_to(mask, ref_size))
            has_object.append(t["has_object"])

        return {
            "subject": subject,
            "subject_mask": subject_mask,
            "target": torch.stack(target_imgs),
            "target_masks": torch.stack(target_masks),
            "verb": meta["verb"],
            "src_object": meta["src_object"],
            "tgt_object": meta["tgt_object"],
            "has_object": has_object,
        }


# Debugging !
if __name__ == "__main__":
    ROOT = "./data/benchmark"
    for cls, kwargs, label in [
        (CustomRelLERF,    {"root_dir": ROOT, "mode": "easy"},  "LERF easy"),
        (CustomRelLERF,    {"root_dir": ROOT, "mode": "hard"},  "LERF hard"),
        (CustomRelReplica, {"root_dir": f"{ROOT}/replica_rel", "mode": "easy"}, "Replica easy"),
    ]:
        ds = cls(**kwargs)
        print(f"\n[{label}]  len={len(ds)}")
        item = ds[0]
        print(f"  verb        : {item['verb']}")
        print(f"  src_object  : {item['src_object']}")
        print(f"  tgt_object  : {item['tgt_object']}")
        print(f"  subject     : {tuple(item['subject'].shape)}  dtype={item['subject'].dtype}")
        print(f"  subject_mask: {tuple(item['subject_mask'].shape)}  dtype={item['subject_mask'].dtype}")
        print(f"  target      : {tuple(item['target'].shape)}  dtype={item['target'].dtype}")
        print(f"  target_masks: {tuple(item['target_masks'].shape)}  dtype={item['target_masks'].dtype}")
        print(f"  has_object  : {item['has_object']}")

    # result ; 0419 12:25AM
    """
    [LERF easy]  len=31
    verb        : on
    src_object  : cookies
    tgt_object  : plate
    subject     : (3, 738, 994)  dtype=torch.float32
    subject_mask: (738, 994)  dtype=torch.float32
    target      : (7, 3, 738, 994)  dtype=torch.float32
    target_masks: (7, 738, 994)  dtype=torch.float32
    has_object  : [True, True, True, True, True, True, True]

    [LERF hard]  len=31
    verb        : on
    src_object  : cookies
    tgt_object  : plate
    subject     : (3, 738, 994)  dtype=torch.float32
    subject_mask: (738, 994)  dtype=torch.float32
    target      : (7, 3, 738, 994)  dtype=torch.float32
    target_masks: (7, 738, 994)  dtype=torch.float32
    has_object  : [True, True, True, True, False, False, False]

    [Replica easy]  len=48
    verb        : adjacent to
    src_object  : basket
    tgt_object  : sideboard
    subject     : (3, 680, 1200)  dtype=torch.float32
    subject_mask: (680, 1200)  dtype=torch.float32
    target      : (7, 3, 680, 1200)  dtype=torch.float32
    target_masks: (7, 680, 1200)  dtype=torch.float32
    has_object  : [True, True, True, True, True, True, True]
    """
    