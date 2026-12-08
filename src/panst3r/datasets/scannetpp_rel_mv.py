from __future__ import annotations

import json
import os
import os.path as osp
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F
from dust3r.utils.image import imread_cv2
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from transformers import AutoModel

SampleMode = Literal["plain", "mask_merged", "dense"]

DEFAULT_PARSED_EDGES = "parsed_edges.json"
DEFAULT_SCENE_SUBDIR = "full0406"
DEFAULT_IMAGE_SUBDIR = "semantics_2d/undistorted"
DEFAULT_TRAIN_IDS = "train_ids.txt"
DEFAULT_TEST_IDS = "test_ids.txt"
DEFAULT_VAL_EDGES_PER_SCENE = 4
DEFAULT_AUTO_TRAIN_SCENE_RATIO = 0.97

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class EdgeRecord:
    scene_id: str
    edge_uid: str
    a_id: int
    b_id: int
    subject_id: int
    target_id: int
    subject_label: str
    target_label: str
    relations: tuple[str, ...]
    is_backward: bool
    image_to_tag_pairs: dict[str, tuple[tuple[int, int], ...]]
    available_images: tuple[str, ...]


@dataclass(frozen=True)
class SceneAssets:
    scene_id: str
    scene_dir: Path
    image_dir: Optional[Path]
    mask_dir: Path
    intermediate_dir: Path
    image_lookup: dict[str, Path]
    mask_map_lookup: dict[str, Path]
    intermediate_lookup: dict[str, Path]
    mask_stems: set[str]
    intermediate_stems: set[str]


class _RetryableSampleError(RuntimeError):
    pass


class Transform:
    def __init__(self, resolution: tuple[int, int]):
        self.resolution = resolution  # (W, H)
        self._to_tensor = T.ToTensor()

    def __call__(self, image_paths: list) -> torch.Tensor:
        # Load each image as a PIL RGB image and convert to [0, 1] float tensor
        tensors = [self._to_tensor(Image.open(str(p)).convert("RGB")) for p in image_paths]
        images_torch = torch.stack(tensors)  # (N, 3, H, W) in [0, 1]
        w_out, h_out = self.resolution
        return F.interpolate(images_torch, size=(h_out, w_out), mode="bilinear", align_corners=False)

class TransformLegacy:
    def __init__(self, resolution: tuple[int, int]):
        self.resolution = resolution  # (W, H)

    def __call__(self, images: np.ndarray) -> torch.Tensor:
        images_torch = torch.from_numpy(images.astype(np.float32))  # (N, 3, H, W)
        w_out, h_out = self.resolution
        return F.interpolate(images_torch, size=(h_out, w_out), mode="bilinear", align_corners=False)

class MaskTransform:
    def __init__(self, resolution: tuple[int, int]):
        self.resolution = resolution  # (W, H)

    def __call__(self, masks: np.ndarray, binary: bool = True) -> torch.Tensor:
        masks_torch = torch.from_numpy(masks.astype(np.float32)).unsqueeze(1)  # (N, 1, H, W)
        w_out, h_out = self.resolution
        resized = F.interpolate(masks_torch, size=(h_out, w_out), mode="nearest").squeeze(1)
        if binary:
            return (resized > 0.5).float()
        return resized


class ScanNetppRelationMV(Dataset):
    """
    Multi-view relation dataset driven by parsed scene-graph edges.

    Behavior changes in this refactor:
    - Contains only one ScanNet relation class implementation.
    - Legacy num_rel_pairs sampling is removed (one edge per sample).
    - Uses scene-level split files: train_ids.txt / test_ids.txt.
      - Files can be passed by args or default to dataset root.
      - Missing files are auto-created and saved.
    - Split policy:
      - split='train': use all records from train scenes; no per-scene validation holdout.
      - split='test': for each test scene, sort records by edge_uid and keep only
        the first `val_edges_per_scene` records; combine across all test scenes.
    - overfit_mode=True:
      - disables all split logic/files
      - train/test both use the exact same full edge set
    """

    def __init__(
        self,
        root,
        split: str = "train",
        load_image: bool = True,
        resolution=None,
        close_vocab: bool = False,
        binary: bool = False,
        mask_merging: bool = False,
        merge_loose: bool = False,
        loose_least_n: int = -1,
        shared_view_least_n: int = 1,
        hard_select: bool = False,
        use_canonical_label: bool = False,
        merge_dense: bool = False,
        multi_predicate: bool = True,
        parsed_edges_path: Optional[str] = None,
        scene_subdir: str = DEFAULT_SCENE_SUBDIR,
        image_subdir: str = DEFAULT_IMAGE_SUBDIR,
        n_src: int = 1,
        n_tgt: int = 5,
        max_retries: int = 4,
        seed: int = 777,
        train_ids_path: Optional[str] = None,
        test_ids_path: Optional[str] = None,
        val_edges_per_scene: int = DEFAULT_VAL_EDGES_PER_SCENE,
        auto_train_scene_ratio: float = DEFAULT_AUTO_TRAIN_SCENE_RATIO,
        overfit_mode: bool = False,
        sampling_temperature: int = 0,
        rare_predicate_filter: bool = False,
        **_unused_kwargs: Any,
    ):

        self.negatives = ["none", "next to", "and"]
        
        self.root = Path(root)
        if not self.root.exists():
            raise ValueError(f"Root directory does not exist: {self.root}")

        self.split = split
        self.load_image = bool(load_image)
        self.close_vocab = bool(close_vocab)
        self.binary = bool(binary)
        self.hard_select = bool(hard_select)
        self.use_canonical_label = bool(use_canonical_label)
        self.merge_dense = bool(merge_dense)
        self.merge_loose = bool(merge_loose)
        self.loose_least_n = int(loose_least_n)
        self.shared_view_least_n = int(shared_view_least_n)
        self.mask_merging = bool(mask_merging)
        self.multi_predicate = bool(multi_predicate)
        self.scene_subdir = scene_subdir
        self.image_subdir = image_subdir
        self.n_src = int(n_src)
        self.n_tgt = int(n_tgt)
        self.n_views_total = self.n_src + self.n_tgt
        self.num_views = self.n_views_total  # compatibility
        self.max_retries = max(1, int(max_retries))
        self.seed = int(seed)
        self.val_edges_per_scene = max(0, int(val_edges_per_scene))
        self.auto_train_scene_ratio = float(auto_train_scene_ratio)
        self.overfit_mode = bool(overfit_mode)
        self.sampling_temperature = int(sampling_temperature)
        self.rare_predicate_filter = bool(rare_predicate_filter)
        if not (0.0 < self.auto_train_scene_ratio < 1.0):
            raise ValueError(
                f"auto_train_scene_ratio must be in (0, 1), got {self.auto_train_scene_ratio}"
            )

        if self.n_src <= 0 or self.n_tgt <= 0:
            raise ValueError(f"n_src and n_tgt must both be positive. Got n_src={n_src}, n_tgt={n_tgt}")

        self.sample_mode = self._resolve_sample_mode(self.merge_dense, self.mask_merging)
        self._set_resolution(resolution)

        parsed_path = self._resolve_parsed_edges_path(parsed_edges_path)
        parsed_data = self._load_json(parsed_path)
        if not isinstance(parsed_data, (dict, list)):
            raise ValueError(f"Unsupported parsed edge format in {parsed_path}")

        all_scene_ids = self._collect_scene_ids(parsed_data)
        if self.overfit_mode:
            # In overfit mode we intentionally bypass split files.
            all_scene_ids = sorted(set(all_scene_ids))
            self.train_ids_file = None
            self.test_ids_file = None
            self.train_scene_ids = list(all_scene_ids)
            self.test_scene_ids = list(all_scene_ids)
        else:
            self.train_ids_file, self.test_ids_file = self._resolve_split_id_paths(
                train_ids_path=train_ids_path,
                test_ids_path=test_ids_path,
            )
            self.train_scene_ids, self.test_scene_ids = self._load_or_create_scene_splits(all_scene_ids)

        self.scene_assets: dict[str, Optional[SceneAssets]] = {}
        all_records = self._build_edge_records(parsed_data)
        if self.overfit_mode:
            # Train/test should be identical for overfit experiments.
            self.records = list(all_records)
        else:
            self.records = self._select_records_for_current_split(all_records)
        if not self.records:
            raise RuntimeError(
                "No valid edge records after split/filtering. "
                "Check parsed edge file, scene/image folders, split files, and n_src+n_tgt."
            )

        self.bert_model = AutoModel.from_pretrained("jinaai/jina-embeddings-v3", trust_remote_code=True,
            # pinned: later revisions of the remote code change the embeddings
            revision="ab036b023d30b4d1138c4c3bfa9f0c445ab455d6",
            code_revision="845308d0fd72a8406a3e378450e1a09522790419")

        self.rare_predicate_replacement_map: dict[str, str] = {}
        if self.rare_predicate_filter:
            self._apply_rare_predicate_filter()

        self.scenes = sorted({r.scene_id for r in self.records})
        self.items = list(range(len(self.records)))
        self.sample_weights: Optional[np.ndarray] = None
        if self.sampling_temperature > 1:
            self._apply_sampling_temperature()

        # Predicate vocab and embedding table are kept for compatibility with existing code.
        self.predicate_vocab = self._build_predicate_vocab(self.records)
        self.predicates_idx = {p: i for i, p in enumerate(self.predicate_vocab)}
        self.n_max_verbs_for_pair = 1 if self.hard_select else max(len(r.relations) for r in self.records)

        self.none_embed = self._to_1d_float32(self.bert_model.encode("none"))

        self.canonical_phrases = ["and", "next to", "none"]
        self.negative_canonicals = {"and": self._to_1d_float32(self.bert_model.encode("and")), 
                                    "next to": self._to_1d_float32(self.bert_model.encode("next to")), 
                                    "none": self.none_embed}

        self.predicate_dim = int(self.none_embed.shape[0])
        self.predicate_embeds = self._build_predicate_embeddings(self.predicate_vocab)
        self.noun_dim = self.predicate_dim

        self._mask_map_cache: dict[Path, np.ndarray] = {}
        self._mask_map_cache_order: list[Path] = []
        self._intermediate_cache: dict[Path, dict[str, int]] = {}
        self._intermediate_cache_order: list[Path] = []
        self._cache_limit = 256

    def _set_resolution(self, resolution) -> None:
        if isinstance(resolution, list):
            if len(resolution) != 1:
                raise NotImplementedError("Multiple resolutions are not supported.")
            resolution = resolution[0]
        if not (isinstance(resolution, (tuple, list)) and len(resolution) == 2):
            raise NotImplementedError(f"Invalid resolution: {resolution}")
        w, h = int(resolution[0]), int(resolution[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"Resolution must be positive. Got {(w, h)}")
        self.resolution = (w, h)
        self.transform = Transform(self.resolution)
        self.transform_legacy = TransformLegacy(self.resolution)
        self.mask_transform = MaskTransform(self.resolution)

    def _resolve_sample_mode(self, merge_dense: bool, mask_merging: bool) -> SampleMode:
        if merge_dense:
            return "dense"
        if mask_merging:
            return "mask_merged"
        return "plain"

    def _resolve_parsed_edges_path(self, parsed_edges_path: Optional[str]) -> Path:
        if parsed_edges_path is None:
            return self.root / DEFAULT_PARSED_EDGES
        p = Path(parsed_edges_path)
        return p if p.is_absolute() else (self.root / p)

    def _resolve_split_id_paths(
        self,
        train_ids_path: Optional[str],
        test_ids_path: Optional[str],
    ) -> tuple[Path, Path]:
        train_path = Path(train_ids_path) if train_ids_path is not None else (self.root / DEFAULT_TRAIN_IDS)
        test_path = Path(test_ids_path) if test_ids_path is not None else (self.root / DEFAULT_TEST_IDS)
        if not train_path.is_absolute():
            train_path = self.root / train_path
        if not test_path.is_absolute():
            test_path = self.root / test_path
        return train_path, test_path

    def _load_json(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"JSON file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _collect_scene_ids(self, parsed_data: Any) -> list[str]:
        scene_ids: set[str] = set()
        if isinstance(parsed_data, dict):
            for scene_id in parsed_data.keys():
                sid = self._safe_str(scene_id, "").strip()
                if sid:
                    scene_ids.add(sid)
        else:
            raise NotImplementedError(f"Unsupported parsed edge format: {type(parsed_data)}")
        # # Keep for strict debugging
        # elif isinstance(parsed_data, list):
        #     for edge in parsed_data:
        #         if not isinstance(edge, dict):
        #             continue
        #         sid = self._safe_str(edge.get("scene_id", ""), "").strip()
        #         if sid:
        #             scene_ids.add(sid)
        return sorted(scene_ids)

    def _read_scene_id_file(self, path: Path) -> list[str]:
        if not path.exists():
            return []
        scene_ids: list[str] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            scene_ids.append(line)
        return sorted(set(scene_ids))

    def _write_scene_id_file(self, path: Path, scene_ids: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [sid.strip() for sid in scene_ids if sid.strip()]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def _load_or_create_scene_splits(self, all_scene_ids: list[str]) -> tuple[list[str], list[str]]:
        known = sorted(set(all_scene_ids))
        known_set = set(known)

        train_exists = self.train_ids_file.exists()
        test_exists = self.test_ids_file.exists()

        train_ids: list[str]
        test_ids: list[str]

        if train_exists and test_exists:
            train_ids = self._read_scene_id_file(self.train_ids_file)
            test_ids = self._read_scene_id_file(self.test_ids_file)
        elif train_exists and not test_exists:
            train_ids = self._read_scene_id_file(self.train_ids_file)
            train_set = set(train_ids)
            test_ids = sorted([sid for sid in known if sid not in train_set])
            self._write_scene_id_file(self.test_ids_file, test_ids)
        elif test_exists and not train_exists:
            test_ids = self._read_scene_id_file(self.test_ids_file)
            test_set = set(test_ids)
            train_ids = sorted([sid for sid in known if sid not in test_set])
            self._write_scene_id_file(self.train_ids_file, train_ids)
        else:
            shuffled = list(known)
            random.Random(self.seed).shuffle(shuffled)
            n_scene = len(shuffled)
            if n_scene <= 1:
                train_ids = list(shuffled)
                test_ids = []
            else:
                test_count = max(1, int(round(n_scene * (1.0 - self.auto_train_scene_ratio))))
                test_count = min(test_count, n_scene - 1)
                test_ids = sorted(shuffled[:test_count])
                train_ids = sorted(shuffled[test_count:])
            self._write_scene_id_file(self.train_ids_file, train_ids)
            self._write_scene_id_file(self.test_ids_file, test_ids)

        # Keep only scenes that actually exist in parsed edge file.
        train_ids = sorted([sid for sid in train_ids if sid in known_set])
        test_ids = sorted([sid for sid in test_ids if sid in known_set and sid not in set(train_ids)])

        # Role ?? why we need ?? I think this is too redundant for preventing fallback
        # Recover from empty files if needed.
        if not train_ids and not test_ids and known:
            shuffled = list(known)
            random.Random(self.seed).shuffle(shuffled)
            n_scene = len(shuffled)
            if n_scene <= 1:
                train_ids = list(shuffled)
                test_ids = []
            else:
                test_count = max(1, int(round(n_scene * (1.0 - self.auto_train_scene_ratio))))
                test_count = min(test_count, n_scene - 1)
                test_ids = sorted(shuffled[:test_count])
                train_ids = sorted(shuffled[test_count:])
            self._write_scene_id_file(self.train_ids_file, train_ids)
            self._write_scene_id_file(self.test_ids_file, test_ids)

        return train_ids, test_ids

    def _select_records_for_current_split(
        self, all_records: list[EdgeRecord]
    ) -> list[EdgeRecord]:
        """Return records for the current split.

        train: all records from train scenes; 
        test:  per test scene, sort by edge_uid and keep first
               val_edges_per_scene records.
        other: return all records unchanged with no validation set.
        """
        if self.split not in {"train", "test"}:
            return all_records, []

        active_scene_ids = (
            set(self.train_scene_ids) if self.split == "train" else set(self.test_scene_ids)
        )
        if not active_scene_ids:
            active_scene_ids = {r.scene_id for r in all_records}

        split_records = [r for r in all_records if r.scene_id in active_scene_ids]

        # Train split: hold out first K edges per scene as validation.
        by_scene: dict[str, list[EdgeRecord]] = defaultdict(list)
        for rec in split_records:
            by_scene[rec.scene_id].append(rec)

        train_records: list[EdgeRecord] = []
        val_records: list[EdgeRecord] = []
        for scene_id, recs in by_scene.items():
            ordered = sorted(recs, key=lambda r: r.edge_uid)
            k = min(self.val_edges_per_scene, len(ordered))
            val_records.extend(ordered[:k])
            train_records.extend(ordered[k:])

        # Avoid empty-train corner case in tiny datasets.
        if not train_records and split_records:
            train_records = split_records

        if self.split == "test":
            return val_records
        else:
            return train_records


    def _build_predicate_vocab(self, records: list[EdgeRecord]) -> list[str]:
        vocab = set()
        for rec in records:
            vocab.update(rec.relations)
        return sorted(vocab)

    def _apply_sampling_temperature(self) -> None:
        from collections import Counter
        counts: Counter = Counter()
        for r in self.records:
            for p in r.relations:
                counts[p] += 1
        total = sum(counts.values()) or 1
        freq: dict[str, float] = {p: c / total for p, c in counts.items()}

        T = self.sampling_temperature
        raw_weights = np.empty(len(self.records), dtype=np.float64)
        for i, r in enumerate(self.records):
            if r.relations:
                rep_freq = min(freq.get(p, 1.0) for p in r.relations)
            else:
                rep_freq = 1.0
            raw_weights[i] = rep_freq ** (-1.0 / T)

        self.sample_weights = (raw_weights / raw_weights.sum()).astype(np.float32)
        rng = np.random.default_rng(self.seed)
        self.items = rng.choice(
            len(self.records), size=len(self.records), replace=True, p=self.sample_weights
        ).tolist()

    def resample(self, epoch: int) -> None:
        if self.sampling_temperature > 1 and self.sample_weights is not None:
            print("[DEBUG] : resample done!")
            rng = np.random.default_rng(self.seed + epoch)
            self.items = rng.choice(
                len(self.records), size=len(self.records), replace=True, p=self.sample_weights
            ).tolist()

    def _apply_rare_predicate_filter(self, threshold: int = 5) -> None:
        import dataclasses
        from collections import Counter

        counts: Counter = Counter(p for r in self.records for p in r.relations)
        rare = {p for p, c in counts.items() if c <= threshold}
        if not rare:
            return

        common = [p for p, c in counts.items() if c > threshold]

        with torch.no_grad():
            rare_embeds = {
                p: torch.tensor(self._to_1d_float32(self.bert_model.encode(p)))
                for p in rare
            }
            common_matrix = torch.stack([
                torch.tensor(self._to_1d_float32(self.bert_model.encode(p)))
                for p in common
            ])  # [n_common, d]

        replacement_map: dict[str, str] = {}
        for p, emb in rare_embeds.items():
            sims = F.cosine_similarity(emb.unsqueeze(0), common_matrix)
            replacement_map[p] = common[sims.argmax().item()]

        self.rare_predicate_replacement_map = replacement_map
        
        new_records: list[EdgeRecord] = []
        for r in self.records:
            if not any(p in replacement_map for p in r.relations):
                new_records.append(r)
                continue
            seen: set[str] = set()
            new_relations: list[str] = []
            for p in r.relations:
                mapped = replacement_map.get(p, p)
                if mapped not in seen:
                    seen.add(mapped)
                    new_relations.append(mapped)
            new_records.append(dataclasses.replace(r, relations=tuple(new_relations)))
        self.records = new_records

    def _build_predicate_embeddings(self, vocab: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for pred in vocab:
                out[pred] = self._to_1d_float32(self.bert_model.encode(pred))
        return out

    @staticmethod
    def _to_1d_float32(arr: Any) -> np.ndarray:
        x = np.asarray(arr, dtype=np.float32)
        return x.reshape(-1)

    @staticmethod
    def _normalize_stem(name: str) -> str:
        stem = osp.basename(str(name))
        if stem.lower().endswith("_som_nomask.png"):
            stem = stem[: -len("_som_nomask.png")]
        else:
            while True:
                b, ext = osp.splitext(stem)
                if ext.lower() in _IMAGE_EXTS:
                    stem = b
                    continue
                break
        return stem.upper()

    @staticmethod
    def _safe_int(v: Any, fallback: int = -1) -> int:
        try:
            return int(v)
        except (TypeError, ValueError):
            return fallback

    @staticmethod
    def _safe_str(v: Any, fallback: str = "") -> str:
        return fallback if v is None else str(v)

    def _canonical_predicate(self, predicate: str) -> str:
        p = predicate.strip().lower().replace("-", "_").replace(" ", "_")
        alias = {
            "stand_on": "standing_on",
            "lie_on": "lying_on",
            "support": "supporting",
            "support_by": "supported_by",
            "nextto": "next_to",
            "closeby": "close_to",
            "infrontof": "in_front_of",
            "partof": "part_of",
            "samekind": "same_type",
        }
        return alias.get(p, p)

    def _normalize_relations(self, relations_raw: Any) -> list[str]:
        if isinstance(relations_raw, str):
            items = [relations_raw]
        elif isinstance(relations_raw, list):
            items = relations_raw
        else:
            items = []

        out: list[str] = []
        for rel in items:
            for token in str(rel).split(","):
                token = token.strip()
                if not token:
                    continue
                token = self._canonical_predicate(token) if self.use_canonical_label else token.lower()
                if token:
                    out.append(token)
        return sorted(set(out))

    def _resolve_scene_dir(self, scene_id: str) -> Optional[Path]:
        candidates = [
            self.root / self.scene_subdir / scene_id,
            self.root / scene_id,
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    def _resolve_image_dir(self, scene_id: str, scene_dir: Path) -> Optional[Path]:
        candidates = [
            self.root / self.image_subdir / scene_id,
            self.root / "semantics_2d" / "undistorted" / scene_id,
            scene_dir / "images",
            scene_dir / "som_images",
        ]
        for c in candidates:
            if c.exists():
                return c
        return None

    def _build_image_lookup(self, image_dir: Optional[Path]) -> dict[str, Path]:
        if image_dir is None:
            return {}
        lookup: dict[str, Path] = {}
        for name in sorted(os.listdir(image_dir)):
            path = image_dir / name
            if not path.is_file():
                continue
            stem = self._normalize_stem(name)
            if stem not in lookup:
                lookup[stem] = path
        return lookup

    def _build_scene_assets(self, scene_id: str) -> Optional[SceneAssets]:
        if scene_id in self.scene_assets:
            return self.scene_assets[scene_id]

        scene_dir = self._resolve_scene_dir(scene_id)
        if scene_dir is None:
            self.scene_assets[scene_id] = None
            return None

        mask_dir = scene_dir / "frame_mask_maps"
        intermediate_dir = scene_dir / "frame_intermediate"
        if not mask_dir.exists() or not intermediate_dir.exists():
            self.scene_assets[scene_id] = None
            return None

        image_dir = self._resolve_image_dir(scene_id, scene_dir)
        image_lookup = self._build_image_lookup(image_dir)

        mask_map_lookup: dict[str, Path] = {}
        for n in os.listdir(mask_dir):
            if n.endswith("_final_map.npy"):
                stem = self._normalize_stem(n[: -len("_final_map.npy")])
                mask_map_lookup[stem] = mask_dir / n

        intermediate_lookup: dict[str, Path] = {}
        for n in os.listdir(intermediate_dir):
            if n.endswith("_intermediate.json"):
                stem = self._normalize_stem(n[: -len("_intermediate.json")])
                intermediate_lookup[stem] = intermediate_dir / n

        mask_stems = set(mask_map_lookup.keys())
        intermediate_stems = set(intermediate_lookup.keys())

        assets = SceneAssets(
            scene_id=scene_id,
            scene_dir=scene_dir,
            image_dir=image_dir,
            mask_dir=mask_dir,
            intermediate_dir=intermediate_dir,
            image_lookup=image_lookup,
            mask_map_lookup=mask_map_lookup,
            intermediate_lookup=intermediate_lookup,
            mask_stems=mask_stems,
            intermediate_stems=intermediate_stems,
        )
        self.scene_assets[scene_id] = assets
        return assets

    def _valid_view_for_scene(self, scene_assets: SceneAssets, image_name: str) -> bool:
        stem = self._normalize_stem(image_name)
        if stem not in scene_assets.mask_stems or stem not in scene_assets.intermediate_stems:
            return False
        if scene_assets.image_lookup:
            return stem in scene_assets.image_lookup
        return True

    def _build_edge_records(self, parsed_data: Any) -> list[EdgeRecord]:
        raw_edges: list[dict[str, Any]] = []
        if isinstance(parsed_data, dict):
            for scene_id, edges in parsed_data.items():
                if not isinstance(edges, list):
                    continue
                for e in edges:
                    if isinstance(e, dict):
                        copied = dict(e)
                        copied.setdefault("scene_id", scene_id)
                        raw_edges.append(copied)
        elif isinstance(parsed_data, list):
            raw_edges = [e for e in parsed_data if isinstance(e, dict)]

        records: list[EdgeRecord] = []
        for i, edge in enumerate(raw_edges):
            scene_id = self._safe_str(edge.get("scene_id", "")).strip()
            if not scene_id:
                continue
            scene_assets = self._build_scene_assets(scene_id)
            if scene_assets is None:
                continue

            relations = tuple(self._normalize_relations(edge.get("relations", [])))
            if not relations:
                continue

            views_raw = edge.get("views", [])
            if not isinstance(views_raw, list):
                continue

            image_to_tag_pairs_raw: dict[str, list[tuple[int, int]]] = defaultdict(list)
            for v in views_raw:
                if not isinstance(v, dict):
                    continue
                image_name = self._safe_str(v.get("image_name", "")).strip()
                tag_pair = v.get("tag_pair", [])
                if not image_name or not isinstance(tag_pair, list) or len(tag_pair) < 2:
                    continue
                try:
                    t0, t1 = int(tag_pair[0]), int(tag_pair[1])
                except (TypeError, ValueError):
                    continue
                if not self._valid_view_for_scene(scene_assets, image_name):
                    continue
                image_to_tag_pairs_raw[image_name].append((t0, t1))

            # Strict mode: drop early if an edge itself has fewer valid views than required.
            # Loose mode: keep it for now and allow post-merge view-count filtering.

            if self.merge_loose and self.loose_least_n > 0 and len(image_to_tag_pairs_raw) < self.loose_least_n:
                continue
            elif not self.merge_loose:
                if len(image_to_tag_pairs_raw) < self.n_views_total:
                    continue

            image_to_tag_pairs: dict[str, tuple[tuple[int, int], ...]] = {}
            for image_name, pairs in image_to_tag_pairs_raw.items():
                uniq = sorted(set(pairs))
                image_to_tag_pairs[image_name] = tuple(uniq)
            available_images = tuple(sorted(image_to_tag_pairs.keys()))

            a_id = self._safe_int(edge.get("a_id", edge.get("object_a_id", -1)))
            b_id = self._safe_int(edge.get("b_id", edge.get("object_b_id", -1)))
            subject_id = self._safe_int(edge.get("subject_id", a_id))
            target_id = self._safe_int(edge.get("target_id", b_id))
            subject_label = self._safe_str(edge.get("subject_label", edge.get("a_label", "")))
            target_label = self._safe_str(edge.get("target_label", edge.get("b_label", "")))
            is_backward = bool(edge.get("is_backward", False))

            edge_uid = f"{scene_id}:{subject_id}->{target_id}:{int(is_backward)}:{'|'.join(relations)}:{i}"
            records.append(
                EdgeRecord(
                    scene_id=scene_id,
                    edge_uid=edge_uid,
                    a_id=a_id,
                    b_id=b_id,
                    subject_id=subject_id,
                    target_id=target_id,
                    subject_label=subject_label,
                    target_label=target_label,
                    relations=relations,
                    is_backward=is_backward,
                    image_to_tag_pairs=image_to_tag_pairs,
                    available_images=available_images,
                )
            )
        if self.sample_mode in {"mask_merged", "dense"}:
            records = self._merge_edge_records(records)
        # Final validity gate should happen after merging, especially for merge_loose mode.
        records = [r for r in records if len(r.available_images) >= self.n_views_total]
        return records

    def _merge_edge_records(self, records: list[EdgeRecord]) -> list[EdgeRecord]:
        """
        Merge records with shared-relation and shared-view connectivity.

        Key points:
        - Same (scene, subject, direction) bucket is required.
        - Two edges are merge-connected only if:
          (1) they share at least one relation token, and
          (2) they share at least one valid view.
        - Masks are still merged per view by unioning tag-pairs for that exact view only.
        """
        if len(records) <= 1:
            return records

        by_bucket: dict[tuple[str, int, bool], list[EdgeRecord]] = defaultdict(list)
        for rec in records:
            by_bucket[(rec.scene_id, rec.subject_id, rec.is_backward)].append(rec)

        merged_all: list[EdgeRecord] = []
        merged_counter = 0

        for _, bucket in by_bucket.items():
            if len(bucket) <= 1:
                merged_all.extend(bucket)
                continue

            visited = [False] * len(bucket) # to skip already visited (merged)
            view_sets = [set(r.available_images) for r in bucket]
            rel_sets = [set(r.relations) for r in bucket]

            for i in range(len(bucket)):
                if visited[i]:
                    continue

                stack = [i]
                visited[i] = True
                component = [i]

                while stack:
                    cur = stack.pop()
                    cur_rel = rel_sets[cur]
                    for j in range(len(bucket)):
                        if visited[j]:
                            continue
                        shared_rel = cur_rel & rel_sets[j]
                        # Shared-view requirement: no intersection -> no merge connection.
                        shared_views = view_sets[cur] & view_sets[j]
                        if len(shared_rel) > 0 and len(shared_views) >= self.shared_view_least_n:
                            visited[j] = True
                            stack.append(j)
                            component.append(j)

                if len(component) == 1:
                    merged_all.append(bucket[component[0]])
                    continue

                comp_recs = [bucket[idx] for idx in component]
                anchor = comp_recs[0]

                # All records in this bucket have identical relations by construction.
                merged_relations = anchor.relations
                merged_pairs_by_image: dict[str, set[tuple[int, int]]] = defaultdict(set)
                merged_target_ids: set[int] = set()
                merged_target_labels: set[str] = set()

                for rec in comp_recs:
                    merged_target_ids.add(rec.target_id)
                    if rec.target_label:
                        merged_target_labels.add(rec.target_label)
                    for image_name, pairs in rec.image_to_tag_pairs.items():
                        # Per-view merge only: union tag-pairs inside the same image/view.
                        merged_pairs_by_image[image_name].update(pairs)

                image_to_tag_pairs: dict[str, tuple[tuple[int, int], ...]] = {
                    image_name: tuple(sorted(pairs))
                    for image_name, pairs in merged_pairs_by_image.items()
                }
                available_images = tuple(sorted(image_to_tag_pairs.keys()))

                merged_target_ids_sorted = sorted(merged_target_ids)
                merged_target_labels_sorted = sorted(merged_target_labels)
                merged_target_str = ",".join(str(t) for t in merged_target_ids_sorted)
                edge_uid = (
                    f"{anchor.scene_id}:{anchor.subject_id}->{merged_target_str}:"
                    f"{int(anchor.is_backward)}:{'|'.join(merged_relations)}:merged{merged_counter}"
                )
                merged_counter += 1

                merged_all.append(
                    EdgeRecord(
                        scene_id=anchor.scene_id,
                        edge_uid=edge_uid,
                        a_id=anchor.a_id,
                        b_id=anchor.b_id,
                        subject_id=anchor.subject_id,
                        target_id=-1 if len(merged_target_ids_sorted) > 1 else anchor.target_id,
                        subject_label=anchor.subject_label,
                        target_label="|".join(merged_target_labels_sorted)
                        if len(merged_target_labels_sorted) > 1
                        else anchor.target_label,
                        relations=merged_relations,
                        is_backward=anchor.is_backward,
                        image_to_tag_pairs=image_to_tag_pairs,
                        available_images=available_images,
                    )
                )

        return merged_all

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if len(self.items) == 0:
            raise RuntimeError("Dataset is empty.")
        base_item_index = self.items[idx % len(self.items)]
        deterministic = (self.split == "test")

        for attempt in range(self.max_retries):
            sample_index = base_item_index if attempt == 0 else self.items[(idx + attempt) % len(self.items)]
            try:
                return self._build_item(sample_index, deterministic=deterministic, sample_seed=idx * 1009 + attempt)
            except _RetryableSampleError:
                continue
        return None

    def _rng(self, deterministic: bool, sample_seed: int) -> random.Random:
        if deterministic:
            return random.Random(self.seed + sample_seed)
        return random

    def _sample_view_names(self, record: EdgeRecord, rng: random.Random) -> list[str]:
        candidates = list(record.available_images)
        if len(candidates) < self.n_views_total:
            raise _RetryableSampleError("Not enough candidate views for requested n_src+n_tgt")
        selected = rng.sample(candidates, self.n_views_total)
        return selected[: self.n_src] + selected[self.n_src :]

    def _resolve_image_path(self, scene_assets: SceneAssets, image_name: str) -> Optional[Path]:
        stem = self._normalize_stem(image_name)
        p = scene_assets.image_lookup.get(stem)
        if p is not None and p.exists():
            return p
        interm_path = self._intermediate_path(scene_assets, image_name)
        if interm_path.exists():
            data = self._load_json(interm_path)
            if isinstance(data, dict):
                raw = data.get("image_path")
                if raw:
                    p2 = Path(str(raw))
                    if p2.exists():
                        return p2
        return None

    def _mask_map_path(self, scene_assets: SceneAssets, image_name: str) -> Path:
        stem = self._normalize_stem(image_name)
        p = scene_assets.mask_map_lookup.get(stem)
        if p is not None:
            return p
        return scene_assets.mask_dir / f"{stem}_final_map.npy"

    def _intermediate_path(self, scene_assets: SceneAssets, image_name: str) -> Path:
        stem = self._normalize_stem(image_name)
        p = scene_assets.intermediate_lookup.get(stem)
        if p is not None:
            return p
        return scene_assets.intermediate_dir / f"{stem}_intermediate.json"

    def _cache_put(self, cache: dict, order: list, key: Path, value: Any) -> Any:
        cache[key] = value
        order.append(key)
        if len(order) > self._cache_limit:
            old = order.pop(0)
            cache.pop(old, None)
        return value

    def _load_mask_map(self, path: Path) -> np.ndarray:
        cached = self._mask_map_cache.get(path)
        if cached is not None:
            return cached
        if not path.exists():
            raise _RetryableSampleError(f"Mask map missing: {path}")
        arr = np.load(path)
        if arr.ndim != 2:
            raise _RetryableSampleError(f"Unexpected mask map shape for {path}: {arr.shape}")
        return self._cache_put(self._mask_map_cache, self._mask_map_cache_order, path, arr)

    def _load_tag_to_object(self, path: Path) -> dict[str, int]:
        cached = self._intermediate_cache.get(path)
        if cached is not None:
            return cached
        if not path.exists():
            raise _RetryableSampleError(f"Intermediate file missing: {path}")
        data = self._load_json(path)
        tag_to_object = data.get("tag_to_object", {}) if isinstance(data, dict) else {}
        out: dict[str, int] = {}
        if isinstance(tag_to_object, dict):
            for tag, info in tag_to_object.items():
                if not isinstance(info, dict):
                    continue
                out[str(tag)] = self._safe_int(info.get("object_id"), fallback=-1)
        return self._cache_put(self._intermediate_cache, self._intermediate_cache_order, path, out)

    def _tag_pair_to_object_ids(
        self,
        tag_to_object: dict[str, int],
        tag_pairs: tuple[tuple[int, int], ...],
        merge_masks: bool,
    ) -> tuple[list[int], list[int]]:
        if len(tag_pairs) == 0:
            return [], []

        pairs = list(tag_pairs)
        if not merge_masks:
            pairs = [pairs[0]]

        s_ids: set[int] = set()
        o_ids: set[int] = set()
        for t_s, t_o in pairs:
            s_obj = tag_to_object.get(str(t_s), t_s)
            o_obj = tag_to_object.get(str(t_o), t_o)
            s_obj = self._safe_int(s_obj, fallback=-1)
            o_obj = self._safe_int(o_obj, fallback=-1)
            if s_obj >= 0:
                s_ids.add(s_obj)
            if o_obj >= 0:
                o_ids.add(o_obj)
        return sorted(s_ids), sorted(o_ids)

    def _select_relation_tokens(self, record: EdgeRecord, rng: random.Random) -> list[str]:
        rels = list(record.relations)
        if not rels:
            return []
        if self.hard_select:
            return [rels[0]]
        if self.multi_predicate:
            return rels
        return [rng.choice(rels)]

    def _predicate_embed_from_tokens(self, tokens: list[str]) -> np.ndarray:
        if not tokens:
            return np.array(self.none_embed, copy=True)
        embeds = [self.predicate_embeds.get(t, self.none_embed) for t in tokens]
        x = np.stack(embeds, axis=0)
        if x.ndim != 2:
            return np.array(self.none_embed, copy=True)
        return x.mean(axis=0).astype(np.float32)

    def _predicate_indices_from_tokens(self, tokens: list[str]) -> np.ndarray:
        idxs = [self.predicates_idx[t] for t in tokens if t in self.predicates_idx]
        if len(idxs) == 0:
            idxs = [-1]
        idxs = np.asarray(idxs, dtype=np.int64)
        if len(idxs) >= self.n_max_verbs_for_pair:
            return idxs[: self.n_max_verbs_for_pair]
        pad = np.full((self.n_max_verbs_for_pair - len(idxs),), -1, dtype=np.int64)
        return np.concatenate([idxs, pad], axis=0)

    def _build_item(self, sample_index: int, deterministic: bool, sample_seed: int) -> dict[str, Any]:
        rec = self.records[sample_index]
        scene_assets = self._build_scene_assets(rec.scene_id)
        if scene_assets is None:
            raise _RetryableSampleError(f"Scene assets are missing for scene {rec.scene_id}")

        rng = self._rng(deterministic=deterministic, sample_seed=sample_seed)
        selected_view_names = self._sample_view_names(rec, rng)

        image_paths: list[Path] = []
        for name in selected_view_names:
            p = self._resolve_image_path(scene_assets, name)
            if p is None:
                raise _RetryableSampleError(f"Image path not found for {rec.scene_id}/{name}")
            image_paths.append(p)

        if self.load_image:
            try:
                # images_raw = np.stack([imread_cv2(str(p)) for p in image_paths], axis=0).transpose(0, 3, 1, 2)
                # images = self.transform_legacy(images_raw) 
                images = self.transform(image_paths)  # (N, 3, H, W) in [0, 1]
            except Exception as exc:
                raise _RetryableSampleError(
                    f"Failed to load images for scene {rec.scene_id}: {exc}"
                ) from exc
        else:
            images = torch.zeros((self.n_views_total, 3, self.resolution[1], self.resolution[0]), dtype=torch.float32)

        # This variant does not provide camera poses; keep identity extrinsics.
        extrinsics = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], self.n_views_total, axis=0)
        bg_idx = len(self.predicates_idx)

        rel_tokens = self._select_relation_tokens(rec, rng)
        rel_embed = self._predicate_embed_from_tokens(rel_tokens)
        rel_indices = self._predicate_indices_from_tokens(rel_tokens)
        pred_idx_for_mask = next((x for x in rel_indices.tolist() if x >= 0), bg_idx)

        s_masks: list[np.ndarray] = []
        o_masks: list[np.ndarray] = []
        predicate_embeds: list[np.ndarray] = []
        predicate_indices: list[np.ndarray] = []
        not_none: list[int] = []
        verb_labels: list[np.ndarray] = []

        for view_name in selected_view_names:
            mask_map_path = self._mask_map_path(scene_assets, view_name)
            interm_path = self._intermediate_path(scene_assets, view_name)
            mask_map = self._load_mask_map(mask_map_path)
            tag_to_object = self._load_tag_to_object(interm_path)
            tag_pairs = rec.image_to_tag_pairs.get(view_name, tuple())

            merge_masks = self.sample_mode in {"mask_merged", "dense"}
            s_obj_ids, o_obj_ids = self._tag_pair_to_object_ids(tag_to_object, tag_pairs, merge_masks)

            if len(s_obj_ids) == 0 or len(o_obj_ids) == 0:
                s_mask = np.zeros_like(mask_map, dtype=np.float32)
                o_mask = np.zeros_like(mask_map, dtype=np.float32)
                not_none_cur = 0
                rel_embed_cur = np.array(self.none_embed, copy=True)
                rel_indices_cur = np.full((self.n_max_verbs_for_pair,), -1, dtype=np.int64)
            else:
                s_mask = np.isin(mask_map, s_obj_ids).astype(np.float32)
                o_mask = np.isin(mask_map, o_obj_ids).astype(np.float32)
                not_none_cur = int(s_mask.any() and o_mask.any())
                if not_none_cur == 0:
                    rel_embed_cur = np.array(self.none_embed, copy=True)
                    rel_indices_cur = np.full((self.n_max_verbs_for_pair,), -1, dtype=np.int64)
                else:
                    rel_embed_cur = rel_embed
                    rel_indices_cur = rel_indices

            if self.close_vocab:
                if self.binary:
                    label_mask = np.zeros_like(mask_map, dtype=np.int64)
                    label_mask[o_mask > 0.5] = 1
                else:
                    label_mask = np.full(mask_map.shape, bg_idx, dtype=np.int64)
                    label_mask[o_mask > 0.5] = pred_idx_for_mask
            else:
                label_mask = np.zeros_like(mask_map, dtype=np.int64)

            s_masks.append(s_mask)
            o_masks.append(o_mask)
            predicate_embeds.append(rel_embed_cur)
            predicate_indices.append(rel_indices_cur)
            not_none.append(not_none_cur)
            verb_labels.append(label_mask)

        not_none_tensor = torch.from_numpy(np.asarray(not_none, dtype=np.int64))
        if (not_none_tensor.sum() == 0).item():
            raise _RetryableSampleError("Sampled edge has no valid view among selected n_src+n_tgt views")

        # chosen_view_idx: for val/test use index 0; for train randomly sample a valid view.
        valid_indices = [i for i, v in enumerate(not_none) if v == 1]
        if deterministic:
            chosen_view_idx = 0
        else:
            chosen_view_idx = rng.choice(valid_indices)
        chosen_view_idx_tensor = torch.tensor(chosen_view_idx, dtype=torch.long)

        # Return per-view tensors directly (without singleton pair dim).
        s_masks_tensor = self.mask_transform(np.stack(s_masks, axis=0), binary=True)
        o_masks_tensor = self.mask_transform(np.stack(o_masks, axis=0), binary=True)
        verb_label_tensor = self.mask_transform(np.stack(verb_labels, axis=0), binary=False)
        predicate_embed_tensor = torch.from_numpy(np.stack(predicate_embeds, axis=0).astype(np.float32))
        predicate_indices_tensor = torch.from_numpy(np.stack(predicate_indices, axis=0).astype(np.int64))

        true_shape = torch.tensor([images.shape[2], images.shape[3]], dtype=torch.float32)[None].repeat(
            images.shape[0], 1
        )

        # MV views are independent scene captures, not crops of a shared image.
        # Emit placeholder orig_image / crop_boxes_norm so batches mixed with
        # crop-augmented datasets (e.g. ADE20KRelationSingle) collate cleanly.
        orig_image = images[0]  # (3, H, W)
        crop_boxes_norm = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0]] * images.shape[0], dtype=torch.float32
        )

        return dict(
            s_masks=s_masks_tensor,  # (n_views, H, W)
            o_masks=o_masks_tensor,  # (n_views, H, W)
            extrinsics=extrinsics,  # (n_views, 4, 4)
            images=images,  # (n_views, 3, H, W)
            predicate_embeds=predicate_embed_tensor,  # (n_views, D)
            predicate_indices_batch=predicate_indices_tensor,  # (n_views, n_max_verbs_for_pair)
            true_shape=true_shape,  # (n_views, 2)
            not_none=not_none_tensor,  # (n_views,)
            chosen_view_idx=chosen_view_idx_tensor,  # scalar
            anno_key_batch=[rec.edge_uid],
            verb_label_batch=verb_label_tensor,  # (n_views, H, W)
            view_names=selected_view_names,
            n_src=self.n_src,
            n_tgt=self.n_tgt,
            orig_image=orig_image,            # (3, H, W) placeholder = first view
            crop_boxes_norm=crop_boxes_norm,  # (n_views, 4) full-image boxes
            # MV views are independent captures, not crops of a shared image.
            # Always False so the model's crop-pointmap path is skipped.
            is_crop_aug=torch.tensor(False, dtype=torch.bool),
        )

    def sanity_check(self):
        self.sanity_check_to_dir()

    def sanity_check_to_dir(
        self,
        save_dir: str = "./sanity_check_mv",
        max_items: int = 32,
        start_idx: int = 0,
    ) -> None:
        """
        Save sanity-check visualizations as 3xN grids:
        - row 1: RGB images
        - row 2: subject masks
        - row 3: object masks
        where N = n_src + n_tgt.
        """
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if len(self.items) == 0:
            print(f"[sanity_check] dataset is empty. Nothing to save in {out_dir}")
            return

        uid_to_rel = {r.edge_uid: r.relations for r in self.records}
        max_items = max(1, int(max_items))
        start_idx = max(0, int(start_idx))
        end_idx = min(len(self.items), start_idx + max_items)

        saved = 0
        for local_idx in range(start_idx, end_idx):
            base_item_index = self.items[local_idx]
            sample = None
            # Reuse retry logic for stability (same as __getitem__ concept).
            for attempt in range(self.max_retries):
                sample_index = base_item_index if attempt == 0 else self.items[(local_idx + attempt) % len(self.items)]
                try:
                    sample = self._build_item(
                        sample_index,
                        deterministic=True,
                        sample_seed=local_idx * 1009 + attempt,
                    )
                    break
                except _RetryableSampleError:
                    continue

            if sample is None:
                continue

            images = sample["images"]  # (N, 3, H, W)
            s_masks = sample["s_masks"]  # (N, H, W)
            o_masks = sample["o_masks"]  # (N, H, W)
            not_none = sample["not_none"]  # (N,)
            view_names = sample.get("view_names", [])
            edge_uid = sample["anno_key_batch"][0]
            rels = uid_to_rel.get(edge_uid, tuple())
            rel_str = "__".join(rels) if len(rels) > 0 else "none"
            rel_str = rel_str.replace("/", "_")
            scene_id = edge_uid.split(":")[0] if ":" in edge_uid else "scene"

            # Convert image tensors to uint8 HWC.
            img_np = images.detach().cpu().numpy().astype(np.float32)  # (N,3,H,W)
            if img_np.max() <= 1.0:
                img_np = img_np * 255.0
            img_np = np.clip(img_np, 0.0, 255.0).astype(np.uint8)
            img_np = np.transpose(img_np, (0, 2, 3, 1))  # (N,H,W,3)

            s_np = s_masks.detach().cpu().numpy().astype(np.float32)
            o_np = o_masks.detach().cpu().numpy().astype(np.float32)
            nn_np = not_none.detach().cpu().numpy().astype(np.int64)

            row_img: list[np.ndarray] = []
            row_s: list[np.ndarray] = []
            row_o: list[np.ndarray] = []

            for v in range(self.n_views_total):
                img_tile = img_np[v]
                s_tile = (np.clip(s_np[v], 0.0, 1.0) * 255.0).astype(np.uint8)
                o_tile = (np.clip(o_np[v], 0.0, 1.0) * 255.0).astype(np.uint8)
                s_tile = np.stack([s_tile, s_tile, s_tile], axis=-1)
                o_tile = np.stack([o_tile, o_tile, o_tile], axis=-1)

                # Visual hint: invalid view -> red top border.
                if int(nn_np[v]) == 0:
                    img_tile[:3, :, :] = np.array([255, 0, 0], dtype=np.uint8)
                    s_tile[:3, :, :] = np.array([255, 0, 0], dtype=np.uint8)
                    o_tile[:3, :, :] = np.array([255, 0, 0], dtype=np.uint8)
                else:
                    # Source/target split hint.
                    src_color = np.array([0, 128, 255], dtype=np.uint8)
                    tgt_color = np.array([0, 200, 0], dtype=np.uint8)
                    border = src_color if v < self.n_src else tgt_color
                    img_tile[:2, :, :] = border
                    s_tile[:2, :, :] = border
                    o_tile[:2, :, :] = border

                row_img.append(img_tile)
                row_s.append(s_tile)
                row_o.append(o_tile)

            grid = np.concatenate(
                [
                    np.concatenate(row_img, axis=1),
                    np.concatenate(row_s, axis=1),
                    np.concatenate(row_o, axis=1),
                ],
                axis=0,
            )

            # Include relation in filename as requested.
            out_name = f"{local_idx:05d}_{scene_id}_{rel_str}.png"
            out_path = out_dir / out_name
            Image.fromarray(grid).save(out_path)
            saved += 1

        print(
            f"[sanity_check] saved {saved} files to {out_dir} "
            f"(range: [{start_idx}, {end_idx}), n_views={self.n_views_total})"
        )
