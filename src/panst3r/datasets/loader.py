"""
Instead from must3r.engine.train import build_dataset,
    implement our owns.
"""
import math
import torch
from torch.utils.data import (
    DataLoader,
    DistributedSampler,
    WeightedRandomSampler,
    default_collate,
)

from panst3r.datasets.concat_alternate import (
    AlternatingBatchSampler,
    ConcatAlternateDataset,
)


def collate_skip_none(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return None
    return default_collate(batch)


def get_data_loader(args,
                    dataset,
                    rank=0,
                    world_size=1,
                    pin_memory=True,
                    test=False,
                    test_bs=1) -> DataLoader:

    if isinstance(dataset, ConcatAlternateDataset):
        base_bs = args.batch_size if not test else test_bs
        n_views = [int(getattr(d, "n_views_total", 1)) for d in dataset.datasets]

        # Mixed-batch path: when every child emits the same view count, samples
        # from all children stack via default_collate, so we can drop the
        # alternating batch sampler and draw a single random batch with
        # ratio-weighted per-sample probabilities. This kills the per-batch
        # dataset-of-origin homogeneity that lets the model learn a view-count
        # shortcut.
        if not test and len(set(n_views)) == 1 and len(dataset.datasets) > 1:
            ratios = [int(r) for r in dataset.ratios]
            weights = []
            for child, r in zip(dataset.datasets, ratios):
                w = float(r) / max(1, len(child))
                weights.extend([w] * len(child))
            g = torch.Generator()
            g.manual_seed(int(getattr(args, "seed", 0)) + rank * 9973)
            sampler = WeightedRandomSampler(
                weights=weights,
                num_samples=len(dataset) // max(1, world_size),
                replacement=True,
                generator=g,
            )
            print(
                f"[loader] mixed-batch path: n_views={n_views[0]} ratios={ratios} "
                f"per-child sizes={[len(d) for d in dataset.datasets]}"
            )
            return DataLoader(
                dataset,
                batch_size=base_bs,
                sampler=sampler,
                num_workers=args.num_workers,
                pin_memory=pin_memory,
                drop_last=True,
                collate_fn=collate_skip_none,
            )

        max_nv = max(n_views) if n_views else 1
        per_child_bs = [max(1, base_bs * max_nv // nv) for nv in n_views]

        bsampler = AlternatingBatchSampler(
            child_lengths=[len(d) for d in dataset.datasets],
            child_offsets=dataset.child_offsets,
            ratios=dataset.ratios,
            per_child_batch_sizes=per_child_bs,
            num_replicas=max(1, world_size),
            rank=rank,
            shuffle=(not test),
            seed=int(getattr(args, "seed", 0)),
            drop_last=(not test),
        )
        dataloader = DataLoader(
            dataset,
            batch_sampler=bsampler,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_skip_none,
        )
        return dataloader

    ds_len = len(dataset)
    # If dataset is smaller than batch_size (or too small per-rank), using
    # DistributedSampler(drop_last=True) can yield 0 samples / 0 batches.
    # Keep drop_last=True only when we have enough samples to form full batches.
    per_rank_len = int(math.ceil(ds_len / max(1, world_size)))
    want_drop_last = (not test) and (per_rank_len >= args.batch_size)

    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=(not test),
        drop_last=want_drop_last,
    )

    train_bs = min(args.batch_size, max(1, per_rank_len))
    dataloader = DataLoader(dataset,
                            batch_size=train_bs if not test else test_bs,
                            num_workers=args.num_workers,
                            pin_memory=pin_memory,
                            sampler=sampler,
                            drop_last=False,
                            collate_fn=collate_skip_none)
    if len(dataloader) == 0:
        import pdb; pdb.set_trace()
    return dataloader