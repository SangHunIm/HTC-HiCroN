import json
from pathlib import Path
from torch.utils.data.dataset import Dataset
from src.utils.hierarchy import Hierarchy


class ClassificationDataset(Dataset):
    """Base dataset that serves cached (tokenized) documents chunk by chunk.

    Large corpora are stored as multiple chunk files, and only one chunk is kept
    in memory at a time.
    """

    def __init__(self, cfg, stage='TRAIN', **kwargs) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage

        # Load the target-label list and the label <-> index maps.
        target_labels = Path(cfg.data.data_dir, cfg.data.target_labels).open().readlines()
        target_labels = [l.strip() for l in target_labels]
        self.label2idx = {label: idx for idx, label in enumerate(target_labels)}
        self.idx2label = {idx: label for label, idx in self.label2idx.items()}
        self.num_labels = len(self.label2idx)
        cache_name = f"{cfg.dataset_name}-{cfg.model.encoder.pretrained_model_name_or_path.split('/')[-1]}"
        self.cache_dir = Path(cfg.data.cache_dir, cache_name, stage)

        # Prepare the chunk file list (the first chunk is loaded immediately).
        self.remain_chunk_files = sorted(list(self.cache_dir.iterdir()), reverse=True)
        self.chunk_count = len(self.remain_chunk_files)

        current_chunk_files = self.remain_chunk_files.pop()
        if not self.cache_dir.exists():
            raise Exception(f"Cache of {cache_name} is not cached. Please caching it with caching.py")
        else:
            self.data = [json.loads(line) for line in current_chunk_files.open().readlines()]
        self.chunk_size = len(self.data)

        # Estimate the total dataset size (accounting for the last chunk's size).
        last_chunk_size = self.chunk_size
        if self.chunk_count > 1:
            with self.remain_chunk_files[0].open() as f:
                last_chunk_size = len(f.readlines())
        self.total_dataset_size = self.chunk_size * (self.chunk_count - 1) + last_chunk_size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        if idx >= self.__len__():
            raise IndexError
        return self._preprocess_sample(idx)

    def next_chunk(self):
        # Load the next chunk file (restart from the beginning when exhausted).
        # The DataLoader must be recreated after this call.
        if len(self.remain_chunk_files) == 0:
            self.remain_chunk_files = sorted(list(self.cache_dir.iterdir()), reverse=True)
        current_chunk_files = self.remain_chunk_files.pop()
        self.data = [json.loads(line) for line in current_chunk_files.open().readlines()]

    def _apply_label_list(self, sample: dict):
        sample['label_ids'] = [self.label2idx[l] for l in sample["labels"]]

    def _apply_source_preprocess(self, sample: dict):
        # Build token_type_ids / attention_mask for the encoder input.
        sample["token_type_ids"] = [0 for _ in sample["input_ids"]]
        sample["attention_mask"] = [1 for _ in sample["input_ids"]]

    def _apply_target_preprocess(self, sample: dict) -> None:
        pass

    def _preprocess_sample(self, idx: int):
        # Shallow-copy so the collator's key deletions don't corrupt the cached record.
        sample = dict(self.data[idx])
        self._apply_label_list(sample)
        self._apply_source_preprocess(sample)
        self._apply_target_preprocess(sample)
        return sample


class HTCDataset(ClassificationDataset):
    """Dataset for HiDEC: converts labels into sub-hierarchy sequence ingredients using the hierarchy."""

    def __init__(self, *args, hierarchy: Hierarchy = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.h = hierarchy
        self.label2idx = self.h.label2idx
        self.idx2label = self.h.idx2label
        self.num_labels = len(self.label2idx)

    def _apply_target_preprocess(self, sample: dict):
        # Training: build the sub-hierarchy from gold labels / inference: start from the root.
        if self.stage == 'TRAIN':
            render = self.h.render_for_dataset(sample["labels"], stage=self.stage)
        else:
            render = self.h.render_for_dataset([], stage=0)
        sample.update(render)


class HTCCurriculumNegDataset(HTCDataset):
    """Dataset for HiCroN's curriculum negative sampling (main paper, "Curriculum Negative Sampling").

    set_epoch updates the negative sampling ratio alpha_t (neg_sampling_ratio)
    following a piecewise-linear schedule — warmup (0->a), decay (a->0),
    warmup-decay (WaDe), or decay-warmup (DeWa) — and _apply_target_preprocess
    renders the negative-augmented sub-hierarchy with that ratio.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.stage == 'TRAIN':
            self.dynamic_neg_sampling = self.h.params.dynamic_neg_sampling
            self.neg_sampling_start = self.h.params.neg_sampling_start
            self.neg_sampling_end = self.h.params.neg_sampling_end
            # Initialized here so the ratio is defined even when set_epoch never runs
            # (dynamic_neg_sampling=False).
            self.neg_sampling_ratio = self.neg_sampling_start

    def set_epoch(self, epoch, max_epochs):
        """Computes the negative sampling ratio alpha_t for the current epoch progress.

        With a peak, uses a two-segment linear schedule [start -> peak_value -> end]
        (warmup-decay / decay-warmup); without a peak, a single linear segment
        [start -> end] (warmup or decay). See "Curriculum Scheduling" in the main paper.
        """
        if self.dynamic_neg_sampling and max_epochs > 0:
            progress = (epoch - 1) / max(1, max_epochs - 1)
            progress = max(0.0, min(1.0, progress))
            peak = self.h.params.get("neg_sampling_peak", None)
            if peak is not None:
                peak_value = self.h.params.neg_sampling_peak_value
                if progress <= peak:
                    t = progress / peak if peak > 0 else 1.0
                    self.neg_sampling_ratio = self.neg_sampling_start + (peak_value - self.neg_sampling_start) * t
                else:
                    t = (progress - peak) / (1.0 - peak) if peak < 1 else 1.0
                    self.neg_sampling_ratio = peak_value + (self.neg_sampling_end - peak_value) * t
            else:
                self.neg_sampling_ratio = self.neg_sampling_start + (self.neg_sampling_end - self.neg_sampling_start) * progress

    def _apply_target_preprocess(self, sample: dict):
        if self.stage == 'TRAIN':
            render = self.h.render_for_dataset(sample["labels"], stage=self.stage, neg_p=self.neg_sampling_ratio)
        else:
            render = self.h.render_for_dataset([], stage=0)
        sample.update(render)


# model.dataset_cls in the config -> dataset class
dataset_cls_dict = {
    "htc": HTCDataset,
    "htc-curriculum": HTCCurriculumNegDataset,
}


def get_dataset(dataset_cls):
    return dataset_cls_dict[dataset_cls]
