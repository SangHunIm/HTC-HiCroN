import torch
from collections import defaultdict
from src.utils.utils import multi_hot


class DataCollator:
    """Base collator: pads text inputs to the batch max length and builds multi-hot labels."""

    def __init__(self, num_labels: int = 0):
        self.num_labels = num_labels
        self.key2type = {
            "input_ids": torch.long,
            "token_type_ids": torch.long,
            "attention_mask": torch.long,
        }

    def _apply_labels(self, batch, features) -> None:
        # Collect label indices and build the multi-hot label tensor.
        for feature in features:
            batch['label_ids'].append(feature['label_ids'])
            del feature['label_ids']
        batch['multi_hot_labels'] = multi_hot(batch['label_ids'], self.num_labels)

    def _truncate(self, data, max_len, pad):
        # Pad/truncate a 1D sequence to max_len.
        return (data + [pad] * max_len)[:max_len]

    def _mask_truncate(self, data, max_len, pad):
        # Pad/truncate a 2D mask to (max_len, max_len).
        for i in range(max_len):
            try:
                data[i] += [pad] * max_len
                data[i] = data[i][:max_len]
            except IndexError:
                data.append([pad] * max_len)
        return data

    def _collate_batch(self, batch, features) -> None:
        input_max_len = 0
        for feature in features:
            input_max_len = max(input_max_len, len(feature["input_ids"]))
        batch['input_max_len'] = input_max_len
        for feature in features:
            self._feature_to_batch(batch, feature)

    def _feature_to_batch(self, batch, feature) -> None:
        mlen = batch['input_max_len']
        batch['input_ids'].append(self._truncate(feature['input_ids'], mlen, 0))
        batch['token_type_ids'].append(self._truncate(feature['token_type_ids'], mlen, 0))
        batch['attention_mask'].append(self._truncate(feature['attention_mask'], mlen, False))
        del feature['input_ids']
        del feature['token_type_ids']
        del feature['attention_mask']

    def _to_tensor(self, batch) -> None:
        for k, v in self.key2type.items():
            if not isinstance(batch[k], torch.Tensor):
                batch[k] = torch.Tensor(batch[k])
            batch[k] = batch[k].to(v)

    def __call__(self, features: list) -> dict:
        batch = defaultdict(list)
        self._apply_labels(batch, features)
        self._collate_batch(batch, features)
        self._to_tensor(batch)
        return dict(batch)


class HiDECDataCollator(DataCollator):
    """Collator for HiDEC/HiCroN: batches sub-hierarchy sequence tensors (tgt_*) in addition to text inputs.

    Also pads tgt_mask (2D), distance_matrix (2D), and tgt_is_positive (for
    contrastive learning).
    """

    def __init__(self, num_labels: int = 0):
        super().__init__(num_labels)
        self.key2type_h = {
            "tgt_input_ids": torch.long,
            "tgt_level_ids": torch.long,
            "tgt_position": torch.bool,
            "tgt_mask": torch.bool,
            "tgt_child": torch.long,
            "tgt_child_num": torch.long,
            "tgt_golden": torch.bool,
        }

    def _pad_2d(self, matrix, max_len, pad_val=0):
        # Pad/truncate a square 2D matrix (e.g., distance matrix) to max_len.
        s = matrix.shape[0]
        if s >= max_len:
            return matrix[:max_len, :max_len]
        padded = torch.full((max_len, max_len), pad_val, dtype=matrix.dtype)
        padded[:s, :s] = matrix
        return padded

    def _apply_labels(self, batch, features):
        super()._apply_labels(batch, features)
        # During training, concatenate the per-unit child targets (tgt_golden).
        if 'tgt_golden' in features[0]:
            for feature in features:
                batch['tgt_golden'] += feature['tgt_golden']
                del feature['tgt_golden']

    def _collate_batch_h(self, batch, features):
        tgt_max_len = 0
        for feature in features:
            tgt_max_len = max(tgt_max_len, len(feature["tgt_input_ids"]))
        batch['tgt_max_len'] = tgt_max_len
        for feature in features:
            self._feature_to_batch_h(batch, feature)

    def _collate_batch(self, batch, features):
        super()._collate_batch(batch, features)
        self._collate_batch_h(batch, features)

    def _feature_to_batch_h(self, batch, feature):
        mlen = batch['tgt_max_len']
        batch['tgt_input_ids'].append(self._truncate(feature['tgt_input_ids'], mlen, 0))
        batch['tgt_level_ids'].append(self._truncate(feature['tgt_level_ids'], mlen, 0))
        batch['tgt_position'].append(self._truncate(feature['tgt_position'], mlen, False))
        batch['tgt_mask'].append(self._mask_truncate(feature['tgt_mask'], mlen, False))
        batch['tgt_child'] += feature['tgt_child']
        batch['tgt_child_num'] += feature['tgt_child_num']

        # Tree-distance matrix (input to the distance bias).
        dist_mat = feature.get('distance_matrix')
        if dist_mat is not None:
            if 'distance_matrix' not in self.key2type_h:
                self.key2type_h['distance_matrix'] = torch.long
            mlen = batch['tgt_max_len']
            batch['distance_matrix'].append(self._pad_2d(dist_mat, mlen, 0))
            if 'distance_matrix' in feature:
                del feature['distance_matrix']

        # Positive flags for contrastive learning.
        if 'tgt_is_positive' in feature:
            batch['tgt_is_positive'].append(
                self._truncate(feature['tgt_is_positive'], mlen, False)
            )
            del feature['tgt_is_positive']

        del feature['tgt_input_ids']
        del feature['tgt_level_ids']
        del feature['tgt_position']
        del feature['tgt_mask']
        del feature['tgt_child']
        del feature['tgt_child_num']

    def _to_tensor_h(self, batch):
        if 'distance_matrix' in batch and len(batch['distance_matrix']) > 0:
            if not isinstance(batch['distance_matrix'], torch.Tensor):
                batch['distance_matrix'] = torch.stack(batch['distance_matrix'])

        if 'tgt_is_positive' in batch and len(batch['tgt_is_positive']) > 0:
            if not isinstance(batch['tgt_is_positive'], torch.Tensor):
                batch['tgt_is_positive'] = torch.tensor(batch['tgt_is_positive'], dtype=torch.bool)

        # tgt_child_num is kept as a CPU list separately for split operations.
        batch['tgt_child_num_cpu'] = batch['tgt_child_num']
        for k, v in self.key2type_h.items():
            if not isinstance(batch[k], torch.Tensor):
                batch[k] = torch.Tensor(batch[k])
            batch[k] = batch[k].to(v)

    def _to_tensor(self, batch):
        super()._to_tensor(batch)
        self._to_tensor_h(batch)

    def __call__(self, features: list) -> dict:
        batch = defaultdict(list)
        self._apply_labels(batch, features)
        self._collate_batch(batch, features)
        self._to_tensor(batch)
        return dict(batch)


class LlamaHiDECDataCollator(HiDECDataCollator):
    """Collator for LLaMA-based models (no token_type_ids)."""

    def __init__(self, num_labels: int = 0):
        super().__init__(num_labels)
        # LLaMA does not use token_type_ids.
        self.key2type = {
            "input_ids": torch.long,
            "attention_mask": torch.long,
        }

    def _feature_to_batch(self, batch, feature):
        mlen = batch['input_max_len']
        batch['input_ids'].append(self._truncate(feature['input_ids'], mlen, 0))
        batch['attention_mask'].append(self._truncate(feature['attention_mask'], mlen, False))
        for key in ('input_ids', 'attention_mask', 'token_type_ids'):
            if key in feature:
                del feature[key]


# model.collator_cls in the config -> collator class
collator_cls_dict = {
    "hidec": HiDECDataCollator,
    "llama-hidec": LlamaHiDECDataCollator,
}


def get_collator(collator_cls, num_labels):
    return collator_cls_dict[collator_cls](num_labels)
