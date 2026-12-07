from functools import partial

import torch
from torchmetrics.classification import MultilabelConfusionMatrix
from torchmetrics.functional.classification.precision_recall import _precision_recall_reduce
from torchmetrics.functional.classification.f_beta import _fbeta_reduce

# Helpers computing micro precision/recall/F1 from confusion-matrix counts (tp/fp/tn/fn).
_compute_micro_precision = partial(_precision_recall_reduce, "precision", average="micro")
_compute_micro_recall = partial(_precision_recall_reduce, "recall", average="micro")
_compute_micro_f1 = partial(_fbeta_reduce, beta=1.0, average="micro")


def compute_macro_f1(tp, fp, tn, fn):
    # Per-label F1 averaged over labels (macro).
    eps = 1e-12
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    macro_f1 = 2 * (precision * recall) / (precision + recall + eps)
    return macro_f1.mean()


def compute_micro_f1(tp, fp, tn, fn):
    # Single F1 from globally summed tp/fp/fn (micro).
    eps = 1e-12
    precision = tp.sum() / (tp.sum() + fp.sum() + eps)
    recall = tp.sum() / (tp.sum() + fn.sum() + eps)
    micro_f1 = 2 * (precision * recall) / (precision + recall + eps)
    return micro_f1.mean()


class EvaluationConfusionMatrix:
    """Accumulates a confusion matrix to compute Micro/Macro-F1, precision/recall, and per-level F1
    (main paper, "Datasets and Evaluation Metrics"; P/R are reported in Table 6).

    Note: predictions of HiDEC/HiCroN are path-complete by construction, so the
    standard F1 scores coincide with the hierarchy-aware F1 scores reported in
    the paper. Provides get_data/set_data so that per-GPU accumulators can be
    summed via all_reduce in distributed training. For EURLEX57K, also reports
    F1 over the frequent/few-shot/zero-shot buckets.
    """

    def __init__(self, dataset_name, target_metric_mask):
        self.dataset_name = dataset_name
        self.target_metric_mask = target_metric_mask
        self.label_nums = target_metric_mask.sum(-1).tolist()
        self.num_target_labels = self.label_nums[-1]
        self.num_nodes = target_metric_mask.shape[-1]
        self._confmat = MultilabelConfusionMatrix(num_labels=self.num_nodes)
        self._device_checked = False
        self.reset()

    def _check_device(self, device):
        self._confmat = self._confmat.to(device)
        self._device_checked = True

    def reset(self):
        # Reset accumulated state.
        self._confmat.reset()

    def update(self, pred, target) -> None:
        """Updates the confusion matrix with a batch of predictions/targets."""
        if not self._device_checked:
            self._check_device(target.device)
        if pred.device != target.device:
            pred = pred.to(target.device)

        bs, ps = pred.shape
        # Expand the target-label subspace to the full node space when needed.
        if ps != self.num_nodes:
            pred_extended = torch.zeros(bs, self.num_nodes, device=pred.device).bool()
            pred_extended[:, self.target_metric_mask[-1]] = pred.bool()
            pred = pred_extended
        if target.shape[-1] != self.num_nodes:
            target_extended = torch.zeros(bs, self.num_nodes, device=target.device).bool()
            target_extended[:, self.target_metric_mask[-1]] = target.bool()
            target = target_extended

        self._confmat.update(pred, target)

    def get_data(self):
        # Accumulated state for distributed summation (all_reduce).
        return {'confmat': self._confmat.confmat}

    def set_data(self, datas):
        # Restore the (summed) accumulated state.
        self._confmat.confmat = datas['confmat']

    def compute(self):
        """Computes the final metric dict from the accumulated confusion matrix."""
        target_mask = self.target_metric_mask[-1]
        # Rearrange the confusion matrix into tp, fp, tn, fn.
        final_state = self._confmat.confmat.view(-1, 4).transpose(1, 0)[(3, 1, 0, 2), :].double()
        tp, fp, tn, fn = final_state[:, target_mask]
        micro_precision = _compute_micro_precision(tp, fp, tn, fn)
        micro_recall = _compute_micro_recall(tp, fp, tn, fn)
        micro_f1 = compute_micro_f1(tp, fp, tn, fn)
        macro_f1 = compute_macro_f1(tp, fp, tn, fn)

        result = {
            'precision': micro_precision,
            'recall': micro_recall,
            'micro_f1': micro_f1,
            'macro_f1': macro_f1
        }

        # Per-level Micro/Macro-F1
        micro_f1s = []
        macro_f1s = []
        for level_mask in self.target_metric_mask[:-1]:
            micro_f1s.append(compute_micro_f1(*final_state[:, level_mask]))
            macro_f1s.append(compute_macro_f1(*final_state[:, level_mask]))

        if self.dataset_name == 'eurlex':
            # EURLEX57K: the last 3 rows are the frequent/few-shot/zero-shot buckets.
            for level, f1_score in enumerate(micro_f1s[:-3]):
                result[f'level{level+1}_micro_f1'] = f1_score
            for level, f1_score in enumerate(macro_f1s[:-3]):
                result[f'level{level+1}_macro_f1'] = f1_score
            result['frequent_micro_f1'] = micro_f1s[-3]
            result['fewshot_micro_f1'] = micro_f1s[-2]
            result['zeroshot_micro_f1'] = micro_f1s[-1]
            result['frequent_macro_f1'] = macro_f1s[-3]
            result['fewshot_macro_f1'] = macro_f1s[-2]
            result['zeroshot_macro_f1'] = macro_f1s[-1]
        else:
            for level, f1_score in enumerate(micro_f1s):
                result[f'level{level+1}_micro_f1'] = f1_score
            for level, f1_score in enumerate(macro_f1s):
                result[f'level{level+1}_macro_f1'] = f1_score

        return result
