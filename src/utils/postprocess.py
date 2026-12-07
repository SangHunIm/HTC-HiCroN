import torch
from src.utils.utils import multi_hot


class Postprocess:
    """Base postprocessor that reorders model outputs (logits/pred) to match the evaluation label order.

    Aligns the dataset target-label indices with the hierarchy label indices when
    they differ.
    """

    def __init__(self, cfg, hierarchy) -> None:
        self.h = hierarchy
        self.num_labels = cfg.num_labels
        idx2label = {idx: label for idx, label in enumerate(hierarchy.target_labels)}
        # Mapping used to reorder target-label indices -> hierarchy label indices.
        self.label_extend_ids = torch.arange(len(idx2label)).apply_(
            lambda x: hierarchy.label2idx[idx2label[x]]
        ).sort()[1]
        self.check_device = False
        # No rearrangement needed when the orders already match.
        self.need_rearange = not torch.all(self.label_extend_ids == torch.arange(len(idx2label))).item()

    def __call__(self, batch, output):
        if self.need_rearange:
            device = output['pred_labels'].device
            if not self.check_device:
                self.label_extend_ids = self.label_extend_ids.to(device)
                self.check_device = True
            output['pred_labels'] = output['pred_labels'].index_select(1, self.label_extend_ids)
            output['logits'] = output['logits'].index_select(1, self.label_extend_ids)
            batch['multi_hot_labels'] = batch['multi_hot_labels'].index_select(1, self.label_extend_ids)
        return output


class HiDECPostprocess(Postprocess):
    """Postprocessor for HiDEC/HiCroN: converts predicted node index lists into multi-hot predictions
    (the predicted label set of Suppl., "Inference: Recursive Hierarchy Decoding")."""

    def __call__(self, batch, output):
        if 'pred_node_list' in output:
            output['pred_labels'] = multi_hot(output['pred_node_list'], self.num_labels)
        return output


# postprocess.cls in the config -> postprocessor class
postprocess_cls_dict = {
    "baseline": Postprocess,
    "hidec": HiDECPostprocess,
}


def get_postprocess(cfg, hierarchy):
    return postprocess_cls_dict[cfg.model.postprocess.cls](cfg, hierarchy)
