"""Components shared by the BERT and LLaMA backbones.

HiCroN's BERT (`model.py`) and LLaMA (`llama_hidec.py`) models share the same
sub-hierarchy decoding logic (child scoring, level expansion, inference loop)
and the same auxiliary heads (HBM bound, dual-space contrastive projections,
tree-distance bias). These used to be duplicated across the two files and are
now defined once here.

Paper concept <-> code mapping:
  - cross-path mask M^cp, Eq. (2)     : injected as tgt_mask from the data side (`hierarchy.py`)
  - tree-distance bias b_dist, Eq. (2): `TreeDistanceBias` (Graphormer spatial encoding)
  - HBM bound                         : `make_bound_head`
  - dual-space contrastive proj       : `make_proj_mlp` (for L_doc / L_intra, Eq. (4))
  - recursive hierarchy decoding      : `SubHierarchyDecodeMixin` (Suppl., "Inference:
                                        Recursive Hierarchy Decoding")
"""
import torch
from torch import nn

# Tree distances never exceed twice the maximum depth, so 128 is sufficient.
# 0 is padding/self (zero bias).
MAX_TREE_DISTANCE = 128


class TreeDistanceBias(nn.Module):
    """The learnable tree-distance bias b_dist of the cross-path mask, Eq. (2).

    Maps pairwise tree distances to learnable per-head scalar attention biases,
    following the spatial encoding of Graphormer (Ying et al., 2021). Defined as a
    single module so that the BERT decoder and the LLaMA attention mask share the
    same parameterization.

    Input   distance_matrix: [B, S, S] (long)
    Returns bias: [B, num_heads, S, S]
    """

    def __init__(self, num_heads, max_distance=MAX_TREE_DISTANCE):
        super().__init__()
        self.num_heads = num_heads
        self.max_distance = max_distance
        self.dist_embedding = nn.Embedding(max_distance, num_heads, padding_idx=0)

    def forward(self, distance_matrix):
        bias = self.dist_embedding(distance_matrix.clamp(0, self.max_distance - 1))
        return bias.permute(0, 3, 1, 2)


def make_bound_head(dim):
    """HBM bound prediction head: parent representation -> scalar. Zero-initialized output."""
    head = nn.Sequential(
        nn.Linear(dim, dim),
        nn.ReLU(),
        nn.Linear(dim, 1, bias=False),
    )
    nn.init.xavier_normal_(head[0].weight)
    nn.init.zeros_(head[0].bias)
    nn.init.zeros_(head[2].weight)
    return head


def make_proj_mlp(in_dim, proj_dim):
    """2-layer ReLU projection MLP for dual-space contrastive learning."""
    return nn.Sequential(
        nn.Linear(in_dim, in_dim),
        nn.ReLU(),
        nn.Linear(in_dim, proj_dim),
    )


class SubHierarchyDecodeMixin:
    """Sub-hierarchy decoding head logic shared by BERT/LLaMA.

    Concrete model classes must provide:
      - embeddings: ``label_embedding``, ``level_embedding``, ``embeddrop``, ``hierarchy_drop``
      - hierarchy/collator: ``h`` (Hierarchy), ``collator``
      - device buffers: ``ARANGE``, ``LONGTENSOR``, ``BOOLTENSOR``
      - variant flags (class attributes): ``uses_distance`` / ``uses_hbm`` / ``uses_align``
      - when HBM: ``bound_head``
    """

    # Variant flags — concrete classes flip these to True.
    uses_distance = False
    uses_hbm = False
    uses_align = False

    def create_hierarchy_embedding(self, tgt_input_ids, tgt_level_ids):
        # Decoder input query = label embedding + level embedding (+ dropout).
        embed = self.label_embedding(tgt_input_ids) + self.level_embedding(tgt_level_ids)
        return self.embeddrop(embed)

    def get_unit_logits(self, hierarchy_output, tgt_position, tgt_child_num, tgt_child):
        """Per-unit (parent) child-inclusion score (Suppl., "Training"):
        dot product of the parent representation u_v and the child label embedding e_c.
        Also returns the bound for HBM variants."""
        parent = hierarchy_output[tgt_position]
        interleaved = self.hierarchy_drop(parent.repeat_interleave(tgt_child_num, dim=0))
        child_embed = self.label_embedding(tgt_child)
        logits = (interleaved * child_embed).sum(dim=-1)
        bound = self.bound_head(parent) if self.uses_hbm else None
        return logits, bound

    def _expansion(self, batch, logits, threshold):
        """Expands one level of child-classification results into the node list for the next level.

        Handles both BCE (fixed threshold 0.5, sigmoid) and HBM (per-parent learned
        bound, raw logits).
        """
        tgt_input_ids = batch['tgt_input_ids']
        bs = tgt_input_ids.shape[0]
        tgt_position = batch['tgt_position']
        tgt_batch_idx = self.ARANGE[:bs].repeat_interleave(tgt_position.sum(1)).cpu().tolist()
        tgt_parent = tgt_input_ids[tgt_position].cpu().tolist()
        tgt_child_num_cpu = batch['tgt_child_num_cpu']
        child_chunks = batch['tgt_child'].split(tgt_child_num_cpu)
        logit_chunks = logits.split(tgt_child_num_cpu)
        expanded_nodes = batch['expanded_nodes']

        # HBM: per-parent bounds; otherwise the same scalar threshold for all parents.
        if self.uses_hbm:
            thresholds = threshold.squeeze(-1)
        else:
            thresholds = [threshold] * len(tgt_parent)

        for bid, parent, children, unit_logit, th in zip(
                tgt_batch_idx, tgt_parent, child_chunks, logit_chunks, thresholds):
            if self.uses_hbm:
                pred_mask = unit_logit > th
            else:
                pred_mask = unit_logit.sigmoid() > th
            child_idxs = children[pred_mask].cpu().tolist()
            child_nodes = [self.h.idx2nodes[idx] for idx in child_idxs]
            # If [END] is selected, terminate that parent's path (leaf confirmed).
            for i in range(len(child_nodes)):
                if child_nodes[i][0].is_equal(self.h.end):
                    child_nodes[i] = [n.end for n in self.h.idx2nodes[parent]]
            expanded_nodes[bid].extend(sum(child_nodes, []))

    def sub_hierarchy_expansion(self, batch, logits, level, result, threshold=0.5):
        """One step of recursive hierarchy decoding (Suppl., "Inference: Recursive Hierarchy Decoding").

        Rebuilds the input batch for the next decoding step from the expanded nodes.
        Returns True when there is nothing left to expand."""
        self._expansion(batch, logits, threshold)

        bs = batch['tgt_input_ids'].shape[0]
        expanded_nodes = batch['expanded_nodes']

        render_results = []
        result['pred_node_list'] = []
        result['pred_sh_node_list'] = []

        for i in range(bs):
            render, source = self.h.render_for_expansion(expanded_nodes[i], stage=level + 1)
            expanded_nodes[i] = source['label_nodes']
            render_results.append(render)
            result['pred_node_list'].append(render['pred_node_idxs'])
            result['pred_sh_node_list'].append([n.idx for n in source['sh_nodes']])

        for key in render_results[0].keys():
            batch[key] = []

        self.collator._collate_batch_h(batch, render_results)

        if len(batch['tgt_child']) == 0:
            return True

        self.collator._to_tensor_h(batch)
        for k, v in batch.items():
            if not isinstance(v, torch.Tensor):
                continue
            if v.dtype == torch.int64:
                batch[k] = v.type_as(self.LONGTENSOR)
            elif v.dtype == torch.bool:
                batch[k] = v.type_as(self.BOOLTENSOR)

        return False
