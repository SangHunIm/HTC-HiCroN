import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence as pad

INF = torch.inf


class BaseCriterion:
    """Base classification objective L_base = BCE over per-unit child-classification logits (Suppl., "Training")."""

    def __init__(self, params=None):
        self.params = params

    def __call__(self, output, batch):
        pred = output['logits']
        # During training, use per-unit (parent) child targets (tgt_golden);
        # otherwise, use multi-hot labels.
        if 'tgt_golden' in batch:
            target = batch['tgt_golden'].float()
        else:
            target = batch['multi_hot_labels'].float()
        loss = F.binary_cross_entropy_with_logits(pred, target)
        return {'loss': loss}


class HBMChildCriterion(BaseCriterion):
    """Base classification objective L_base = HBM (main paper, "Implementation Details").

    For each unit (parent), separates positive/negative child logits and computes
    a logsumexp (pairwise ranking) loss with learned per-unit bounds and a
    std-based bias. Designed to mitigate label imbalance in hierarchical
    classification.
    """

    def __init__(self, params=None):
        super().__init__(params)
        self.alpha = params.alpha    # weight of the std-based bias
        self.margin = params.margin  # margin threshold w.r.t. the bound

    def __call__(self, output, batch):
        sizes = batch['tgt_child_num_cpu']  # number of children per unit
        logits = output['logits']
        target = batch['tgt_golden']
        bound = output['bound']             # learned per-unit bound

        # Separate positive/negative logits with sign alignment: l_neg, -l_pos.
        logits = (1 - 2 * target) * logits
        logits_neg = logits.where(~target, -INF)   # negative logits
        logits_pos = logits.where(target, -INF)    # positive logits (sign-flipped)

        # --- Apply HBM to negative logits ---
        logits_neg_padded = pad(logits_neg.split(sizes), True, -INF)
        zero_like_padded = torch.zeros_like(logits_neg_padded)
        logits_neg_margin_mask = (2 * (logits_neg_padded - bound)).sigmoid() > self.margin
        neg_mask = logits_neg_padded != -INF
        neg_mask_sum = neg_mask.sum(-1)
        logits_neg_zeropad = logits_neg_padded.where(neg_mask, zero_like_padded)
        logits_neg_mean = logits_neg_zeropad.sum(-1) / neg_mask_sum
        logits_neg_zeropad = logits_neg_zeropad - logits_neg_mean.unsqueeze(-1)
        logits_neg_zeropad = logits_neg_zeropad.where(neg_mask, zero_like_padded)
        logits_neg_var = logits_neg_zeropad.square().sum(-1) / (neg_mask_sum - 1).clamp_min(1.0)
        logits_neg_std = logits_neg_var.unsqueeze(-1).nan_to_num(0.0).sqrt()

        logits_neg = logits_neg_padded.where(logits_neg_margin_mask, -INF) - bound
        logits_neg = logits_neg + logits_neg_std.detach() * self.alpha  # l_neg - t + b_neg

        # --- Apply HBM to positive logits ---
        logits_pos_padded = pad(logits_pos.split(sizes), True, -INF)
        logits_pos_margin_mask = (2 * (logits_pos_padded + bound)).sigmoid() > self.margin
        pos_mask = logits_pos_padded != -INF
        pos_mask_sum = pos_mask.sum(-1)
        logits_pos_zeropad = logits_pos_padded.where(pos_mask, zero_like_padded)
        logits_pos_mean = logits_pos_zeropad.sum(-1) / pos_mask_sum
        logits_pos_zeropad = logits_pos_zeropad - logits_pos_mean.unsqueeze(-1)
        logits_pos_zeropad = logits_pos_zeropad.where(pos_mask, zero_like_padded)
        logits_pos_var = logits_pos_zeropad.square().sum(-1) / (pos_mask_sum - 1).clamp_min(1.0)
        logits_pos_std = logits_pos_var.unsqueeze(-1).nan_to_num(0.0).sqrt()

        logits_pos = logits_pos_padded.where(logits_pos_margin_mask, -INF) + bound
        logits_pos = logits_pos + logits_pos_std.detach() * self.alpha  # -l_pos + t + b_pos

        # logsumexp-based loss (append a zero logit as the "select nothing" option).
        zeros = zero_like_padded[:, :1]
        logits_neg = torch.cat([logits_neg, zeros], dim=-1)
        logits_pos = torch.cat([logits_pos, zeros], dim=-1)
        neg_loss = torch.logsumexp(logits_neg, dim=-1)
        pos_loss = torch.logsumexp(logits_pos, dim=-1)
        loss = (neg_loss + pos_loss).mean()
        return {'loss': loss}


# ---------------------------------------------------------------------------
# Dual-space Structural Contrastive Learning (HiCroN)
# Main paper, "Dual-space Structural Contrastive Learning", Eq. (4)-(5).
# ---------------------------------------------------------------------------

def _supcon(anchor, pos_embeds, neg_embeds, tau):
    """The supervised contrastive objective L_SupCon of Eq. (4), computed in embedding space.

    loss = logsumexp([sim_pos, sim_neg]) - mean(sim_pos)
         = -1/|P| * sum_{v in P} log( e^{s(a,v)/tau} / sum_{u in P u N} e^{s(a,u)/tau} )
    with s(a, x) = cosine similarity of the projected embeddings. Each positive is
    treated independently so that every positive node is pulled toward the anchor.

    anchor: [D], pos_embeds: [n_pos, D], neg_embeds: [n_neg, D]
    """
    a = F.normalize(anchor.unsqueeze(0), dim=-1)  # [1, D]
    p = F.normalize(pos_embeds, dim=-1)           # [n_pos, D]
    n = F.normalize(neg_embeds, dim=-1)           # [n_neg, D]
    sim_pos = (a * p).sum(-1) / tau               # [n_pos]
    sim_neg = (a * n).sum(-1) / tau               # [n_neg]
    sim_all = torch.cat([sim_pos, sim_neg])
    return torch.logsumexp(sim_all, dim=0) - sim_pos.mean()


def _dual_space_contrastive_loss(output, batch, tau, lambda_doc, lambda_intra):
    """Computes the structural contrastive losses in the two spaces (Eq. (4) instantiations).

    L_doc  ("Document-hierarchy Alignment"): document representation h^d (CLS/EOS)
        <-> pre-decoder label embeddings e_v
    L_intra("Intra-hierarchy Alignment")   : root decoder output u_root
        <-> path decoder outputs u_v

    Positive set P = V^d \\ {root}; negative set N = augmented \\ gold nodes.
    For each document, positive path nodes are pulled toward the anchor and
    negative path nodes are pushed away.
    Returns: (weighted L_doc, weighted L_intra) or (None, None)
    """
    if 'cls_embed' not in output:
        return None, None

    def _zero_align_loss(output):
        # Return a zero loss that keeps the projection layers in the graph even for
        # batches without negatives (DDP-safe).
        return (output['cls_embed'].sum() + output['sub_hier_embed'].sum() + output['hier_output'].sum()) * 0.0

    if 'tgt_is_positive' not in batch:
        zero = _zero_align_loss(output)
        return zero, zero

    non_pad = batch['tgt_input_ids'] != 0   # [B, L]
    is_pos = batch['tgt_is_positive']        # [B, L]

    # Position 0 = root -> anchor of the intra-hierarchy alignment, so exclude it from the keys.
    non_pad_no_root = non_pad.clone()
    non_pad_no_root[:, 0] = False

    loss_doc_list, loss_intra_list = [], []

    for b in range(output['cls_embed'].size(0)):
        pos_mask = is_pos[b] & non_pad_no_root[b]  # positive path nodes (root excluded)
        neg_mask = ~is_pos[b] & non_pad[b]          # negative path nodes

        if not pos_mask.any() or not neg_mask.any():
            continue

        loss_doc_list.append(_supcon(
            output['cls_embed'][b],
            output['sub_hier_embed'][b][pos_mask],
            output['sub_hier_embed'][b][neg_mask],
            tau,
        ))
        loss_intra_list.append(_supcon(
            output['hier_output'][b, 0, :],
            output['hier_output'][b][pos_mask],
            output['hier_output'][b][neg_mask],
            tau,
        ))

    if not loss_doc_list:
        zero = _zero_align_loss(output)
        return zero, zero

    return (
        lambda_doc * torch.stack(loss_doc_list).mean(),
        lambda_intra * torch.stack(loss_intra_list).mean(),
    )


class _DualSpaceInitMixin:
    """Shared mixin that initializes the contrastive hyperparameters (tau, lambda_doc, lambda_intra).

    Also accepts the older config keys lambda_pre / lambda_post (pre -> doc, post -> intra).
    """

    @staticmethod
    def _read_param(params, new_key, old_key, default):
        if params is None:
            return default
        val = getattr(params, new_key, None)
        if val is None:
            val = getattr(params, old_key, None)
        return default if val is None else val

    def _init_align_params(self, params):
        self.tau = getattr(params, 'tau', 0.07) if params else 0.07
        self.lambda_doc = self._read_param(params, 'lambda_doc', 'lambda_pre', 0.1)
        self.lambda_intra = self._read_param(params, 'lambda_intra', 'lambda_post', 0.1)


class BCEDualSpaceCriterion(_DualSpaceInitMixin, BaseCriterion):
    """Total objective of Eq. (5) with L_base = BCE (HiCroN, BCE variant)."""

    def __init__(self, params=None):
        BaseCriterion.__init__(self, params)
        self._init_align_params(params)

    def __call__(self, output, batch):
        result = BaseCriterion.__call__(self, output, batch)
        loss_pre, loss_post = _dual_space_contrastive_loss(
            output, batch, self.tau, self.lambda_doc, self.lambda_intra
        )
        if loss_pre is not None:
            result['loss'] = result['loss'] + loss_pre + loss_post
        return result


class HBMDualSpaceCriterion(_DualSpaceInitMixin, HBMChildCriterion):
    """Total objective of Eq. (5) with L_base = HBM (HiCroN, HBM variant — the paper's main objective)."""

    def __init__(self, params=None):
        HBMChildCriterion.__init__(self, params)
        self._init_align_params(params)

    def __call__(self, output, batch):
        result = HBMChildCriterion.__call__(self, output, batch)
        loss_pre, loss_post = _dual_space_contrastive_loss(
            output, batch, self.tau, self.lambda_doc, self.lambda_intra
        )
        if loss_pre is not None:
            result['loss'] = result['loss'] + loss_pre + loss_post
        return result


# criterion.cls in the config -> loss class
criterion_cls_dict = {
    "bce": BaseCriterion,
    "hbm": HBMChildCriterion,
    "bce-dual-space": BCEDualSpaceCriterion,
    "hbm-dual-space": HBMDualSpaceCriterion,
}


def get_criterion(cfg):
    """Creates the loss object per config, applying dataset-specific HBM adjustments."""
    criterion_cfg = cfg.model.criterion
    params = None
    if hasattr(criterion_cfg, 'params'):
        params = criterion_cfg.params
        if 'hbm' in criterion_cfg.cls:
            # EURLEX57K has a severe target/non-target imbalance, so use a smaller margin.
            if cfg.data.dataset == 'eurlex':
                params.margin = 0.01

    criterion = criterion_cls_dict[criterion_cfg.cls]
    criterion = criterion(params=params)
    return criterion
