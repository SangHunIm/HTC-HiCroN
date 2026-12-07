"""HiCroN/HiDEC models (BERT encoder-decoder backbone).

The document is encoded by a text encoder and a Transformer decoder
autoregressively expands the document-specific sub-hierarchy
(parent -> child classification). A single ``HiDEC`` base defines ``forward`` /
``inference`` once, and variants differ only by class flags (``uses_distance``
/ ``uses_hbm`` / ``uses_align``). The shared decoding head lives in
``src.model.common.SubHierarchyDecodeMixin``.

Paper (HiCroN) <-> code variant mapping (encoder-decoder backbone):
    HiDEC                            = ancestral mask (Eq. (1)), BCE       (baseline)
    HiDEC_HBM                        = + HBM objective
    HiCroN_NoCL           = + cross-path mask & tree-distance bias (Eq. (2))
                                       + curriculum NS w/ PPM               (Table 4 ablations)
    HiCroN_BCE         = HiCroN with L_base = BCE  (Eq. (4)-(5))
    HiCroN     = full HiCroN               <- the paper's main model
"""
import torch
from torch import nn
from transformers import AutoTokenizer

from src.model.encoder import get_encoder
from src.model.decoder import get_decoder
from src.model.common import SubHierarchyDecodeMixin, make_bound_head, make_proj_mlp
from src.model.llama_hidec import (
    HiDECLlama_HBM,
    HiCroN_LLaMA,
)


class HiDEC(SubHierarchyDecodeMixin, nn.Module):
    """Hierarchical text classification via sub-hierarchy sequence generation (BERT encoder-decoder).

    The self-attention ``tgt_mask`` is injected from the data (Hierarchy) side —
    the ancestral mask for HiDEC and the cross-path mask for HiCroN.

    Variants differ only by class flags (see the subclasses below):
      - ``uses_distance``: cross-path tree-distance bias (requires ``TreeDistanceDecoder``)
      - ``uses_hbm``      : HBM bound head + bound-based inference threshold
      - ``uses_align``    : projection outputs for dual-space contrastive learning
    """

    def __init__(self, cfg, hierarchy):
        super().__init__()
        self.encoder = get_encoder(cfg.model.encoder)
        # Only the classification head is used, so drop the encoder's pooler/MLM head.
        if hasattr(self.encoder, "pooler"):
            self.encoder.pooler = None
        if hasattr(self.encoder, "cls"):
            self.encoder.cls = None
        self.decoder = get_decoder(cfg.model.decoder)
        self.h = hierarchy

        self.hidden_dim = self.decoder.d_model
        self.label_hidden_dim = self.encoder.config.hidden_size
        self.num_labels = self.h.props['label']
        self.max_depth = self.h.props['depth']

        self.embeddrop = nn.Dropout(p=0.1)
        self.hierarchy_drop = nn.Dropout(p=0.1)

        # Label embeddings: serve both as decoder inputs and as the label
        # representations for child-classification scores.
        self.label_embedding = nn.Embedding(
            self.h.props['label'], self.label_hidden_dim,
            padding_idx=self.h.props['pad_idx'],
        )
        # Level (depth) embeddings: added to the label embeddings to encode depth.
        self.level_embedding = nn.Embedding(
            self.max_depth + 1, self.label_hidden_dim,
            padding_idx=self.h.props['pad_idx'],
        )
        nn.init.normal_(self.label_embedding.weight, mean=0,
                        std=self.label_hidden_dim ** -0.5)
        nn.init.normal_(self.level_embedding.weight, mean=0,
                        std=self.label_hidden_dim ** -0.5)

        # Optional: initialize label embeddings from the mean of the encoder's
        # word embeddings over each label's description.
        if getattr(cfg.model, 'init_label_embed', False):
            self._init_label_embedding(cfg)

        # Device-alignment buffers (used for tensor dtype/device casts during inference).
        self.register_buffer("LONGTENSOR", torch.LongTensor([0]))
        self.register_buffer("BOOLTENSOR", torch.BoolTensor([False]))
        self.register_buffer("ARANGE", torch.arange(256))

        self.collator = None

        # Variant-specific auxiliary heads.
        if self.uses_hbm:
            self.bound_head = make_bound_head(self.hidden_dim)
        if self.uses_align:
            proj_dim = getattr(cfg.model, 'proj_dim', 256)
            # Document-hierarchy alignment: text <-> label (different spaces -> separate MLPs)
            self.text_proj = make_proj_mlp(self.label_hidden_dim, proj_dim)
            self.label_proj = make_proj_mlp(self.label_hidden_dim, proj_dim)
            # Intra-hierarchy alignment: root <-> path (same decoder space -> shared MLP)
            self.hier_proj = make_proj_mlp(self.hidden_dim, proj_dim)

    def _init_label_embedding(self, cfg):
        """Initializes each label embedding as the mean word embedding of its tokenized description.

        Optional; not used in the paper's encoder-decoder experiments (the
        decoder-only counterpart is described in Suppl., "Label embedding
        initialization")."""
        model_name = cfg.model.encoder.pretrained_model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        embed_tokens = self.encoder.embeddings.word_embeddings

        with torch.no_grad():
            for idx, nodes in self.h.idx2nodes.items():
                desc = nodes[0].desc
                tokens = tokenizer(desc, add_special_tokens=False, return_tensors="pt")
                token_ids = tokens["input_ids"].to(embed_tokens.weight.device)
                token_embeds = embed_tokens(token_ids)
                self.label_embedding.weight[idx] = token_embeds.mean(dim=1).squeeze(0)

            # Special tokens ([PAD], (, ), [END]) keep random init ([PAD] stays zero).
            for name, idx in self.h.label2idx.items():
                if idx < 4:  # [PAD]=0, (=1, )=2, [END]=3
                    if idx == 0:
                        self.label_embedding.weight[idx].zero_()
                    else:
                        nn.init.normal_(self.label_embedding.weight[idx], mean=0,
                                        std=self.label_hidden_dim ** -0.5)

    def encode(self, input_ids, attention_mask):
        # Encode document tokens into memory representations with the text encoder.
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0]

    def decode(self, sequence_output, sub_hierarchy_embed, tgt_input_ids,
               tgt_mask, text_attention_mask, distance_matrix=None):
        # Contextualize sub-hierarchy tokens with the decoder (cross-attending to
        # the document memory). Distance-bias variants pass distance_matrix through.
        extra = {'distance_matrix': distance_matrix} if self.uses_distance else {}
        hs = self.decoder(
            sub_hierarchy_embed,
            sequence_output,
            tgt_key_padding_mask=tgt_input_ids == 0,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=~(text_attention_mask.bool()),
            **extra,
        )
        return hs[-1]

    def _decode_batch(self, sequence_output, batch):
        sub_hierarchy_embed = self.create_hierarchy_embedding(
            batch['tgt_input_ids'], batch['tgt_level_ids']
        )
        hierarchy_output = self.decode(
            sequence_output,
            sub_hierarchy_embed,
            batch['tgt_input_ids'],
            batch['tgt_mask'],
            batch['attention_mask'],
            distance_matrix=batch.get('distance_matrix') if self.uses_distance else None,
        )
        return sub_hierarchy_embed, hierarchy_output

    def forward(self, batch):
        sequence_output = self.encode(batch['input_ids'], batch['attention_mask'])
        sub_hierarchy_embed, hierarchy_output = self._decode_batch(sequence_output, batch)
        logits, bound = self.get_unit_logits(
            hierarchy_output,
            batch['tgt_position'],
            batch['tgt_child_num'],
            batch['tgt_child'],
        )
        output = {'logits': logits}
        if self.uses_hbm:
            output['bound'] = bound
        if self.uses_align:
            # Eq. (4) inputs — L_doc: anchor h^d (CLS) and keys e_v; L_intra: u_root and u_v.
            output['cls_embed'] = self.text_proj(sequence_output[:, 0, :])   # h^d, document representation (CLS)
            output['sub_hier_embed'] = self.label_proj(sub_hierarchy_embed)  # e_v, pre-decoder label representations
            output['hier_output'] = self.hier_proj(hierarchy_output)         # u_v, decoder-output hierarchy representations
        return output

    @torch.no_grad()
    def inference(self, batch):
        """Recursive hierarchy decoding (Suppl., "Inference: Recursive Hierarchy Decoding").

        Expands the sub-hierarchy level by level, from the root down to the maximum depth."""
        result = {}
        bs = batch['input_ids'].shape[0]
        batch['expanded_nodes'] = [[] for _ in range(bs)]

        sequence_output = self.encode(batch['input_ids'], batch['attention_mask'])

        for level in range(self.max_depth):
            _, hierarchy_output = self._decode_batch(sequence_output, batch)
            logits, bound = self.get_unit_logits(
                hierarchy_output,
                batch['tgt_position'],
                batch['tgt_child_num'],
                batch['tgt_child'],
            )
            # HBM: learned bound as the threshold; otherwise fixed 0.5.
            threshold = bound if self.uses_hbm else 0.5
            finished = self.sub_hierarchy_expansion(batch, logits, level, result, threshold=threshold)
            if finished:
                break
        return result


# --- Variants: differ only by flags ----------------------------------------

class HiDEC_HBM(HiDEC):
    """HiDEC + HBM objective."""
    uses_hbm = True


class HiCroN_NoCL(HiDEC):
    """Cross-path/distance bias + HBM bound (Table 4 ablations without the contrastive objective)."""
    uses_distance = True
    uses_hbm = True


class HiCroN_BCE(HiDEC):
    """HiCroN with L_base = BCE: cross-path/distance + dual-space contrastive learning."""
    uses_distance = True
    uses_align = True


class HiCroN(HiDEC):
    """Full HiCroN (encoder-decoder): cross-path/distance + HBM + dual-space contrastive."""
    uses_distance = True
    uses_hbm = True
    uses_align = True


# model.cls string in the config -> model class
model_cls_dict = {
    # Encoder-decoder backbone (BERT/RoBERTa)
    "hidec": HiDEC,
    "hidec-hbm": HiDEC_HBM,
    "hicron-nocl": HiCroN_NoCL,
    "hicron-bce": HiCroN_BCE,
    "hicron": HiCroN,
    # Decoder-only backbone (LLaMA)
    "llama-hidec-hbm": HiDECLlama_HBM,
    "llama-hicron": HiCroN_LLaMA,
}


def _check_config_coherence(cfg):
    """Validates the coherence between the chosen model variant and the rest of the config (decoder/hierarchy/criterion).

    Turns mismatches into clear startup errors instead of KeyErrors deep inside forward.
    """
    model_cls = model_cls_dict[cfg.model.cls]
    uses_distance = getattr(model_cls, 'uses_distance', False)
    uses_align = getattr(model_cls, 'uses_align', False)

    # Distance-bias models need a hierarchy config that produces distance matrices.
    if uses_distance:
        hier_params = getattr(cfg.hierarchy, 'params', None)
        use_distance = bool(hier_params and hier_params.get('use_distance', False))
        if not use_distance:
            raise ValueError(
                f"model.cls='{cfg.model.cls}' uses the tree-distance bias but "
                "hierarchy.params.use_distance is off (no distance matrix is produced)."
            )
        # BERT backbones additionally need the distance decoder.
        if hasattr(cfg.model, 'decoder') and cfg.model.decoder.name != 'distance-decoder':
            raise ValueError(
                f"model.cls='{cfg.model.cls}' requires the distance decoder but "
                f"model.decoder.name='{cfg.model.decoder.name}'."
            )
    # Dual-space contrastive models need a contrastive criterion.
    if uses_align:
        criterion_cls = getattr(getattr(cfg.model, 'criterion', None), 'cls', '')
        if 'dual-space' not in criterion_cls:
            raise ValueError(
                f"model.cls='{cfg.model.cls}' produces dual-space contrastive outputs but "
                f"criterion.cls='{criterion_cls}' has no contrastive term (*dual-space required)."
            )


def get_model(cfg, hierarchy=None):
    # Instantiate the model class specified by model.cls together with the hierarchy.
    _check_config_coherence(cfg)
    return model_cls_dict[cfg.model.cls](cfg, hierarchy=hierarchy)
