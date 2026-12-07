"""HiCroN/HiDEC models (LLaMA decoder-only backbone).

Implements the decoder-only adaptation described in the supplementary
("Decoder-only adaptation" and "Label embedding initialization").

The text and the sub-hierarchy are concatenated into a single sequence and
processed by LLaMA:
    [text tokens] + [SEP(=EOS)] + [hierarchy tokens]
  - Text region: causal attention (compatible with LLaMA pretraining)
  - Hierarchy region: hierarchy mask (tgt_mask) — ancestral (Eq. (1)) for HiDEC,
    cross-path (Eq. (2)) for HiCroN
  - Hierarchy -> text: fully attends / text -> hierarchy: blocked
    (prevents label information from leaking into document representations)

As with the encoder-decoder backbone (`model.py`), a single ``HiDECLlama`` base
defines ``forward`` / ``inference`` once, and the two variants used in the paper
(``HiDECLlama_HBM`` = HiDEC baseline, ``HiCroN_LLaMA`` =
full HiCroN) differ only by class flags (``uses_distance`` / ``uses_hbm`` /
``uses_align``). The shared decoding head lives in
``src.model.common.SubHierarchyDecodeMixin``.
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

from src.model.common import (
    SubHierarchyDecodeMixin,
    TreeDistanceBias,
    make_bound_head,
    make_proj_mlp,
)


class HiDECLlama(SubHierarchyDecodeMixin, nn.Module):
    """HiDEC/HiCroN on a decoder-only (LLaMA) backbone.

    Variants differ only by class flags:
      - ``uses_distance``: cross-path tree-distance bias (added per head to hierarchy->hierarchy attention)
      - ``uses_hbm``      : HBM bound head + bound-based inference threshold
      - ``uses_align``    : projection outputs for dual-space contrastive learning
    """

    def __init__(self, cfg, hierarchy):
        super().__init__()
        self.h = hierarchy

        # Load the LLaMA backbone and drop lm_head (classification only).
        backbone_cfg = AutoConfig.from_pretrained(cfg.model.encoder.pretrained_model_name_or_path)
        self.backbone = AutoModelForCausalLM.from_pretrained(
            cfg.model.encoder.pretrained_model_name_or_path,
            config=backbone_cfg,
        )
        self.backbone.lm_head = nn.Identity()

        self.hidden_dim = backbone_cfg.hidden_size
        self.num_heads = backbone_cfg.num_attention_heads
        self.num_labels = self.h.props['label']
        self.max_depth = self.h.props['depth']

        # Hierarchy embeddings
        self.label_embedding = nn.Embedding(
            self.h.props['label'], self.hidden_dim,
            padding_idx=self.h.props['pad_idx'],
        )
        self.level_embedding = nn.Embedding(
            self.max_depth + 1, self.hidden_dim,
            padding_idx=self.h.props['pad_idx'],
        )
        nn.init.normal_(self.label_embedding.weight, mean=0, std=self.hidden_dim ** -0.5)
        nn.init.normal_(self.level_embedding.weight, mean=0, std=self.hidden_dim ** -0.5)
        if getattr(cfg.model, 'init_label_embed', False):
            self._init_label_embedding(cfg)

        # EOS token id used as the text-hierarchy separator (pretrained embedding).
        self.eos_token_id = backbone_cfg.eos_token_id

        self.embeddrop = nn.Dropout(p=0.1)
        self.hierarchy_drop = nn.Dropout(p=0.1)

        self.register_buffer("LONGTENSOR", torch.LongTensor([0]))
        self.register_buffer("BOOLTENSOR", torch.BoolTensor([False]))
        self.register_buffer("ARANGE", torch.arange(256))

        self.collator = None

        # Variant-specific auxiliary heads.
        if self.uses_distance:
            self.dist_bias = TreeDistanceBias(self.num_heads)
        if self.uses_hbm:
            self.bound_head = make_bound_head(self.hidden_dim)
        if self.uses_align:
            proj_dim = getattr(cfg.model, 'proj_dim', 256)
            self.text_proj = make_proj_mlp(self.hidden_dim, proj_dim)   # text(SEP) <-> label
            self.label_proj = make_proj_mlp(self.hidden_dim, proj_dim)
            self.hier_proj = make_proj_mlp(self.hidden_dim, proj_dim)   # root <-> path (shared)

        # Apply LoRA when enabled — only the backbone is wrapped, so the order
        # w.r.t. auxiliary head creation does not matter.
        lora_cfg = getattr(cfg.model, 'lora', None)
        if lora_cfg is not None and getattr(lora_cfg, 'enabled', False):
            from peft import LoraConfig, get_peft_model
            peft_config = LoraConfig(
                r=lora_cfg.r,
                lora_alpha=lora_cfg.lora_alpha,
                lora_dropout=getattr(lora_cfg, 'lora_dropout', 0.05),
                target_modules=list(lora_cfg.target_modules),
                bias=getattr(lora_cfg, 'bias', 'none'),
            )
            self.backbone = get_peft_model(self.backbone, peft_config)

    def _init_label_embedding(self, cfg):
        """Initializes label embeddings as the mean LLaMA token embedding of each label's description
        (Suppl., "Label embedding initialization"; descriptions are root-to-label path strings)."""
        model_name = cfg.model.encoder.pretrained_model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        embed_tokens = self._get_llama_model().embed_tokens

        with torch.no_grad():
            for idx, nodes in self.h.idx2nodes.items():
                desc = nodes[0].desc
                tokens = tokenizer(desc, add_special_tokens=False, return_tensors="pt")
                token_ids = tokens["input_ids"].to(embed_tokens.weight.device)
                token_embeds = embed_tokens(token_ids)          # [1, num_tokens, H]
                self.label_embedding.weight[idx] = token_embeds.mean(dim=1).squeeze(0)

            # Special tokens ([PAD], (, ), [END]) keep random init.
            for name, idx in self.h.label2idx.items():
                if idx < 4:  # [PAD]=0, (=1, )=2, [END]=3
                    if idx == 0:  # padding stays zero
                        self.label_embedding.weight[idx].zero_()
                    else:
                        nn.init.normal_(self.label_embedding.weight[idx], mean=0, std=self.hidden_dim ** -0.5)

    # ------------------------------------------------------------------
    # Backbone / embedding helpers
    # ------------------------------------------------------------------

    def _get_llama_model(self):
        """Returns the inner LlamaModel regardless of PEFT (LoRA) wrapping."""
        base = self.backbone
        if hasattr(base, 'peft_config'):
            return base.base_model.model.model
        return base.model

    def get_text_embeds(self, input_ids):
        return self._get_llama_model().embed_tokens(input_ids)

    def get_eos_embeds(self, batch_size, device):
        """EOS token embedding used as the text-hierarchy separator. [B, 1, H]"""
        eos_ids = torch.full((batch_size, 1), self.eos_token_id, dtype=torch.long, device=device)
        return self._get_llama_model().embed_tokens(eos_ids)

    def _backbone_forward(self, inputs_embeds, attention_mask, position_ids=None):
        return self._get_llama_model()(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )

    def _build_position_ids(self, S_text, T, device):
        """Position ids: text+EOS get normal positions 0..S_text, while all hierarchy
        tokens are fixed at S_text+1 to neutralize RoPE (the hierarchy is a tree
        structure, not an ordered sequence)."""
        text_pos = torch.arange(S_text + 1, device=device)          # [0, 1, ..., S_text]
        hier_pos = torch.full((T,), S_text + 1, device=device)      # [S_text+1, ...]
        return torch.cat([text_pos, hier_pos]).unsqueeze(0)         # [1, S_text+1+T]

    # ------------------------------------------------------------------
    # Attention mask
    # ------------------------------------------------------------------

    def build_attention_mask(self, text_attn_mask, tgt_mask, tgt_input_ids, distance_matrix=None):
        """Builds the 4D attention mask for the unified sequence ([text]+[SEP]+[hierarchy])
        (Suppl., "Decoder-only adaptation": region-specific masks).

        - Text+SEP region: causal / text -> hierarchy: blocked
        - Hierarchy -> text: attends to all non-padded text
        - Hierarchy -> hierarchy: tgt_mask (HiDEC = ancestral, Eq. (1) / HiCroN = cross-path, Eq. (2))
        - (uses_distance) per-head tree-distance bias b_dist of Eq. (2) added only at
          attended hierarchy -> hierarchy positions.

        Returns: [B, 1, total, total] float mask ([B, num_heads, total, total] with distance bias).
        """
        B = text_attn_mask.shape[0]
        S_text = text_attn_mask.shape[1]
        S = S_text + 1  # +1 for SEP
        T = tgt_mask.shape[1]
        total = S + T
        device = text_attn_mask.device

        NEGINF = torch.finfo(torch.float32).min
        mask = torch.full((B, 1, total, total), NEGINF, device=device, dtype=torch.float32)

        # --- Text+SEP: causal ---
        text_pad = torch.cat([text_attn_mask, torch.ones(B, 1, device=device)], dim=1)  # [B, S]
        causal = torch.tril(torch.ones(S, S, device=device, dtype=torch.bool))           # [S, S]
        text_pad_col = text_pad.bool().unsqueeze(1).unsqueeze(2)   # [B, 1, 1, S]
        text_pad_row = text_pad.bool().unsqueeze(1).unsqueeze(3)   # [B, 1, S, 1]
        text_attend = causal.unsqueeze(0).unsqueeze(0) & text_pad_col & text_pad_row
        mask[:, :, :S, :S].masked_fill_(text_attend, 0.0)

        # --- Text -> Hierarchy: always blocked (already -inf) ---

        # --- Hierarchy -> Text: attend to non-padded text ---
        hier_pad = (tgt_input_ids != 0).bool()              # [B, T]
        hier_pad_row = hier_pad.unsqueeze(1).unsqueeze(3)   # [B, 1, T, 1]
        text_pad_for_hier = text_pad.bool().unsqueeze(1).unsqueeze(2)  # [B, 1, 1, S]
        mask[:, :, S:, :S].masked_fill_(hier_pad_row & text_pad_for_hier, 0.0)

        # --- Hierarchy -> Hierarchy: tgt_mask (True = blocked) + padding blocked on both sides ---
        hier_pad_col = hier_pad.unsqueeze(1).unsqueeze(2)   # [B, 1, 1, T]
        hier_attend = (~tgt_mask.bool().unsqueeze(1)) & hier_pad_row & hier_pad_col
        mask[:, :, S:, S:].masked_fill_(hier_attend, 0.0)

        # --- Cross-path tree-distance bias: added only at attended hierarchy -> hierarchy positions ---
        if self.uses_distance and distance_matrix is not None:
            mask = mask.expand(B, self.num_heads, total, total).contiguous()
            dist_bias = self.dist_bias(distance_matrix)  # [B, num_heads, T, T]
            block = mask[:, :, S:, S:]
            # Attended positions (=0) receive the distance bias; blocked positions (=NEGINF) stay blocked.
            mask[:, :, S:, S:] = torch.where(block == 0.0, dist_bias, block)

        return mask

    # ------------------------------------------------------------------
    # Encode / forward / inference
    # ------------------------------------------------------------------

    def _encode(self, batch):
        """Runs the [text]+[SEP]+[hierarchy] sequence through the backbone to get hidden states.

        position_ids are always applied to neutralize RoPE in the hierarchy region,
        and distance-bias variants inject distance_matrix into the attention mask
        (identical path for training and inference).
        """
        B = batch['input_ids'].shape[0]
        S_text = batch['input_ids'].shape[1]
        T = batch['tgt_input_ids'].shape[1]

        text_embeds = self.get_text_embeds(batch['input_ids'])
        sep_embeds = self.get_eos_embeds(B, text_embeds.device)
        hier_embeds = self.create_hierarchy_embedding(
            batch['tgt_input_ids'], batch['tgt_level_ids']
        )
        inputs_embeds = torch.cat([text_embeds, sep_embeds, hier_embeds], dim=1)

        attention_mask = self.build_attention_mask(
            batch['attention_mask'], batch['tgt_mask'], batch['tgt_input_ids'],
            distance_matrix=batch.get('distance_matrix') if self.uses_distance else None,
        )
        position_ids = self._build_position_ids(S_text, T, inputs_embeds.device).expand(B, -1)

        outputs = self._backbone_forward(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        S = S_text + 1
        return outputs.last_hidden_state, hier_embeds, S

    def forward(self, batch):
        hidden_states, hier_embeds, S = self._encode(batch)
        hierarchy_output = hidden_states[:, S:, :]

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
            # Eq. (4) inputs — L_doc: anchor h^d (SEP=EOS) and keys e_v; L_intra: u_root and u_v.
            output['cls_embed'] = self.text_proj(hidden_states[:, S - 1, :])  # h^d, document representation (SEP=EOS)
            output['sub_hier_embed'] = self.label_proj(hier_embeds)           # e_v, pre-decoder label representations
            output['hier_output'] = self.hier_proj(hierarchy_output)          # u_v, decoder-output hierarchy representations
        return output

    @torch.no_grad()
    def inference(self, batch):
        result = {}
        B = batch['input_ids'].shape[0]
        batch['expanded_nodes'] = [[] for _ in range(B)]

        for level in range(self.max_depth):
            hidden_states, _, S = self._encode(batch)
            hierarchy_output = hidden_states[:, S:, :]

            logits, bound = self.get_unit_logits(
                hierarchy_output,
                batch['tgt_position'],
                batch['tgt_child_num'],
                batch['tgt_child'],
            )
            threshold = bound if self.uses_hbm else 0.5
            finished = self.sub_hierarchy_expansion(batch, logits, level, result, threshold=threshold)
            if finished:
                break
        return result


# --- Variants: differ only by flags ----------------------------------------

class HiDECLlama_HBM(HiDECLlama):
    """HiDEC baseline on LLaMA (Table 2): ancestral mask + HBM (learnable bound)."""
    uses_hbm = True


class HiCroN_LLaMA(HiDECLlama):
    """Full HiCroN (LLaMA): cross-path/distance + HBM + dual-space contrastive."""
    uses_distance = True
    uses_hbm = True
    uses_align = True
