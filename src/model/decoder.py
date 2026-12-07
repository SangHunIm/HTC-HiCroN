import torch
from torch import nn

from src.model.common import TreeDistanceBias


class Decoder(nn.Module):
    """Transformer decoder that generates HiDEC's sub-hierarchy sequences.

    Performs self-attention over the hierarchy token sequence while
    cross-attending to the document representations (memory) produced by the
    encoder. Self-attention uses an externally injected ``tgt_mask``
    (HiDEC's ancestral mask, Eq. (1), or HiCroN's cross-path mask, Eq. (2)).
    """

    def __init__(
        self,
        d_model=768,
        nhead=12,
        dim_feedforward=3072,
        dropout=0.1,
        activation="relu",
        num_layers=2,
    ):
        super().__init__()
        # Standard TransformerDecoder with batch_first=True and norm_first=True (Pre-LN).
        decoder_layer = nn.TransformerDecoderLayer(
            d_model, nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,
        )
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers,
            norm=decoder_norm,
        )
        self.d_model = d_model
        self.nhead = nhead

    def forward(
        self,
        query_embed,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        # tgt_mask must have shape (batch*nhead, T, T), so replicate it per head.
        bs = query_embed.shape[0]
        if tgt_mask.shape[0] != bs * self.nhead:
            tgt_mask = tgt_mask.repeat_interleave(self.nhead, 0)
        assert tgt_mask.shape[0] == bs * self.nhead
        hs = self.decoder(
            query_embed,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        ).unsqueeze(0)
        # Return shape: (#layer=1, batch, query_length, d_model)
        return hs


class TreeDistanceDecoder(Decoder):
    """Decoder that adds HiCroN's learnable tree-distance bias b_dist to the cross-path mask (Eq. (2)).

    The tree distance between two label nodes is embedded as a per-head scalar
    bias and added to the attention logits (Graphormer spatial encoding),
    distinguishing nodes on different paths even at the same depth. The distance
    embedding is the same ``TreeDistanceBias`` module shared with the LLaMA path.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dist_bias = TreeDistanceBias(self.nhead)

    def forward(
        self,
        query_embed,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        distance_matrix=None,
    ):
        bs = query_embed.shape[0]
        if tgt_mask.shape[0] != bs * self.nhead:
            tgt_mask = tgt_mask.repeat_interleave(self.nhead, 0)
        assert tgt_mask.shape[0] == bs * self.nhead

        if distance_matrix is not None:
            # Distance bias [B,H,S,S] -> (B*H, S, S)
            dist_bias = self.dist_bias(distance_matrix)
            dist_bias = dist_bias.reshape(
                bs * self.nhead, distance_matrix.shape[1], distance_matrix.shape[2]
            )

            # Convert the bool mask (True = blocked) to a -inf float mask, then add
            # the distance bias. Blocked positions stay blocked (-inf + finite = -inf);
            # only attended positions receive the bias.
            if tgt_mask.dtype == torch.bool:
                new_mask = torch.zeros_like(dist_bias)
                new_mask.masked_fill_(tgt_mask, float('-inf'))
                tgt_mask = new_mask

            tgt_mask = tgt_mask + dist_bias

        hs = self.decoder(
            query_embed,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        ).unsqueeze(0)
        return hs


# Config name -> decoder class
decoder_cls_dict = {
    "default": Decoder,
    "distance-decoder": TreeDistanceDecoder,
}


def get_decoder(cfg):
    # Instantiate the decoder specified in the config with its hyperparameters.
    decoder = decoder_cls_dict[cfg.name]
    return decoder(
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        activation=cfg.activation,
        num_layers=cfg.num_layers,
    )
