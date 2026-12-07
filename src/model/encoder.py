import torch
import torch.nn as nn
from transformers import AutoModel


def get_encoder(cfg):
    # Load the pretrained model specified in the config (e.g., bert-base-uncased)
    # from HuggingFace and return it as the document text encoder.
    return AutoModel.from_pretrained(**cfg)
