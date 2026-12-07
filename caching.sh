#!/bin/bash
# Document tokenization caching script (run once before training).
# Creates a cache for each data=<dataset> and model.encoder=<encoder> combination.

## ===== Caching with BERT (default encoder) =====
# RCV1-v2
python src/dataset/caching.py data=rcv1v2 stage=TRAIN num_workers=2
python src/dataset/caching.py data=rcv1v2 stage=VAL   num_workers=1
python src/dataset/caching.py data=rcv1v2 stage=TEST  num_workers=5

# NYT
python src/dataset/caching.py data=nyt stage=TRAIN num_workers=2
python src/dataset/caching.py data=nyt stage=VAL   num_workers=1
python src/dataset/caching.py data=nyt stage=TEST  num_workers=1

# EURLEX57K
python src/dataset/caching.py data=eurlex57k stage=TRAIN num_workers=4
python src/dataset/caching.py data=eurlex57k stage=VAL   num_workers=1
python src/dataset/caching.py data=eurlex57k stage=TEST  num_workers=1

## ===== Caching with RoBERTa (for the RoBERTa encoder-decoder setting) =====
uv run src/dataset/caching.py data=nyt        model.encoder=roberta_base stage=ALL num_workers=2
uv run src/dataset/caching.py data=eurlex57k  model.encoder=roberta_base stage=ALL num_workers=2
uv run src/dataset/caching.py data=rcv1v2     model.encoder=roberta_base stage=ALL num_workers=8

## ===== Caching with LLaMA-3.2-1B (for the decoder-only setting) =====
uv run src/dataset/caching.py data=nyt        model.encoder=llama_3_2_1b stage=ALL num_workers=2
uv run src/dataset/caching.py data=eurlex57k  model.encoder=llama_3_2_1b stage=ALL num_workers=2
uv run src/dataset/caching.py data=rcv1v2     model.encoder=llama_3_2_1b stage=ALL num_workers=8
