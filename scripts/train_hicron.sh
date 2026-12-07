#!/bin/bash
# Example training commands for HiCroN / HiDEC.
# Representative runs corresponding to Table 2 (main results) and Table 4 (component analysis).
#
# Curriculum schedules (hierarchy)
#   - curriculum-linear       : single linear segment (start->end). warmup (0->a) or decay (a->0)
#   - curriculum-warmup-decay : 0->a->0  (WaDe)
#   - curriculum-decay-warmup : a->0->a  (DeWa)
# Paper settings: NYT=(a=0.2, DeWa), EURLEX57K=(a=0.02, WaDe),
#                 RCV1-v2=(a=0.15, warmup for encoder-decoder / warmup-decay for decoder-only)

#############################################
# 1) BERT backbone (encoder-decoder)
#############################################

# --- HiDEC baselines (BCE / HBM) ---
uv run main.py data=nyt name=HiDEC-bce  model=hidec     devices=0
uv run main.py data=nyt name=HiDEC-hbm  model=hidec-hbm devices=0

# --- HiCroN (HBM) : NYT, decay-warmup, a=0.2 ---
uv run main.py -m \
  data=nyt name=HiCroN-hbm \
  model=hicron-hbm \
  hierarchy=curriculum-decay-warmup \
  hierarchy.params.neg_sampling_start=0.2 \
  hierarchy.params.neg_sampling_end=0.2 \
  hierarchy.params.neg_sampling_peak=0.5 \
  devices=0

# --- HiCroN (BCE) : NYT ---
uv run main.py -m \
  data=nyt name=HiCroN-bce \
  model=hicron-bce \
  hierarchy=curriculum-decay-warmup \
  hierarchy.params.neg_sampling_start=0.2 \
  hierarchy.params.neg_sampling_end=0.2 \
  hierarchy.params.neg_sampling_peak=0.5 \
  devices=0

# --- HiCroN (HBM) : EURLEX57K, warmup-decay, a=0.02 ---
uv run main.py -m \
  data=eurlex57k name=HiCroN-hbm \
  model=hicron-hbm \
  hierarchy=curriculum-warmup-decay \
  hierarchy.params.neg_sampling_peak=0.5 \
  hierarchy.params.neg_sampling_peak_value=0.02 \
  devices=0

# --- HiCroN (HBM) : RCV1-v2, warmup, a=0.15 ---
uv run main.py -m \
  data=rcv1v2 name=HiCroN-hbm \
  model=hicron-hbm \
  hierarchy=curriculum-linear \
  hierarchy.params.neg_sampling_start=0.0 \
  hierarchy.params.neg_sampling_end=0.15 \
  devices=0

#############################################
# 2) RoBERTa backbone (encoder-decoder)
#############################################
# Same commands as the BERT backbone with the encoder overridden, e.g.:

# --- HiDEC (HBM) : NYT ---
uv run main.py \
  data=nyt name=HiDEC-RoBERTa-hbm \
  model=hidec-hbm model/encoder=roberta_base \
  devices=0

# --- HiCroN (HBM) : NYT ---
uv run main.py -m \
  data=nyt name=HiCroN-RoBERTa-hbm \
  model=hicron-hbm model/encoder=roberta_base \
  hierarchy=curriculum-decay-warmup \
  hierarchy.params.neg_sampling_start=0.2 \
  hierarchy.params.neg_sampling_end=0.2 \
  hierarchy.params.neg_sampling_peak=0.5 \
  devices=0

#############################################
# 3) LLaMA-3.2-1B backbone (decoder-only, LoRA)
#############################################

# --- HiDEC (HBM) baseline ---
uv run main.py \
  data=nyt name=HiDEC-LLaMA-hbm \
  model=llama-hidec-hbm \
  optim=llama_lora trainer=llama \
  devices=01234567

# --- HiCroN (HBM) : NYT ---
uv run main.py -m \
  data=nyt name=HiCroN-LLaMA-hbm \
  model=llama-hicron-hbm \
  hierarchy=curriculum-decay-warmup \
  hierarchy.params.neg_sampling_start=0.2 \
  hierarchy.params.neg_sampling_end=0.2 \
  hierarchy.params.neg_sampling_peak=0.5 \
  optim=llama_lora trainer=llama \
  devices=01234567

# --- HiCroN (HBM) : RCV1-v2, warmup-decay, a=0.15 ---
uv run main.py -m \
  data=rcv1v2 name=HiCroN-LLaMA-hbm \
  model=llama-hicron-hbm \
  hierarchy=curriculum-warmup-decay \
  hierarchy.params.neg_sampling_peak=0.5 \
  hierarchy.params.neg_sampling_peak_value=0.15 \
  optim=llama_lora trainer=llama \
  devices=01234567

# --- HiCroN (HBM) : EURLEX57K ---
uv run main.py -m \
  data=eurlex57k name=HiCroN-LLaMA-hbm \
  model=llama-hicron-hbm \
  model.lora.r=512 model.lora.lora_alpha=1024 \
  hierarchy=curriculum-warmup-decay \
  hierarchy.params.neg_sampling_peak=0.5 \
  hierarchy.params.neg_sampling_peak_value=0.02 \
  optim=llama_lora trainer=llama \
  devices=01234567
