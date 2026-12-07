# HiCroN

**Cross-Path Sub-Hierarchy Decoding with Negative Supervision for Hierarchical Text Classification**

Anonymous supplementary code for the AAAI 2027 submission.

HiCroN is a scalable sub-hierarchy generation decoder for hierarchical text
classification (HTC) that relaxes HiDEC's ancestor-only design along three
dimensions:

1. **Cross-path Mask** — replaces the ancestral mask so that each label can
   attend to all labels at or above its own depth within the sub-hierarchy. To
   distinguish different paths at the same depth, a learnable **tree-distance
   bias** (Graphormer-style spatial encoding) is added to the attention logits.
2. **Curriculum Negative Sampling + Positive Path Masking** — augments the gold
   sub-hierarchy with root-reachable negative paths whose amount follows an
   epoch-wise piecewise-linear schedule (orphan nodes are removed by a top-down
   consistency check), and stochastically blocks other gold paths (with
   descendant cascading) to make the model robust to path omissions at
   inference time.
3. **Dual-space Structural Contrastive Learning** — applies a SupCon-style
   contrastive objective in two spaces: document-hierarchy alignment (L_doc)
   and intra-hierarchy alignment (L_intra), using the sampled in-hierarchy
   negatives.

Supported backbones: encoder-decoder (**BERT-base**, **RoBERTa-base**) and
decoder-only (**LLaMA-3.2-1B** with LoRA). Benchmarks: **RCV1-v2 / NYT /
EURLEX57K**.

> This repository keeps only the classes/functions/configs used in the paper.
> The implementation is built on the official HBM codebase, which extends the
> HiDEC codebase; the data preprocessing, training loop, and evaluation
> procedures are kept unchanged.

## Repository Structure

```
HiCroN/
├── main.py                     # Training/evaluation entry point (Hydra)
├── trainer.py                  # Lightning Fabric trainer (DDP/mixed precision/checkpointing)
├── caching.sh                  # Document tokenization caching script
├── config/                     # Hydra configs
│   ├── main.yaml, cache.yaml
│   ├── data/                   # nyt, rcv1v2, eurlex57k
│   ├── hierarchy/              # default, curriculum-{linear,warmup-decay,decay-warmup}
│   ├── model/                  # hidec(-hbm), hicron(-hbm/-bce/-nocl), llama-* + encoder/decoder/criterion/postprocess
│   ├── trainer/, optim/, logger/, checkpoint/
├── src/
│   ├── model/
│   │   ├── encoder.py          # Text encoder loader (BERT/RoBERTa)
│   │   ├── decoder.py          # Transformer decoder + tree-distance-bias decoder
│   │   ├── common.py           # Shared decoding head / distance bias / aux heads
│   │   ├── model.py            # HiDEC / HiCroN (encoder-decoder backbone) variants
│   │   └── llama_hidec.py      # HiDEC / HiCroN (LLaMA decoder-only backbone) variants
│   ├── dataset/
│   │   ├── dataset.py          # HTC / curriculum negative-sampling datasets
│   │   ├── collator.py         # Sub-hierarchy sequence collators
│   │   └── caching.py          # Tokenization caching
│   ├── utils/
│   │   ├── hierarchy.py        # Label hierarchy + curriculum NS + cross-path mask + positive path masking
│   │   ├── criterion.py        # BCE / HBM + dual-space contrastive losses
│   │   ├── postprocess.py      # Predicted nodes -> multi-hot conversion
│   │   ├── evaluation.py       # Micro/Macro-F1 and ranking metrics
│   │   └── utils.py            # multi-hot utilities
│   └── preprocess/             # Dataset preprocessing code/notebooks
├── analysis/
│   ├── cross_path_attention_analysis.ipynb   # Per-path attention analysis (Table 7, Appendix E)
│   └── significant_test.ipynb                # Significance tests (Table 2 subscripts, Appendix D)
├── dummy_data/                 # Toy hierarchy files illustrating the input format
└── scripts/train_hicron.sh     # Example training commands
```

## Paper Component ↔ Code Mapping

Code comments cite the corresponding parts of the paper with the convention:
**Eq. (n)** = equation n of the main paper; **Suppl., "..."** = the named
section of the supplementary document.

| Paper reference | Component | Implementation |
| --- | --- | --- |
| Eq. (1); Preliminaries | Ancestral mask (HiDEC) | `hierarchy.py: Hierarchy._build_ancestral_mask` |
| Eq. (2); "Cross-path Mask" | Cross-path mask M^cp | `hierarchy.py: HiCroNHierarchy._build_cross_path_mask` |
| Eq. (2); "Cross-path Mask" | Tree-distance bias b_dist | `common.py: TreeDistanceBias`, `decoder.py: TreeDistanceDecoder`, `llama_hidec.py: build_attention_mask` |
| "Curriculum Negative Sampling" | Negative pool, sampling, top-down check | `hierarchy.py: HiCroNHierarchy.get_negative_node` |
| "Curriculum Scheduling" (Table 6) | Piecewise-linear schedules | `dataset.py: HTCCurriculumNegDataset.set_epoch` |
| Eq. (3); "Positive Path Masking" | Stochastic path dropout + cascade | `hierarchy.py: HiCroNHierarchy._build_cross_path_mask` (`path_mask_prob`) |
| Eq. (4); "Dual-space Structural Contrastive Learning" | L_SupCon, L_doc, L_intra | `criterion.py: _supcon`, `_dual_space_contrastive_loss` |
| Eq. (5) | Total objective | `criterion.py: *DualSpaceCriterion`, model `HiCroN*` variants |
| "Implementation Details" | HBM base objective | `criterion.py: HBMChildCriterion`, model `*_HBM` variants |
| Suppl., "Sub-Hierarchy Linearization" | Sub-hierarchy construction | `hierarchy.py: Hierarchy.nodes2shns / render_for_dataset` |
| Suppl., "Training" | Per-unit child scoring | `common.py: SubHierarchyDecodeMixin.get_unit_logits` |
| Suppl., "Inference: Recursive Hierarchy Decoding" | Level-wise expansion | `common.py: SubHierarchyDecodeMixin.sub_hierarchy_expansion`, `postprocess.py: HiDECPostprocess` |
| Suppl., "Decoder-only adaptation" | Concatenated input + region masks | `llama_hidec.py: HiDECLlama` |
| Suppl., "Label embedding initialization" | Path-based label embedding init | `llama_hidec.py: _init_label_embedding` (`init_label_embed`) |
| Suppl., "Optimization" | AdamW + linear warmup-decay | `trainer.py: configure_optimizers`, `config/optim/*` |

Model variant names (`model=` in Hydra):

| Paper model | Encoder-decoder | Decoder-only |
| --- | --- | --- |
| HiDEC (BCE) | `hidec` | — |
| HiDEC (HBM) | `hidec-hbm` | `llama-hidec-hbm` |
| HiCroN (BCE) | `hicron-bce` | — |
| HiCroN (HBM) | `hicron-hbm` | `llama-hicron-hbm` |
| HiCroN w/o contrastive (Table 4) | `hicron-nocl` | — |

The repository contains only the model variants, hierarchy classes, and configs
used in the paper's experiments (Tables 2-7).

## Setup

```bash
# Dependencies (uv recommended)
uv sync                      # or: pip install -r requirements.txt
```

## Data Preparation

The datasets are not redistributed here due to licensing (RCV1-v2 and the NYT
Annotated Corpus are licensed corpora; EURLEX57K is publicly available). After
obtaining the raw data, run the preprocessors (identical preprocessing to
HiDEC/HBM):

```bash
python src/preprocess/preprocess.py --name=RCV1v2    --raw_dir=<raw> --save_dir=data/rcv1v2/pregenerated
python src/preprocess/preprocess.py --name=NYT       --raw_dir=<raw> --save_dir=data/nyt/pregenerated
python src/preprocess/preprocess.py --name=EURLEX57K --raw_dir=<raw> --save_dir=data/EURLEX57K/pregenerated --hierarchy_file=<EURLEX57K.json>
```

Run src/preprocess/tree.ipynb to create DAG to Tree hierarchy file.

Run src/preprocess/path_name.ipynb to create NYT style label name.

Then place (or symlink) the processed data under `./data` and cache the
tokenized documents once per encoder:

```bash
ln -s /path/to/data ./data
bash caching.sh
```

## Training and Evaluation

Testing runs automatically after training with the best validation checkpoint.
See `scripts/train_hicron.sh` for the full set of example commands for all
three backbones. For example, HiCroN (HBM) on NYT with the paper's setting
(α=0.2, decay-warmup):

```bash
uv run main.py -m \
  data=nyt name=HiCroN-hbm \
  model=hicron-hbm \
  hierarchy=curriculum-decay-warmup \
  hierarchy.params.neg_sampling_start=0.2 \
  hierarchy.params.neg_sampling_end=0.2 \
  hierarchy.params.neg_sampling_peak=0.5 \
  devices=0123
```

Curriculum schedules map to configs as follows (α = peak negative sampling
ratio; schedules are piecewise linear over epochs):

| Schedule | Config |
| --- | --- |
| Warmup (0→α) | `hierarchy=curriculum-linear` with `neg_sampling_start=0, neg_sampling_end=α` |
| Decay (α→0) | `hierarchy=curriculum-linear` with `neg_sampling_start=α, neg_sampling_end=0` |
| WaDe (0→α→0) | `hierarchy=curriculum-warmup-decay` with `neg_sampling_peak_value=α` |
| DeWa (α→0→α) | `hierarchy=curriculum-decay-warmup` with `neg_sampling_start=neg_sampling_end=α` |

Paper settings: NYT=(0.2, DeWa), EURLEX57K=(0.02, WaDe), RCV1-v2=(0.15, Warmup)
for the encoder-decoder backbones and (0.15, WaDe) for the decoder-only
backbone. Other HiCroN hyperparameters (`path_mask_prob=0.1`, `tau=0.07`,
`lambda_doc`/`lambda_intra`) are set in `config/hierarchy/*` and
`config/model/criterion/*`.

## Analysis

- `analysis/cross_path_attention_analysis.ipynb` reproduces the per-path
  cross-path attention statistics (Table 7 of the main paper) from trained
  HiDEC/HiCroN checkpoints (set the checkpoint paths in Cell 1).
- `analysis/significant_test.ipynb` computes the mean ± std and one-sided
  Mann-Whitney U tests reported in Table 2 and the appendix.
