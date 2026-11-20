# Plan: Patch-Token Transformer and Masked Self-Supervised Pretraining

*Started 2026-10-18 · branch `model4-augmentation` · Track A (paper)*

## 1. Where we are

The leak-free benchmark is committed (`5e398d5`). Setting: k = 20; small-tick stocks AAPL, AMZN and GOOG; one LOBSTER day; seeds 0–2. Test macro F1:

| Model | Test macro F1 |
|---|---|
| Logistic regression (last tick) | 0.411 |
| DeepLOB | 0.417 ± 0.003 |
| TransLOB | 0.422 ± 0.007 |
| Pure Transformer (per-tick tokens) | **0.433 ± 0.002** |

Every deep model peaks by epoch 1–3 and then overfits. **The bottleneck is labelled data, not architecture.** That makes self-supervised pretraining the natural next contribution: it learns from the order book's own structure, with no labels.

## 2. Research questions and hypotheses

| # | Question | Hypothesis | How we'd know |
|---|---|---|---|
| RQ1 | Does grouping ticks into patches cost accuracy? | Patch tokens (5 ticks per token, 20 tokens) match per-tick tokens within about 0.005 F1, with about 5× cheaper attention. | Patch Transformer from scratch (3 seeds) vs Pure Transformer at 0.433. |
| RQ2 | Does masked pretraining improve fine-tuned accuracy? | Pretrained then fine-tuned beats from-scratch at 100% labels by more than the seed spread. | Test macro F1, mean ± std over 3 seeds. |
| RQ3 | Does pretraining help more when labels are scarce? | The gap widens as the label fraction drops (1%, 5%, 25%, 100%). | Label-efficiency curve. |
| RQ4 | Do pretrained features carry direction information on their own? | A linear probe on a frozen encoder beats last-tick logistic regression (0.411). | Linear-probe F1 vs the baseline. |
| RQ5 (later) | Does unlabelled data from other stocks help? | Pretraining on all 5 stocks beats pretraining on the 3 target stocks only. | Ablation. |

## 3. Approach

### 3.1 Patch-token Transformer (`patch_transformer`)
- **Input:** a window of shape (B, T=100, F=60), the same as all other models.
- **Patching:** reshape to (B, N=20, P·F=300), so each token is 5 consecutive ticks flattened. A linear patch embedding maps each to d_model = 64. Positions use a learned embedding.
- **Encoder:** a pre-LayerNorm Transformer (2 layers, 4 heads, FFN 256, GELU) with a final LayerNorm. Pre-LN is more stable for pretraining.
- **Pooling and head:** the last token (covering the most recent 5 ticks), then dropout and a linear layer to 3 classes. Mean pooling stays available.
- **Why patches:** a single tick carries little information and is noisy. A patch is a short burst of order-flow events, closer to a "word". 20 tokens instead of 100 makes attention cheaper. A patch is also the natural unit to mask, since masking a single tick is trivially solved by interpolating from its neighbours.

### 3.2 Masked pretraining (`pretrain.py`, `src/models/pretrain.py`)
- **Objective:** BERT/MAE-style masked patch reconstruction (in the style of SimMIM).
  1. Embed all 20 patches.
  2. Replace a random 40% of patch embeddings (8 of 20) with a learnable `[MASK]` vector.
  3. Encode, then reconstruct the original 300 normalized values of each masked patch with a linear decoder.
  4. Loss is MSE on masked patches only.
- **Why reconstruction rather than contrastive learning first:** it needs no hand-designed augmentation and is one simple loss. It forces the encoder to model how depth, spread and order flow evolve, which is the information that predicts direction. A contrastive ablation (views from `src/data/augmentation.py`) comes later.
- **Data, kept leak-safe:**
  - **Pretraining uses features from the train split only.** It never sees val/test rows (not even unlabelled), so the downstream test stays out of sample.
  - **Labels are never used.**
  - **The default uses the train split of all 5 stocks,** so MSFT and INTC contribute unlabelled data even though they're excluded from classification.
  - **Validation reconstruction loss** on val features is used only to choose the pretraining checkpoint. It involves no labels.
- **Encoder weights** are saved under `encoder.*` in the pretraining checkpoint. They load into `DeepLOBModule.model` and skip the classifier.

### 3.3 Fine-tuning regimes (`train.py`)
| Regime | Flags | What trains |
|---|---|---|
| From scratch | (none) | Everything, from random init. |
| Fine-tune | `--init_encoder <pretrain.ckpt>` | Everything, from pretrained init. |
| Linear probe | `--init_encoder <ckpt> --freeze_encoder` | Classifier only. |

- **Label fraction (`--label_fraction f`):** randomly subsample the train window ends with a fixed seed (the run seed). Val and test are never subsampled. Class weights are recomputed on the subset.
- **Hyperparameters:** identical across regimes.
  - Scratch and fine-tune: AdamW, lr 1e-4, weight decay 0.01, dropout 0.2, batch 256, weighted CE.
  - Linear probe: lr 1e-3, because only the head trains.
  - Early stopping on val macro F1. The maximum number of epochs is scaled so small-label runs get comparable step counts:

    | Label fraction f | 1.00 | 0.25 | 0.05 | 0.01 |
    |---|---|---|---|---|
    | Max epochs | 15 | 30 | 60 | 100 |

## 4. Experiment matrix

All runs use k = 20, AAPL/AMZN/GOOG, seeds 0–2, and report test macro F1 overall and per stock.

| ID | Experiment | Runs |
|---|---|---|
| E1 | Patch Transformer from scratch, 100% labels | 3 |
| E2 | Masked pretraining on the train split of all 5 stocks (one encoder, seed 0) | 1 |
| E3 | Label efficiency: {scratch, fine-tune, linear probe} × f ∈ {1.00, 0.25, 0.05, 0.01} × 3 seeds (scratch at f=1 reuses E1) | 33 |
| E4 (later) | Pretraining on 3 stocks only; mask ratio 0.25 vs 0.4 vs 0.6; patch length 5 vs 10 | ablations |
| E5 (later) | Leave-one-stock-out: pretrain plus fine-tune on 2 stocks, test on the 3rd | 3×3 |

**Compute estimate:**
- With 20 tokens the Patch Transformer is much cheaper than the per-tick Transformer. Data loading dominates.
- E1: about 1–2 h. E2: about 1–2 h. E3: dominated by the f = 1 runs, about 4–6 h total.

## 5. Success criteria (decided before seeing results)
- **RQ1:** Patch Transformer from scratch ≥ 0.428. If it is clearly worse, also try P = 2 or keep per-tick tokens for pretraining.
- **RQ2:** fine-tuned beats scratch at f = 1 by more than 2× the larger seed std.
- **RQ3:** the fine-tune − scratch gap at f ≤ 0.05 is larger than at f = 1.
- **Negative results get reported as they are.** If pretraining doesn't help, that is a finding for a one-day dataset, and it argues for more days (academic LOBSTER access).

## 6. Process (step by step)
1. Implement `PatchTransformerLOB` in `src/models/deeplob.py` and register `patch_transformer` in `DeepLOBModule` and `train.py`.
2. Implement `MaskedLOBPretrainer` (`src/models/pretrain.py`) and the `pretrain.py` CLI.
3. Add `--init_encoder`, `--freeze_encoder`, `--label_fraction`, `--patience` and `--patch_len` to `train.py`, plus a `train_fraction` option on the segmented loaders.
4. Smoke test on a few batches: shapes, loss decreases, and encoder weights round-trip into the classifier. Run `pytest`.
5. Run E1 (`run_benchmark.sh 20 AAPL,AMZN,GOOG patch_transformer` for seeds 0–2).
6. Run E2 (`pretrain.py`), then E3 (`run_label_efficiency.sh <pretrain.ckpt>`).
7. Aggregate `reports/results.jsonl` into a write-up, and add results to this record (§7).

## 7. Implementation log (2026-10-18)
- **`src/models/deeplob.py`:** `PatchTransformerLOB` (121K params, vs 111K for the per-tick Transformer). It exposes `patchify`, `patch_embed`, `encode` and `classifier`.
- **`src/models/pretrain.py`:** `MaskedLOBPretrainer`, plus `load_pretrained_encoder()`, which checks that only classifier keys stay at their initial values.
- **`pretrain.py`:** the pretraining CLI. Trains on train-split windows. Uses every 10th val window for reconstruction loss. Early stopping on val loss with patience 3.
- **`train.py`:** new flags `--patch_len`, `--init_encoder`, `--freeze_encoder`, `--label_fraction` and `--patience`. Checkpoint tags: `-pt` (pretrained), `-frz` (frozen), `-f{fraction}`.
- **`src/data/dataset.py`:**
  - `train_fraction` and `fraction_seed` on `create_segmented_dataloaders`.
  - `LOBWindowDataset.__getitems__` fetches a whole batch in one gather instead of per-sample slicing. It returns identical values (verified).
- **`run_label_efficiency.sh`** (E2 then E1 and E3) and **`summarize_results.py`** (mean ± std tables from `reports/results.jsonl`).

**Smoke test:**
- The pretraining loss falls: val MSE 0.82 → 0.70 within about 170 steps.
- A full pretraining epoch over 1.47M windows takes about 1.5 min on MPS.

**Issue found and fixed:** a linear probe with a frozen encoder crashed on MPS with "scaled_dot_product_attention for MPS does not support dropout". The frozen encoder is now kept in eval mode at every training batch. Lightning restores per-module train flags after validation, so overriding `train()` was not enough.

**Launched** the full study on 2026-10-18 with `nohup ./run_label_efficiency.sh > reports/label_efficiency.log`.

## 8. Results log

**Run details:**
- Pretraining ran 03:15 → 03:29 on 2026-10-18 (10 epochs). The best checkpoint was epoch 9, with val masked-patch MSE 0.252 (it started at about 0.82): `checkpoints/pretrain-p5-m0.4-AAPLAMZNGOOGMSFTINTC-s0-epoch=08-val_loss=0.2523.ckpt`.
- The 36 training runs ran 03:29 → 05:10, with no errors.

### 8.1 Headline: 100% labels (test macro F1, mean ± std over seeds 0–2)
| Model | Overall | AAPL | AMZN | GOOG |
|---|---|---|---|---|
| **Patch Transformer, pretrained then fine-tuned** | **0.444 ± 0.002** | **0.442 ± 0.001** | **0.434 ± 0.003** | **0.466 ± 0.011** |
| Pure Transformer (per-tick tokens) | 0.433 ± 0.001 | 0.421 ± 0.002 | 0.430 ± 0.003 | 0.466 ± 0.006 |
| Patch Transformer, from scratch | 0.431 ± 0.002 | 0.424 ± 0.002 | 0.421 ± 0.007 | 0.463 ± 0.002 |
| TransLOB | 0.422 ± 0.007 | 0.419 ± 0.005 | 0.412 ± 0.011 | 0.441 ± 0.013 |
| DeepLOB | 0.417 ± 0.003 | 0.416 ± 0.001 | 0.412 ± 0.005 | 0.421 ± 0.008 |
| Linear probe (frozen pretrained encoder) | 0.417 ± 0.001 | 0.407 ± 0.002 | 0.418 ± 0.002 | 0.433 ± 0.002 |
| Logistic regression (last tick) | 0.411 | 0.401 | 0.408 | 0.439 |

### 8.2 Label efficiency (overall test macro F1)
| Label fraction | Train windows | From scratch | Pretrained then fine-tuned | Linear probe | Fine-tune minus scratch |
|---|---|---|---|---|---|
| 1.00 | 569,730 | 0.431 ± 0.002 | **0.444 ± 0.002** | 0.417 ± 0.001 | +0.013 |
| 0.25 | 142,432 | 0.430 ± 0.003 | **0.440 ± 0.002** | 0.415 ± 0.004 | +0.010 |
| 0.05 | 28,486 | 0.424 ± 0.002 | **0.430 ± 0.001** | 0.416 ± 0.005 | +0.006 |
| 0.01 | 5,697 | 0.403 ± 0.004 | **0.409 ± 0.007** | 0.405 ± 0.004 | +0.006 |

### 8.3 Verdicts against the pre-registered criteria (§5)
- **RQ1, patch tokens: PASS.** From scratch, the Patch Transformer scores 0.431 against the 0.428 threshold, level with per-tick tokens (0.433). Grouping ticks into patches costs essentially nothing and makes attention about 5× cheaper.
- **RQ2, pretraining helps: PASS.** Fine-tuning adds +0.013 over scratch, about 6× the seed std, against a required 2×. The fine-tuned model beats every other model, including DeepLOB by +0.027. The gain shows on AAPL (+0.018) and AMZN (+0.013). On GOOG it is +0.003, within noise.
- **RQ3, the gap widens with fewer labels: FAIL as stated.** The absolute gap *shrinks*, from +0.013 to +0.006. In "labels needed for a given score" terms, though, pretraining is very label-efficient:
  - Pretrained with **25%** of labels (0.440) beats scratch with **100%** (0.431).
  - Pretrained with **5%** of labels (0.430) matches scratch with **100%**, i.e. about 20× fewer labels for the same F1.
  - At 1% every method falls to the logistic-regression level (about 0.41). 5.7K heavily overlapping windows are too few to fine-tune 121K parameters.
- **RQ4, the probe beats logistic regression: weak PASS.** 0.417 ± 0.001 vs 0.411 (+0.006, but logistic regression has one seed). The probe is nearly flat across label fractions (0.417 → 0.405): the frozen features need very few labels. At 1% labels the probe (0.405) ≥ scratch (0.403).

### 8.4 Interpretation
Masked reconstruction learns order-book structure that transfers to direction prediction:
- it gives a better starting point (higher val F1 after one epoch: 0.432 vs 0.423 for seed 0);
- it gives a higher ceiling (best val F1 0.4475 vs 0.4415);
- it gives the same accuracy with far fewer labels.

The absolute ceiling is still modest (+0.033 over logistic regression). That fits one trading day of data: pretraining used only about 1.5M overlapping windows.

### 8.5 Caveats
- **Only one pretraining run (seed 0).** The seed spread covers fine-tuning only, not pretraining. Repeating pretraining with seeds 1–2 is the next robustness check.
- **One day, three target stocks, one horizon (k = 20).** GOOG's fine-tuned std is large (0.011).
- **Pretraining used the train split of all 5 stocks,** so MSFT and INTC added unlabelled data. The ablation that pretrains on only the 3 target stocks (RQ5) is still to do.

### 8.6 Next
1. Robustness: pretraining seeds 1–2, then fine-tuning at f = 1 and 0.05.
2. RQ5: pretrain on the 3 target stocks only.
3. Mask ratio (0.25 / 0.6) and patch length (10) ablations.
4. Leave-one-stock-out.
5. FI-2010 as a second dataset.
