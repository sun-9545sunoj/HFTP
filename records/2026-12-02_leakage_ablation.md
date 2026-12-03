# Leakage ablation and label-noise analysis (claim C1)

*Plan D2, run 2–3 Dec 2026. Part of `records/2026-11-20_qrd2027_paper_plan.md`.*

## 1. Question

How much do two common evaluation leaks inflate validation scores, and do they change which architecture looks best? Separately, how many labels did the old float-noise bug corrupt?

## 2. Design: one controlled variable

The legacy pipeline (`prepare_balanced_lobster.py`) differs from the leak-free one in many ways at once: k=5, 5 stocks, 80/20 split, undersampling, and row shuffling. Retraining on it would confound those differences. Instead, every condition uses the **same** sequential parquet: same rows, features, k=20 labels, stocks (AAPL/AMZN/GOOG), hyperparameters, and the **same leak-free test set**. Only how train and validation windows are built changes.

| Protocol | `--leak_protocol` | Train/val windows | Leak mechanism |
|---|---|---|---|
| L0 leak-free | `none` | Chronological windows inside (stock, split) segments; 100-row purge | None (the reference) |
| L1 shuffle-before-window | `shuffle_rows` | Train+val rows of all stocks pooled and shuffled; first 82.4% of shuffled rows are train, rest val (same 70:15 ratio); windows slide over the shuffled order | **The project's original bug.** A window is 100 unrelated ticks; only the last row is informative. Val rows are time-neighbours of train rows, with near-identical features and overlapping 20-tick label horizons |
| L2 random window split | `random_window_split` | Chronological windows as in L0, but train+val windows pooled and assigned to train/val at random (same ratio), no purge | **Common in published LOB work** (random `train_test_split` on windows). A val window shares 99 of 100 rows with neighbouring train windows |

**Readout per run:** best validation macro F1 (leaky for L1/L2, also used for early stopping, as in the original bug) against test macro F1 on the leak-free test set. The gap is the inflation. The ranking question: does the L1/L2 validation ranking of models match the test ranking?

**Models:** DeepLOB; Transformer with last-token pooling; Transformer with mean pooling (old default, tests the pooling interaction from the Oct report); Patch Transformer from scratch.

**Budget:** seed 0 for all 4 models × L1, L2 tonight (8 runs, ≈ 6–8 h at max 10 epochs). L0 numbers exist for DeepLOB, Transformer-last and Patch Transformer (3 seeds); L0 Transformer-mean is added (1 seed). Seeds 1–2 for L1/L2 only if time allows; the expected effect (val 0.6+ vs test ≈ 0.4) is far larger than the seed std (≤ 0.007).

## 3. Label-noise analysis

`label_noise_analysis.py` recomputes, per stock and per k ∈ {5, 20}, the smoothed forward return two ways from the raw LOBSTER mids:
- **Old:** difference of a global cumsum (the original `compute_smoothed_returns`, commit 25cec26).
- **New:** sliding-window mean, with |r| < 1e-10 snapped to 0.

It reports: the share of ticks whose true return is 0 ("no move"), the share of those that the old method gave a non-zero return, and the share of all labels that change class under the 33/66% quantile labeling. This explains why ~64% of MSFT/INTC labels were noise.

## 4. Deliverables

- `train.py --leak_protocol`, `src/data/dataset.py` support, `run_leakage_ablation.sh`.
- `label_noise_analysis.py` → `reports/label_noise.md`.
- `summarize_results.py --show_val` → val vs test table for the paper.
- Results appended to §5 below.

## 5. Results

### 5.1 Float-noise labels (done Wed 2 Dec; `reports/label_noise.md`)

The old cumsum differencing turns ~96% of true "no move" returns into noise of magnitude ≤ 7e-11. Whenever no-move ticks exceed a third of the day, the 33/66% quantiles fall inside that noise band and the labels split pure noise into UP/DOWN:

| Stock | k | True no-move | Labels that are noise UP/DOWN (old) | True class mix D/S/U % |
|---|---|---|---|---|
| AAPL | 5 | 50.9% | **17.8%** | 25/51/25 |
| AMZN | 5 | 64.6% | **31.5%** | 18/65/17 |
| GOOG | 5 | 51.1% | **18.1%** | 26/51/23 |
| MSFT | 5 | 97.1% | **63.2%** | 2/97/1 |
| INTC | 5 | 97.6% | **64.1%** | 1/98/1 |
| AAPL/AMZN/GOOG | 20 | 13–25% | 0.0% | 33/33/34 |
| MSFT | 20 | 89.5% | **56.4%** | 6/89/5 |
| INTC | 20 | 91.2% | **57.0%** | 5/91/4 |

- The legacy default was k=5, so **even the small-tick stocks had 18–32% noise labels**, and the "perfectly balanced 33/33/33" classes were an artifact: the true k=5 mix is about half or more STATIONARY.
- At k=20 the small-tick quantiles are real moves (≈ 1e-5), so the noise does not reach their labels; large-tick stocks are still corrupted (56–57%).
- Takeaway for the paper: quantile labeling hides float noise because it always returns balanced classes; checking the label thresholds against the tick size catches it.

### 5.2 Leakage protocols

Launched Wed 2 Dec 22:35 IST (`reports/leakage_ablation.log`): 4 models × {L1, L2} at seed 0, then L0 Transformer-mean. Finished Thu 3 Dec 02:20, no errors. Regenerate with `summarize_results.py --show_val --filter AAPLAMZNGOOG`.

k = 20, AAPL/AMZN/GOOG, macro F1. Val = best validation score under that protocol (also used for early stopping). Test = the shared leak-free test set. L0 rows are 3 seeds except Transformer-mean (1); L1/L2 rows are seed 0.

| Model | L0 val | L0 test | L1 shuffled-rows val | L1 test | L2 random-split val | L2 test |
|---|---|---|---|---|---|---|
| DeepLOB | 0.420 | 0.417 | 0.440 | 0.427 | **0.566** | 0.411 |
| Transformer (last) | 0.444 | **0.433** | 0.438 | 0.424 | 0.511 | 0.413 |
| Transformer (mean) | 0.410 | 0.386 | 0.433 | 0.425 | 0.501 | 0.390 |
| Patch Transformer | 0.439 | 0.431 | 0.424 | 0.422 | 0.513 | 0.426 |

**Findings:**
1. **L2 (random window split) is the dangerous leak.** It inflates validation by +0.09 to +0.16 while test stays at 0.39–0.43.
2. **L2 reverses the ranking.** On L2 validation, DeepLOB looks best by a wide margin (0.566 vs ≤ 0.513). On the leak-free test it is not: leak-free, the Transformer is best and DeepLOB is third. The model with the most capacity to memorize overlapping windows wins the leaky validation.
3. **L1 (shuffled rows) inflates validation only slightly** (+0.001 to +0.014) and degrades nothing dramatically at k=20. Each window is mostly noise, so models fall back to the last row.
4. **Pooling:** mean pooling is far worse than last-token pooling leak-free (0.386 vs 0.433), supporting the October diagnosis.

**First result (DeepLOB, L1, seed 0):** best val 0.440 vs leak-free test 0.427. Leak-free DeepLOB is val 0.420 / test 0.417. So at k=20 with clean labels, shuffling inflates val by only ≈ 0.013, nowhere near the legacy 0.66–0.77. Shuffling alone does not explain the old numbers.

### 5.3 Added: shuffle × noisy-label interaction (queued after 5.2)

**Hypothesis:** the legacy 0.77 needed both bugs. Cumsum rounding noise drifts smoothly along the day, so neighbouring ticks share the same fake UP/DOWN label. Shuffling puts those neighbours in both train and val, where the model can memorize them.

**Test:** a 2×2 on DeepLOB at k=5, seed 0, all on the same rows and features. `make_noisy_label_parquet.py` writes `src/data/LOBSTER_sequential_noisyk5.parquet` with the legacy cumsum labels (per-stock train-fit quantiles). The labels changed on 24–38% of small-tick rows and 71–73% of large-tick rows; the noisy class mix is ≈ 36/26/37.

| | Clean k=5 labels | Noisy k=5 labels |
|---|---|---|
| L0 leak-free | run | run (`-noisy`) |
| L1 shuffled rows | run | run (`-noisy`) |

- Runs after the 5.2 batch, logging to `reports/leakage_ablation_k5.log`.
- `run_leakage_ablation.sh` gains `PARQUET`, `K` and `RUN_TAG`. The new version is staged in `reports/run_leakage_ablation.v2.sh` and copied in when 5.2 ends, because the running script must not be edited.
- **Stocks:** AAPL/AMZN/GOOG, like the rest. The legacy runs also included MSFT/INTC, whose labels are about 72% noise, so this test is conservative.

**Results** (finished Thu 3 Dec 05:49; DeepLOB, k=5, seed 0; test labels are from the same parquet, so noisy-label rows are tested on noisy labels):

| | Clean labels: val / test | Noisy labels: val / test |
|---|---|---|
| L0 leak-free | 0.459 / **0.459** | 0.349 / 0.334 |
| L1 shuffled rows | 0.422 / 0.413 | 0.412 / 0.371 |

- **Hypothesis only partly supported.** Noise + shuffling gives the largest gap here (+0.041), more than shuffling alone (+0.009). But validation reaches only 0.41, nowhere near the legacy 0.66–0.77.
- **Noisy labels alone wreck the task:** leak-free test F1 falls from 0.459 to 0.334, close to chance.
- **Still unexplained:** the legacy 0.77. Remaining legacy differences are MSFT/INTC (≈ 72% noise labels), undersampling, raw unnormalized `mid_price` as a 61st feature (an almost unique time stamp per tick, so shuffled val rows can be located in time), and `evaluate_test_set.py`'s `--min_prob` confidence filter. The raw `mid_price` feature is the most likely candidate.
- **For the paper:** C1 rests on the controlled L1/L2 results and the noise-label table. The legacy 0.77 is project history and is not needed as a claim.
