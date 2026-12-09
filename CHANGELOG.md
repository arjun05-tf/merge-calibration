# Changelog: v1 → v2

v1 is the earlier "Merging Moves Confidence" preprint, kept as `paper/merge_calibration_v1.tex` and `.pdf`. v2 is "Can a Merged Model Still Ask for Help?" (`paper/merge_calibration.tex`).

## Changes made before any numbers (affect everything)

**0a. Split validation data.** Previously λ and all temperatures were fitted on the same 2,000 validation images. Now validation images 0-999 select λ, and images 1000-1999 fit temperatures and review thresholds.
- Every merge in the main and follow-up studies was rerun.
- The source temperatures T_ft are now also fitted on images 1000-1999.

**0b. New fields stored for every merge:** effective step (projection onto the task's own vector), norm step ratio, and the temperatures used.

## 1. Non-independence in the statistical tests (`stats_v2.py`)

- **Clusters.** Evaluations are now averaged within clusters before testing: (task set × seed) for the main study, and (source type × task set × seed) for the follow-up.
  - Paired differences use sign-flip tests on cluster means.
  - Correlations use permutation tests.
  - Every effect gets a 95% CI from a cluster bootstrap.
- **H2c:** the fine-tuning-length labels are permuted within each cluster.
- **H3 and H4** are computed at the pair × seed level: 18 points per length.
- **Holm correction:** re-applied over the same 23 tests.
- **p-values** are now bounded by the number of draws, so the smallest Holm p is about 1e-4. The v1 values (down to 1e-85) came from treating evaluations as independent.

## 2. H3 reframed for restricted range; widened-range experiment added

- **Within-length correlations (pair × seed):**
  - Checkpoint distance: ρ = 0.46, 0.59, 0.31 for 100, 400, 1600 steps.
  - Cosine: ρ from −0.36 to −0.09.
  - All CIs together span −0.27 to 0.85.
  - Smallest Holm p = 0.08.
  - Old v1 values (evaluation level): |ρ| ≤ 0.16, Holm p ≥ 0.31.
- **New wording:** "no detectable within-length association in the range studied", with the CIs.
- **New experiment:** 1600 steps at learning rates 1e-4 and 1e-3 (24 checkpoints, 36 merges per method). This widens the distance range to 4.96-20.09.
  - ρ = 0.37 [0.10, 0.57], p = 0.007. Exploratory, outside the 23 tests.
  - The effect is non-monotone. Mean ΔECE was 0.029, 0.042 and 0.039 for the three learning rates. Within-learning-rate ρ was 0.78, 0.25 and −0.22.
- **Result is weaker than v1.** Distance now carries a little information over a wide range, so the claim is softened to "poor predictor", not "uninformative".

## 3. Step size vs. method (`stepsize_v2.py`, `stepmatch_v2.py`)

- **Avg is TA at λ = 1/|S|.** It matched TA's curve exactly (residual ~2e-7).
- **TIES and DARE at the same projection as TA:**
  - TIES: −0.009 [−0.014, −0.005].
  - DARE: +0.006 [+0.003, +0.009].
  - Both p < 0.001.
  - These offsets are small next to the 0.074-0.078 difference between Avg and the tuned merges.
- **Regression:** a cubic in the projection gives R² = 0.35; adding the method gives 0.43 (p < 0.001). The norm ratio alone gives R² = 0.16.
- **Verdict:** a partial collapse, not a full one. The paper is reframed to "the direction is set mainly by the effective step size, and accuracy tuning selects small steps", and the residual method offsets are stated explicitly. The new Figure 3 plots the shift against the step size.

## 4. Sign vs. direction in the abstract and conclusion

- **Old abstract:** "underconfident in 94% of evaluations … this holds whether the sources start under- or overconfident".
- **New abstract:**
  - The direction of the shift holds across source types.
  - The underconfidence share (93% in v2) is attributed to standard, underconfident sources only.
  - With overconfident sources, tuned merges end close to calibrated: TA pairs at g = +0.022.

## 5. Confirmatory / exploratory split

- **Section 3 and Limitations** now state that the follow-up reuses the 1600-step checkpoints as its standard sources.
- **H7 reworded** to "predicts … better than the majority baseline".
- **H7 now reported by subset:**

| Subset | Rule accuracy | Majority baseline | Unadjusted p |
|---|---|---|---|
| Main study | 73.4% | 71.0% | 0.018 |
| Follow-up, standard sources | 73.5% | 70.5% | 0.22 |
| Follow-up, small-data sources (confirmatory) | 79.5% | 79.2% | 0.34 (Holm 0.83) |

- **Verdict changed: supported → not supported.**
- The v1 figure (75.6% vs 57.9%) pooled subsets with opposite base rates. Reusing T_ft helps in 71% of main-study cases and hurts in 79% of small-data cases, so the pooled majority baseline was artificially low.

## 6. How much of H4 is mechanical

- **Partial Spearman** of confidence drop vs ΔECE, controlling for accuracy drop (all tuned pairs): 0.82 [0.69, 0.90]. The accuracy drop alone gives ρ = 0.55.
- **Small-data follow-up:**
  - Cluster ρ = 0.36 [−0.13, 0.74].
  - Partial correlation = −0.33.
  - The predictor does not transfer to overconfident sources.
- **Clustered H4:** ρ = 0.50, 0.55, 0.76. Only the 1600-step test survives Holm (p = 0.0025; the others 0.14 and 0.08).
- **Verdict changed: supported → partly supported.**

## 7. Normalisation-layer control (new Section 5.5, Table 7)

**LayerNorm** (12 checkpoints, pairs, 4 methods):
- Direction survives:
  - Avg shift: +0.040 [0.028, 0.051].
  - Tuned shift: −0.030 [−0.036, −0.024].
- Feature-norm ratio is 1.02-1.07, so feature shrinkage is not the mechanism here. The mechanism text was revised accordingly.

**BatchNorm**, with statistics recomputed after merging (12 checkpoints):
- **The directional effect disappears.** Every method becomes overconfident:
  - Avg shift: +0.060.
  - Tuned shift: +0.070 [0.063, 0.077].
- Accuracy tuning picked long steps here (mean projection 0.36-0.61; TA λ = 0.57).
- DARE took the shortest step but shifted most (+0.087), so in this variant step size does not order the methods.
- This is now stated in the abstract and in Limitations.

## 8. Smaller fixes

- **Units.** "Percentage points (pp)" is defined once in Section 4 and used throughout.
- **69-86% citation.** It cited Table 6, which did not contain those numbers. The main table now has an "Up" column (v2: 67-92%).
- **Table 6 (follow-up)** now includes the four-task rows. TA four-task: 0.063 → 0.046 with NLL-λ.
- **Split validation** (see 0a); H5, H6 and H7 were rerun on it:
  - H5: refit-T ECE 0.018-0.024 → 0.022-0.025. Median share of ΔECE removed: 112% → 105%. Still supported.
  - 100-label refit: 0.031-0.042 → 0.024-0.030.
  - H6: ECE change −0.0055 → −0.006 [−0.009, −0.004] on 42 clusters. Cells: 9 lower, 0 higher, 3 unchanged (v1: 9 lower, 1 higher by 0.0003, 2 unchanged). Mean accuracy cost: 0.06 pp (v1: 0.06). Single-evaluation worst case: −3.2 pp, which is now reported.
- **Search sentence** moved to a footnote.
- **References.** All 19 v1 references were checked against arXiv and publisher pages.
  - Error fixed: Ilharco et al. (2023) was missing the author Suchin Gururangan.
  - Added page numbers from PMLR/NeurIPS where available.
  - Confirmed Hu et al. (ACL Findings 2026, pp. 42405-42422), Cho et al. (arXiv:2610.33483) and Gu et al. (arXiv:2605.13030).
  - New reference: Geifman & El-Yaniv (NeurIPS 2017), checked.
  - Nothing remains unconfirmed.

## Added beyond the request (dida tailoring)

- **New title and framing:** human-in-the-loop routing.
- **New Section 5.6 and Table 8:** a review threshold set for a 2% error target on the source model is reused on the merged model.
  - At 1600 steps it broke the target for every method: 11.1% error for Avg, 5.1-5.3% for the tuned methods.
  - A refit temperature with the old threshold still gave 5.8-6.5% error.
  - A threshold refit on the merged model restored 1.6-1.9% error, but automation fell from 74.5% to 25-31%.
  - Exploratory and descriptive; not among the 23 tests.

## Main-table changes (main study, v1 → v2)

Tuned-merge numbers moved slightly because λ is now chosen on half the validation data:
- ECE range: 0.051-0.059 → 0.051-0.063. Four-task TIES went from 0.059 to 0.063.
- NLL increase: 63-106% in both versions.
- Averaging is unchanged (fixed λ).

Run time: 2 CPU cores, about 12 hours in total.
