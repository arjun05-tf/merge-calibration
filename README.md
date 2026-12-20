# merge-calibration

Code, raw results and paper source for **"Can a Merged Model Still Ask for Help? Calibration and Human-Review Routing after Weight-Space Model Merging"** (Arjun Vinod Patil, IU International University of Applied Sciences, Berlin). Paper: [`paper/merge_calibration.pdf`](paper/merge_calibration.pdf).

## In two minutes

Many applied systems fine-tune one backbone per task, auto-accept confident predictions and send the rest to a person. Model merging (weight averaging, Task Arithmetic, TIES, DARE) can replace several fine-tuned models with one. Merging is tuned for accuracy, though, while the review threshold depends on confidence. This study measures what merging does to calibration and to that threshold, in a controlled CPU-scale setup: 4 image tasks, 96 fine-tuned checkpoints, 3 seeds, and cluster-level tests with Holm correction.

- **Every merge method raised ECE**, from 0.028 to 0.051-0.063.
- **Averaging gains confidence; accuracy-tuned merges lose it.** This holds for under- and overconfident sources alike.
- **Within pairwise merges the step size along the task vectors largely explains that split**, but it is not a general law: four-task averaging and pairwise Task Arithmetic reach the same effective step (0.287 vs 0.263) and shift confidence in opposite directions (+0.053 vs -0.023).
- **A review threshold carried over from the fine-tuned model broke its 2% error target after every merge** (5.1-11.1% error). Refitting the temperature did not fix it. Only a threshold re-derived on the merged model did, and automation fell from 74.5% to 25-31%.
- **Checkpoint distance and cosine are poor predictors** of the damage.
- **Limits:** the direction held with LayerNorm but not with BatchNorm with recomputed statistics. The tasks are small (MNIST and Fashion-MNIST variants, a 126k-parameter CNN).

## Layout

```
code/            all experiment and analysis scripts
results/v1/      raw results and printed outputs behind the v1 paper
results/v2/      raw results and analysis outputs behind the current (v2) paper
paper/           v2 paper (merge_calibration.tex, self-contained), its source + tables/, figures, PDFs; v1 kept as *_v1
STATUS.md        what is finished and how to regenerate it
CHANGELOG.md     every change from v1 to v2 with old and new numbers
```

## Setup

Requirements: Python 3, PyTorch (CPU), NumPy, SciPy, Matplotlib.

Data: MNIST and Fashion-MNIST in their original `.gz` files, renamed with a `mnist-` / `fashion-` prefix and placed in `data/`:

```
data/mnist-train-images-idx3-ubyte.gz    data/fashion-train-images-idx3-ubyte.gz
data/mnist-train-labels-idx1-ubyte.gz    data/fashion-train-labels-idx1-ubyte.gz
data/mnist-t10k-images-idx3-ubyte.gz     data/fashion-t10k-images-idx3-ubyte.gz
data/mnist-t10k-labels-idx1-ubyte.gz     data/fashion-t10k-labels-idx1-ubyte.gz
```

By default `data/` and the checkpoint folders (`ckpt2/`, `ckpt_ln/`, `ckpt_bn/`) sit in the repository root. Set `DATA_DIR` and `EXP_DIR` to use other locations. Run every script from `code/`. Checkpoints are not included; the training scripts regenerate them.

Quick check that needs no data: `cd code && python common.py`, which prints `ok`.

## v1 pipeline

| Step | Script | Output | Time (2 CPU cores) |
|---|---|---|---|
| Self-checks | `python common.py` | prints `ok` | seconds |
| Pretrain base, fine-tune 36 checkpoints | `python train.py` | `ckpt2/` | ~30 min |
| Main study: 252 merges | `python merge.py` | `results.json` | ~2 h |
| Tables, correlations, Figures 2-3 | `python analyze.py` | `analysis_output.txt`, `summary.json` | ~1 min |
| Follow-up: small-data sources, finer lambda grid, NLL selection | `python phase2.py` | `phase2.json` | ~1.5 h |
| Follow-up tables | `python phase2_analyze.py` | `phase2_output.txt` | seconds |
| Hypothesis tests H1-H8 (Holm) | `python hyp.py` | `hyp_output.txt`, `hyp_results.json` | seconds |
| Reliability diagrams (Figure 4) | `python reliability.py` | `reliability.json` | ~8 min |

## v2 pipeline (current paper)

| Step | Script | What it changes |
|---|---|---|
| Reruns with split validation | `python rerun.py merge main` / `merge follow` | lambda chosen on validation images 0-999, temperatures fitted on 1000-1999; stores effective step size and projection for every merge |
| Extra checkpoints | `python rerun.py train`, `python train_norm.py` | learning-rate variants (1e-4, 1e-3) at 1600 steps; LayerNorm and BatchNorm CNNs |
| Extra merges | `python rerun.py merge lr` / `merge ln` / `merge bn` | wider within-length distance range; normalisation-layer control (BatchNorm statistics recomputed after merging) |
| Clustered statistics | `python stats_v2.py` | tests at the (task set, seed) cluster level, bootstrap CIs, Holm over 23 tests, H7 by subset, partial correlation for H4 |
| Step-size test | `python stepsize_v2.py`, `python stepmatch_v2.py` | is the confidence shift set by effective step size rather than by method; TIES/DARE vs TA at matched step |
| Normalisation tests | `python norm_stats.py ln bn` | cluster tests of the shift for LayerNorm and BatchNorm |
| Tables and figures | `python analyze_v2.py`, `python reliability.py` | writes `paper/tables/*.tex` and the figures; then `python paper/build.py` |
| Human-review routing | `python selective_v2.py` | auto-accept threshold set on the source model, then reused on the merged model: realised error and automation rate |
| Per-task and four-task checks | `python extra_v2.py` | does the shift hold per task, and does the step-size account extend to four-task merges (`results/v2/extra_v2.json`) |
| Effective-step check | `python check_projection.py` | checks the closed form of the effective step for Avg/TA against every stored projection (864 merges, max error 2e-6; `results/v2/projection_check.json`) |

Regenerated v2 outputs are written to `code/results_v2/`. The copies used for the paper are in `results/v2/`.

`lane_a.sh` and `lane_b.sh` chain the v2 steps. `run_all.sh`, `run_b.sh` and `after_main.sh` are the older v1 chains. Every step skips outputs that already exist, so a chain can be restarted after an interruption.

## History

The research was carried out before this repository existed. The repository was created on 9 December 2026 from the finished local files. The early commits group those files by stage, but their dates are the import date, not the dates the work was done. `CHANGELOG.md` records how v1 became v2, with the old and new numbers. Later commits are ordinary edits.

## Citation

```bibtex
@misc{patil2026merged,
  author       = {Patil, Arjun Vinod},
  title        = {Can a Merged Model Still Ask for Help? Calibration and Human-Review Routing after Weight-Space Model Merging},
  year         = {2026},
  howpublished = {\url{https://github.com/arjun05-tf/merge-calibration}},
  note         = {Preprint}
}
```
