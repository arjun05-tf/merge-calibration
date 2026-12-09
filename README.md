# merge-calibration

Code, raw results and paper source for **"Merging Moves Confidence: A Controlled Study of Calibration in Weight-Space Model Merging"** (Arjun Vinod Patil, IU International University of Applied Sciences, Berlin).

The study asks what weight-space model merging (weight averaging, Task Arithmetic, TIES, DARE) does to the calibration of the merged model on each source task, whether checkpoint geometry predicts the damage, and how to repair it. Everything runs on a CPU.

## Layout

```
code/            all experiment and analysis scripts
results/v1/      raw results and printed outputs behind the current paper (paper/merge_calibration.tex)
results/v2/      raw results and analysis outputs of the revision (v2), complete
paper/           v2 paper (merge_calibration.tex, self-contained), its source + tables/, figures, PDFs; v1 kept as *_v1
STATUS.md        what is finished and how to regenerate it
CHANGELOG.md     every change from v1 to v2 with old and new numbers
```

## Requirements

Python 3, PyTorch (CPU), NumPy, SciPy, Matplotlib. The data are MNIST and Fashion-MNIST in their original `.gz` files, placed in `data/` as `mnist-<file>.gz` and `fashion-<file>.gz` (the path is set in `code/common.py`).

## Pipeline used for the current paper (v1)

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

## Revision pipeline (v2)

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

`lane_a.sh` and `lane_b.sh` (earlier: `run_all.sh`, `run_b.sh`, `after_main.sh`) chain these steps; every step skips outputs that already exist, so the chain can be restarted after an interruption.
