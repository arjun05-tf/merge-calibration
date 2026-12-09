# Status (9 December 2026)

All runs for the v2 revision are finished.

- Paper v2: `paper/merge_calibration.tex` (self-contained; generated from `merge_calibration_src.tex` and `tables/` by `paper/build.py`), compiled PDF alongside. Two-column, 9 pages including references.
- **To do:** recompile `paper/merge_calibration.pdf`. The abstract, the introduction and the Limitations section were edited after the last compile, so the PDF is out of date. Run `python build.py` in `paper/`, then pdflatex twice.
- Paper v1 kept as `paper/merge_calibration_v1.tex` / `.pdf`.
- What changed and why: `CHANGELOG.md`. Old vs new hypothesis verdicts: `results/v2/hyp_compare.md`.
- 96 fine-tuned checkpoints in total (36 main, 12 small-data, 24 learning-rate variants, 12 LayerNorm, 12 BatchNorm). Checkpoints themselves are not included (they can be regenerated with the scripts).

Order to regenerate v2 numbers: `rerun.py merge main|follow`, `rerun.py train` + `train_norm.py`, `rerun.py merge lr|ln|bn`, `selective_v2.py`, `stats_v2.py`, `stepsize_v2.py`, `stepmatch_v2.py`, `norm_stats.py ln bn`, `reliability.py`, `analyze_v2.py`, then `paper/build.py` and pdflatex twice.
