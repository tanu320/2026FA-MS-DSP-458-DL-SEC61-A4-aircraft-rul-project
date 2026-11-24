# Aircraft RUL (C-MAPSS FD001) — clean experiment pipeline

Research question: does temporal attention add value beyond a parsimonious CNN–LSTM with
last-state pooling, particularly on late-life windows?

## Files
| File | Purpose |
|---|---|
| `rul_lib.py` | All shared code (data, model, training, metrics, bootstrap, probes). Printed in full in the appendix of notebook 01 so it appears in the HTML. |
| `01_data_preprocessing_baseline.ipynb` | EDA, leakage-free preprocessing, selection set, Ridge baseline |
| `02_validation_experiments.ipynb` | Pooling controls, ablations, cap choice, parsimony rule → writes `locked_choices.json` |
| `03_hidden_layer_analysis.ipynb` | Probes, attention analysis, masking, conv weights vs permutation importance, LSTM PCA |
| `04_final_test_evaluation.ipynb` | One official test evaluation, bins, bootstrap, noise sensitivity |

## How to run (Colab or local)
1. Put all five files in one folder (in Colab: upload them to `/content`).
2. Run notebooks **01 → 02 → 03 → 04 in order**, each top to bottom. They share the `rul_project/` folder next to the notebooks (data, checkpoints, results).
3. Runs are cached: if the session disconnects, re-run the notebook and finished models are reloaded, not retrained.
4. If the NASA download is blocked, place `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` in `rul_project/data/cmapss/`.
5. Expect roughly 25–60 min total on a CPU for notebook 02 (about 24 trained models × up to 50 epochs); the others take a few minutes. The code defaults to CPU for reproducibility.

## Export for submission
`jupyter nbconvert --to html 01_data_preprocessing_baseline.ipynb` (repeat for 02, 03, 04), or File → Download → .html if your environment offers it. Run all cells first so the outputs are saved in the file.

## Notes
* Do not set `RUL_QUICK=1` for real results (3-epoch smoke-test mode only).
* The notebooks contain no pre-computed results. Every number in your report must come from your own run.
* Selection rules (parsimony, cap) are declared in the notebook text before results are shown; do not change them after seeing test results.
