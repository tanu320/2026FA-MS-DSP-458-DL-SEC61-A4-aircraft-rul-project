# Aircraft Engine Remaining Useful Life Prediction

An interpretable deep-learning study of NASA C-MAPSS FD001. The project estimates remaining useful life from 30-cycle sensor histories and tests whether temporal attention improves on simpler recurrent pooling strategies.

## Research question

Does learned temporal attention add value beyond a parsimonious CNN-LSTM with last-state pooling, especially near engine failure?

## Key results

| Result | Finding |
|---|---|
| Selected final model | LSTM-last with RUL cap 125 |
| Final-model size | 6,561 trainable parameters |
| Validation RMSE | 15.8 +/- 0.6 cycles across 3 seeds |
| Official-test RMSE | 16.2 +/- 0.7 cycles across 3 seeds |
| Attention comparison | Competitive, but not clearly better than LSTM-last; mean pooling is weaker. |
| Parsimony conclusion | The convolution layer adds no measurable gain over LSTM-last under the declared rule. |

## Reproducible workflow

Run notebooks in order, top to bottom:

1. 01_data_preprocessing_baseline.ipynb - exploration, leakage-safe preprocessing, truncated validation windows, and Ridge baseline.
2. 02_validation_experiments.ipynb - architecture controls, ablations, cap selection, and validation-only locked choices.
3. 03_hidden_layer_analysis.ipynb - probes, attention/masking, convolution behavior, and retained LSTM-last hidden nodes.
4. 04_final_test_evaluation.ipynb - official test evaluation, uncertainty intervals, RUL-bin errors, and noise sensitivity.

The notebooks share rul_project/. Completed runs are cached, so reruns reload completed checkpoints rather than retraining them.

## Project files

| File | Purpose |
|---|---|
| rul_lib.py | Shared data, model, training, checkpointing, metrics, bootstrap, and probing utilities. |
| 01_data_preprocessing_baseline.ipynb | Data preparation and baseline analysis. |
| 02_validation_experiments.ipynb | Model comparison and validation-only selection. |
| 03_hidden_layer_analysis.ipynb | Representation and hidden-layer interpretation. |
| 04_final_test_evaluation.ipynb | Final locked-model evaluation. |
| rul_project/outputs/locked_choices.json | Architecture/cap decisions before test evaluation. |
| rul_project/outputs/*.csv | Validation, test, bin-level, and noise-sensitivity results. |

## Data and setup

The code downloads NASA C-MAPSS automatically on first run. If needed, place train_FD001.txt, test_FD001.txt, and RUL_FD001.txt in rul_project/data/cmapss/.

Use Python with PyTorch, NumPy, pandas, scikit-learn, Matplotlib, SciPy, and Jupyter. CPU is the default for reproducibility. RUL_QUICK=1 is smoke-test mode only; do not use it for report results.

## Evaluation design

- The 80/20 split is by engine, preventing leakage.
- Scaling and feature selection are fitted only on training engines.
- Selection uses fixed, stratified truncated validation windows spanning uncapped RUL 7-150.
- Architecture and cap choices use validation only.
- Official test results use one final window per engine and engine-cluster bootstrap intervals.

## Exporting notebooks

Run all cells and save outputs before exporting. In Jupyter, use File > Download As > HTML, or use nbconvert.

Downloaded data and binary checkpoints are excluded from Git; source, notebooks, configuration, and result tables are versioned.
