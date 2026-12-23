# Credit card fraud detection

Detecting fraud in card transactions where only 0.17% of cases are fraud. The project compares a
random forest, XGBoost and a small neural network, and a soft-voting ensemble of the three.

## Dataset

- **Source:** [Kaggle credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
  (ULB Machine Learning Group). The same data is on OpenML as dataset 1597.
- **Size:** 284,807 transactions, 492 of them fraud (0.17%).
- **Features:** V1 to V28 (PCA components) and Amount. The Kaggle copy also has Time.

The data is not in this repository. Download `creditcard.csv` and put it in `data/`.

## Results

### Tuned rerun with a validation split (December 2026)

`tune_and_evaluate.py` splits the data 60% train, 20% validation and 20% test (stratified, seed 42):

1. Each model is tuned with a grid search, using 3-fold cross-validation on the training set only
   and average precision as the score.
2. Each model's decision threshold is chosen on the validation set, by best F1.
3. The test set (56,962 transactions, 98 frauds) is scored once, at the end.

| Model | Settings tried | Test F1 | Precision | Recall | Frauds caught (of 98) | False alarms |
|---|---|---|---|---|---|---|
| Random forest | 12 | 0.837 | 0.837 | 0.837 | 82 | 16 |
| **XGBoost** | 12 | **0.856** | 0.899 | 0.816 | 80 | 9 |
| Neural network (scikit-learn MLP) | 4 | 0.806 | 0.828 | 0.786 | 77 | 16 |
| Ensemble (soft voting) | n/a | 0.838 | 0.830 | 0.847 | 83 | 17 |

Best settings found:

- Random forest: `class_weight="balanced"`, `max_depth=None`, `min_samples_leaf=3` (150 trees)
- XGBoost: `max_depth=5`, `learning_rate=0.1`, `scale_pos_weight=10` (300 trees)
- Neural network: hidden layers `(64, 32)`, `alpha=0.001`

On this split, tuned XGBoost alone is the best model. It also had the best F1 on the validation set
(0.859, against 0.831 for the ensemble), so it would have been picked before the test set was scored. The ensemble catches three more frauds than
XGBoost but raises nearly twice as many false alarms, so it does not improve F1.

This run used the OpenML copy of the data, which has no Time column. The full output is in
`results/tuned_results.json` and the chart is `results/tuned_results.png`.

![Tuned results](results/tuned_results.png)

### Original run (August 2025)

The first version used an 80/20 split and fixed model settings. The saved charts
(`final_ensemble_comparison.png`, `multi_model_comparison_tf_free.png`) show these results on the
same 56,962 test transactions:

| Model | Test F1 | Frauds caught (of 98) | False alarms |
|---|---|---|---|
| Random forest | 0.735 | 83 | 45 |
| XGBoost | 0.808 | 82 | 23 |
| Neural network | 0.845 | 79 | 10 |
| Ensemble (soft voting), threshold 0.62 | 0.862 | 81 | 9 |

The ensemble's threshold in that run was chosen on the test set, so its 0.862 is optimistic. The
December 2026 rerun above is the figure to rely on.

An earlier version of this README listed different numbers for this run. They did not match the
saved charts and have been removed.

## Running it

```bash
pip install pandas numpy matplotlib scikit-learn xgboost joblib
python tune_and_evaluate.py data/creditcard.csv
```

The tuned run takes about 20 minutes on 8 cores.

## Files

| File | What it is |
|---|---|
| `tune_and_evaluate.py` | Grid searches, validation-set thresholds and the single test evaluation |
| `results/` | Output of the tuned run |
| `credit_card_fraud_eda.py`, `first_look.ipynb`, `Day_2_IMP.ipynb` | Exploratory analysis and early notebooks |
| `Rand_ISO_EDA.py`, `Rand_ISO_Forest.py`, `V2_Rand_Iso_EDA.py`, `Forest_Visualisation.py` | Random forest and isolation forest from the original run |
| `Neura_EDA.py` | Neural network from the original run |
| `Multi_model_EDA.py` | Original ensemble and model comparison |
| `*.pkl` | Models saved by the original run |
| `*.png` | Charts from the original run |

The original scripts expect the data in `./data/` and the saved models in `./models/`. The saved
models in this repository sit in the top folder, so move them into `models/` before running those
scripts. `Multi_model_EDA.py` also loads a `scaler.pkl` that was never committed, so it cannot be
rerun as it stands. `tune_and_evaluate.py` needs none of the saved models.

## Limits

- One dataset and one random split. A different split would move the scores by a few frauds either
  way, because the test set has only 98.
- The features are anonymised PCA components, so nothing here says why a transaction is flagged.
- The transactions cover two days in 2013. Nothing here tests how the models hold up over time.
