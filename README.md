# Heart Disease Prediction

Predicting the presence of heart disease from patient health indicators, and comparing four
classification models: Logistic Regression, KNN, Random Forest and XGBoost.

## What this project does
- Cleans the data (treats impossible zero values in `Cholesterol` and `RestingBP` as missing, removes duplicates)
- Explores the data: target balance, correlations, disease rate by category
- Builds one preprocessing pipeline (median imputation, scaling, one-hot encoding) so that nothing from the
  test set leaks into training
- Trains four models and compares them with accuracy, precision, recall, F1 and ROC-AUC on a 20% hold-out set,
  plus 5-fold cross-validated F1 on the training set
- Saves charts and a results table to `outputs/`

## Tech stack
Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn

## How to run
```bash
pip install -r requirements.txt
# place heart.csv in data/ (see data/README.md)
python src/heart_disease_prediction.py --data data/heart.csv
```

## Results
_Run the script and paste your own results here, for example the table from `outputs/model_comparison.csv`
and one or two charts from `outputs/`._

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| _fill in after running_ | | | | |

## Key takeaways
_Write 3-4 bullet points in your own words: which model performed best, which features mattered most,
and why recall matters in a medical setting._

## Limitations
Small dataset, single hold-out split, no hyperparameter tuning, not for clinical use.
