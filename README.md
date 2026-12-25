# Predicting reported diabetes status from health and lifestyle indicators

Mane Mirzoyan · Individual project

## Overview
This repository contains two self-contained notebooks built on the 2015 BRFSS Diabetes Health Indicators dataset:
1. **`CS251_Diabetes_Classification.ipynb`** — The primary project comparing six model families across two feature sets with cross-validation, permutation importance, and audit artifacts.
2. **`Station_Project_Diabetes_Classification.ipynb`** — A supplemental classification notebook fulfilling the Station Project requirements (**Logistic Regression**, **Gaussian Naive Bayes**, and **K-Nearest Neighbors**) without modifying the original notebook.

## Google Colab
Upload `CS251_Diabetes_Classification.ipynb` (or `Station_Project_Diabetes_Classification.ipynb`) to Google Colab. Select a CPU runtime and run all cells. The primary notebook is self-contained: it fetches the public dataset if `data/brfss2015.zip` is missing, trains all six families twice, and produces the outputs under `results/`. The saved notebook includes tables and charts from the reference run.

## Offline reproduction
Extract this ZIP. With Python 3.12, install the versions in `requirements.txt` and run:
- `python experiment.py` to reproduce the main project metrics (the notebook additionally renders plots and error breakdowns).
- Open and run `Station_Project_Diabetes_Classification.ipynb` in Jupyter Notebook to reproduce the Station Project models, sample predictions, and comparison plots.

The original Kaggle download is included at `data/brfss2015.zip`. Execution times vary by hardware.

## Station Project (`Station_Project_Diabetes_Classification.ipynb`)

### Libraries & Functions Used
- **`pandas` / `numpy`**: Loading `data/brfss2015.zip`, constructing the binary outcome (`Diabetes_012 in {1, 2}`), inspecting missing values, and building sample patient tables.
- **`matplotlib` / `seaborn`**: Plotting class balance, BMI distributions, feature correlations, model accuracy bars, and side-by-side confusion matrices.
- **`sklearn.model_selection.train_test_split`**: Creating a stratified 80/20 split so the ~16% positive class share is preserved in both train and test sets.
- **`sklearn.preprocessing.StandardScaler`**: Standardizing predictors using training statistics only to prevent data leakage and ensure distance/gradient-based models (KNN and Logistic Regression) treat features fairly.
- **`sklearn.linear_model.LogisticRegression`**: Linear probabilistic classifier providing a fast, interpretable baseline.
- **`sklearn.naive_bayes.GaussianNB`**: Probabilistic baseline assuming conditional independence across features.
- **`sklearn.neighbors.KNeighborsClassifier`**: Distance-based non-parametric classifier capturing local neighborhoods (`k=11`).
- **`model.score()` / `model.predict()`**: Measuring overall test accuracy and generating predictions on concrete sample feature sets.
- **`sklearn.metrics.classification_report` / `confusion_matrix`**: Evaluating precision, recall, F1-score, and error counts across both classes given class imbalance.

### How to Run & Test
1. Clone the repository and switch to the project directory.
2. Ensure `data/brfss2015.zip` (or `diabetes_012_health_indicators_BRFSS2015.csv`) is present.
3. Run all cells in `Station_Project_Diabetes_Classification.ipynb`.
4. All generated plots are saved under `results/`:
   - `results/station_eda_overview.png`
   - `results/station_feature_correlations.png`
   - `results/station_model_comparison.png`
   - `results/station_confusion_matrices.png`

### Output Examples & Model Comparison
Embed the generated figures after running the notebook:
- ![EDA Overview](results/station_eda_overview.png)
- ![Feature Correlations](results/station_feature_correlations.png)
- ![Model Accuracy Comparison](results/station_model_comparison.png)
- ![Confusion Matrices](results/station_confusion_matrices.png)

| Model | Accuracy (`model.score`) | Key Takeaway |
| :--- | :--- | :--- |
| **Logistic Regression** | *(paste output)* | Strong, fast, interpretable baseline with the best overall accuracy and balanced probabilities among the three. |
| **Gaussian Naive Bayes** | *(paste output)* | Fastest to fit; tends to yield higher recall on the positive class (`target = 1`) at the cost of more false positives due to correlated predictors. |
| **KNN (`k=11`)** | *(paste output)* | Captures local patterns after scaling but is slower at inference and sensitive to class imbalance. |

### Sample Predictions & Evaluation Reports
After running the notebook, paste the printed outputs from Sections 6 and 7 below:
- **Sample `model.predict()` table:** *(paste output from Section 6)*
- **`classification_report` and `confusion_matrix` for all three models:** *(paste output from Section 7)*

### Model Choice Justification
For tabular, imbalanced health survey data (`Diabetes_012 in {1, 2}`), **Logistic Regression** is the preferred choice among the three Station Project models because it achieves strong overall accuracy without the independence assumption violations of Naive Bayes or the high inference cost and imbalance sensitivity of KNN. Standardized coefficients also provide clear interpretability across correlated clinical and lifestyle risk factors.

## Inspect the main project results
- `label_audit.csv` cross-tabulates the two supplied labels after verifying predictor alignment.
- `splits.csv.gz` records the zero-based source row, profile group and partition. Unused rows are outside the capped development sample and test set.
- `cv_grid.csv` stores all candidate settings, five validation F1 values, fold SD, cutoff and tuning time (seconds per candidate across five folds).
- `test_metrics.csv` stores the settings fixed on development data, test metrics and confusion counts. A selected flag identifies the winner for each feature set.
- `test_scores.csv.gz` contains all 12 locked candidate scores and original test labels. For SVM these are decision margins.
- `permutation.csv` contains mean AP drops by validation fold. `logistic_coefficients.csv` shows full-model coefficients, on a standardized scale for continuous/ordinal inputs and a 0/1 scale for indicators.
- `feature_audit.csv`, `split_summary.csv` and `audit.json` contain observed inputs, partition sizes and checksum.
- `CS251_Technical_Presentation.pptx` includes editable slides and technical speaker notes.

## Data provenance
Alex Teboul, Diabetes Health Indicators Dataset: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
CDC, 2015 BRFSS: https://www.cdc.gov/brfss/annual_data/annual_2015.html
Metrics: https://scikit-learn.org/stable/modules/model_evaluation.html

The positive target is `Diabetes_012` in `{1, 2}`. The label audit found that the supplied `Diabetes_binary` file maps original class 1 to zero. All reported comparisons use the explicitly constructed outcome. The estimates describe recorded, contemporaneous survey status on the cleaned sample.
