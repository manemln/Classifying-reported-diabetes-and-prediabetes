# CS251 · Predicting reported diabetes status from health and lifestyle indicators

Mane Mirzoyan · Individual project

## Google Colab
Upload CS251_Diabetes_Classification.ipynb to Google Colab. Select a CPU runtime and run all cells. The notebook is self-contained. It fetches the public dataset if data/brfss2015.zip is missing, trains all six families twice, and produces the outputs under results/. The saved notebook includes tables and charts from the reference run.

## Offline reproduction
Extract this ZIP. With Python 3.12, install the versions in requirements.txt and run python experiment.py in this directory. The original Kaggle download is included at data/brfss2015.zip. The script reproduces the main metrics. The notebook additionally renders plots and error breakdowns. Execution times vary by hardware.

## Inspect the results
- label_audit.csv cross-tabulates the two supplied labels after verifying predictor alignment.
- splits.csv.gz records the zero-based source row, profile group and partition. Unused rows are outside the capped development sample and test set.
- cv_grid.csv stores all candidate settings, five validation F1 values, fold SD, cutoff and tuning time (seconds per candidate across five folds).
- test_metrics.csv stores the settings fixed on development data, test metrics and confusion counts. A selected flag identifies the winner for each feature set.
- test_scores.csv.gz contains all 12 locked candidate scores and original test labels. For SVM these are decision margins.
- permutation.csv contains mean AP drops by validation fold. logistic_coefficients.csv shows full-model coefficients, on a standardized scale for continuous/ordinal inputs and a 0/1 scale for indicators.
- feature_audit.csv, split_summary.csv and audit.json contain observed inputs, partition sizes and checksum.
- CS251_Technical_Presentation.pptx includes editable slides and technical speaker notes.

## Data provenance
Alex Teboul, Diabetes Health Indicators Dataset: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
CDC, 2015 BRFSS: https://www.cdc.gov/brfss/annual_data/annual_2015.html
Metrics: https://scikit-learn.org/stable/modules/model_evaluation.html

The positive target is Diabetes_012 in {1, 2}. The label audit found that the supplied Diabetes_binary file maps original class 1 to zero. All reported comparisons use the explicitly constructed outcome. The estimates describe recorded, contemporaneous survey status on the cleaned sample.
