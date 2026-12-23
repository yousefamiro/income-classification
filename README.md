# Income Classification

A machine learning project that predicts whether a person earns above or below 50K a year, from census-style data.

## Dataset

`train_data.csv`, one row per person, with these columns: age, workclass, fnlwgt, education, education-num, marital-status, occupation, relationship, race, sex, capital-gain, capital-loss, hours-per-week, native-country and the Income label.

The data file is not included in this repository. Put it next to the notebook before running it.

## What the notebook does

1. Cleaning: strips whitespace from the text columns, replaces `?` with `Unknown`, and drops the 24 duplicate rows.
2. EDA: income class balance, age vs income, education vs income, and a correlation heatmap after preprocessing.
3. Encoding: `OrdinalEncoder` for the categorical columns and `LabelEncoder` for Income. `education` is dropped because `education-num` carries the same information. The encoders are saved with joblib so test data can be transformed the same way.
4. Split and scaling: 80/20 stratified split, `MinMaxScaler` fitted on the training set only, then SMOTE on the training set to balance the classes.
5. Models: Logistic Regression, SVM with linear, poly and rbf kernels, Decision Tree and Random Forest.
6. Comparison: a table and a bar chart of accuracy, precision, recall and F1 for every model.

## Results

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Random Forest | 0.8508 | 0.6613 | 0.7806 | 0.7160 |
| Decision Tree | 0.8317 | 0.6187 | 0.7864 | 0.6925 |
| Logistic Regression | 0.7774 | 0.5258 | 0.7742 | 0.6263 |
| SVM (linear) | 0.7683 | 0.5124 | 0.7889 | 0.6213 |
| SVM (poly) | 0.6999 | 0.4337 | 0.8036 | 0.5634 |
| SVM (rbf) | 0.6543 | 0.3951 | 0.8195 | 0.5332 |


![Model comparison](charts/model_comparison.png)

Random Forest gives the best accuracy and F1. The SVM kernels trade precision for recall: they catch more of the high earners but raise more false alarms.

### Confusion matrices

Random Forest:

![Random Forest confusion matrix](charts/rf_confusion.png)

Logistic Regression:

![Logistic Regression confusion matrix](charts/logreg_confusion.png)

### Decision tree

![Decision tree](charts/decision_tree.png)

## How to run

```
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib
```

Put `train_data.csv` next to the notebook and run it top to bottom, in Jupyter or Google Colab.
