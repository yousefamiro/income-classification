# Income Classification

A machine learning project in Python that predicts whether a person earns more or less than 50K a year from census-style data about them: age, work class, education, occupation, hours worked, capital gains and losses, and similar columns. The notebook cleans the data, explores it, encodes it, balances the classes with SMOTE, trains six classifiers, and compares them on accuracy, precision, recall and F1.

The work is in one Jupyter notebook, `income_classification.ipynb`, with ten cells. The four charts in `charts/` are exported from the plots the notebook draws.

## The data

The notebook reads `train_data.csv` from the same folder. That file is not included in this repository, so the notebook cannot run until it is put next to it.

Each row is one person. The columns the notebook uses are `age`, `workclass`, `fnlwgt`, `education`, `education-num`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `capital-gain`, `capital-loss`, `hours-per-week`, `native-country` and `Income`. `Income` is the label, with two values, `<=50K` and `>50K`. The other columns are the features: some numeric, some text categories.

## Step by step through the notebook

### Cell 1: imports and loading

Imports `pandas` and `numpy` for the data, `matplotlib` and `seaborn` for the plots, `joblib` for saving the encoders and the scaler, the encoders and the scaler from scikit-learn, `train_test_split`, and `SMOTE` from `imblearn`.

Then it loads the CSV and cleans it in three passes.

`df.columns = df.columns.str.strip()` removes stray spaces from the column names, which would otherwise make a column called ` age` unreachable as `age`. A loop then does the same to the values of every text column, because the raw file has leading spaces on many of the category values, and `" Male"` and `"Male"` would otherwise be treated as two different categories.

A second loop replaces `?` with `Unknown` in any text column that contains it. The raw data uses `?` to mean a missing value, and turning it into a real category means the encoder handles it like any other value instead of producing a null that has to be dropped or filled later.

It then prints how many duplicate rows exist, which is 24, and drops them with `df.drop_duplicates()`. Duplicates would give the same person more weight in training and would leak between the training and validation halves if one copy landed in each.

### Cell 2: exploratory analysis and outliers

Six plots, each answering a question about the data before any model is trained.

A count plot of `Income` shows how imbalanced the two classes are. A box plot of `age` against `Income` shows whether older people earn more. A count plot of `education` split by `Income` shows which education levels are common among high earners. A box plot of `hours-per-week` against `Income` shows the same for working hours. A horizontal count plot of `occupation` split by `Income` shows which jobs concentrate the high earners. A count plot of `sex` split by `Income` shows the split by gender.

The same cell then handles outliers with IQR clipping, on `fnlwgt` and `age` only. For each of those two columns it computes the first and third quartiles, the interquartile range, and the limits at 1.5 IQR below the first quartile and above the third, then clips every value into that range with `df[col].clip(...)`. Clipping rather than deleting keeps every row while stopping a handful of extreme values from stretching the scale. `capital-gain` and `capital-loss` also have extreme values but are left alone.

### Cell 3: encoding, dropping a column, and the correlation heatmap

Seven text columns are converted to numbers with `OrdinalEncoder`: `workclass`, `marital-status`, `occupation`, `relationship`, `race`, `sex` and `native-country`. Each distinct category becomes an integer, and the same mapping is applied to every row.

The label is converted separately with `LabelEncoder`, which produces a new column `Income_encoded`. Because the encoder sorts the two labels alphabetically, `<=50K` becomes 0 and `>50K` becomes 1, so 1 is the positive class in every metric that follows.

`education` is dropped because `education-num` already holds the same information as a number, and `Income` is dropped because `Income_encoded` replaces it. Keeping both would give the model the same fact twice and would leave the text label in the feature matrix.

Both encoders are saved with `joblib.dump` to `ordinal_encoder.joblib` and `label_encoder.joblib`, so that any later data can be transformed with exactly the same mapping instead of a new one fitted on different rows.

The cell ends with a correlation heatmap of the numeric frame, upper triangle masked, with the values printed in each cell. It is there to show which features move with the label and which features move with each other.

### Cell 4: split, scaling, SMOTE, and saving the processed data

`X` is everything except `Income_encoded` and `y` is `Income_encoded`. `train_test_split` with `test_size=0.2`, `stratify=y` and `random_state=42` makes an 80/20 split in which both halves keep the same class ratio. Stratifying matters here because the classes are uneven; without it a random split could leave the validation half with a different balance and make the metrics harder to compare.

The six numeric columns, `age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss` and `hours-per-week`, are scaled to 0 to 1 with `MinMaxScaler`. The scaler is fitted on the training half only and then applied to the validation half, which is the point of doing the scaling after the split: fitting on the whole frame would let information from the validation rows into the training process.

The scaler is saved with `joblib.dump` to `minmax_scaler.joblib` for the same reason as the encoders.

`SMOTE(random_state=42)` is then applied to the training half only, which produces a balanced training set by generating synthetic rows for the smaller class. The validation half is left untouched, because balancing it would make the metrics meaningless: it has to look like real data, not like a balanced sample.

Finally the cell writes four files, `X_train_smote.csv`, `y_train_smote.csv`, `X_val.csv` and `y_val.csv`, and prints a confirmation.

### Cell 5: model imports and the results list

Imports the four model classes, the metric functions and the confusion matrix display, and creates `results_list`, an empty list that every model appends one row to. Keeping one shared list is what makes the comparison table in the last cell possible.

### Cell 6: Logistic Regression

Trains `LogisticRegression(max_iter=2000, solver='lbfgs', C=10, random_state=42)` on the SMOTE-balanced training data. `max_iter` is raised to 2000 because the default of 100 stops before the solver converges on this many rows and columns, and the higher `C` weakens the regularisation compared with the default of 1.0.

It predicts on the validation half, computes accuracy, precision, recall and F1, appends them to `results_list`, prints the four numbers and the full `classification_report`, and draws the confusion matrix with the labels `<=50K` and `>50K`.

### Cell 7: SVM with three kernels

Loops over `linear`, `poly` and `rbf`. For each kernel it trains `SVC(kernel=kernel, C=1.0, random_state=42)` on the balanced training data, predicts on the validation half, computes the same four metrics, appends a row named `SVM (linear)`, `SVM (poly)` or `SVM (rbf)`, and prints the numbers with the classification report.

The three kernels are there to compare how much a non-linear boundary helps on this data. The default `gamma` of `scale` is used throughout, and the polynomial degree is the scikit-learn default.

### Cell 8: Decision Tree

Trains `DecisionTreeClassifier(max_depth=10, random_state=42)` on the balanced data. The depth limit stops the tree from growing until every training row is isolated, which is what an unlimited tree does on data like this and what makes it memorise instead of generalise.

It predicts on the validation half, records the same four metrics, prints the report, and draws the tree with `plot_tree` limited to the first three levels, with the feature names and the class names, so the top of the tree can be read on screen. The plot is only a picture of the first three levels; the trained tree goes deeper.

### Cell 9: Random Forest

Trains `RandomForestClassifier(n_estimators=300, max_depth=20, min_samples_split=5, random_state=42, n_jobs=-1)`: 300 trees, each allowed to go 20 levels deep, a node is only split if it holds at least 5 samples, and `n_jobs=-1` uses every core. It predicts on the validation half, records the metrics, prints the report and draws the confusion matrix.

### Cell 10: the comparison

Builds a DataFrame from `results_list`, sorts it by F1 score with the best model first, and prints the table with four decimal places. It then reshapes the table with `melt` and draws a grouped horizontal bar chart with one bar per metric per model, which is the `model_comparison.png` chart in this repository.

Sorting by F1 rather than by accuracy is deliberate: with an uneven class split, accuracy alone rewards a model that mostly predicts the majority class, while F1 balances precision and recall on the minority class.

## The models and their settings

| Model | Settings |
| --- | --- |
| Logistic Regression | `max_iter=2000`, `solver='lbfgs'`, `C=10`, `random_state=42` |
| SVM (linear) | `kernel='linear'`, `C=1.0`, `random_state=42`, default gamma |
| SVM (poly) | `kernel='poly'`, `C=1.0`, `random_state=42`, default degree and gamma |
| SVM (rbf) | `kernel='rbf'`, `C=1.0`, `random_state=42`, default gamma |
| Decision Tree | `max_depth=10`, `random_state=42` |
| Random Forest | `n_estimators=300`, `max_depth=20`, `min_samples_split=5`, `random_state=42`, `n_jobs=-1` |

All six are trained on the SMOTE-balanced training half and scored on the untouched validation half, which holds 6,508 rows: 4,940 of class 0 (`<=50K`) and 1,568 of class 1 (`>50K`).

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

Random Forest is the best model on accuracy, precision and F1, and the Decision Tree is close behind. The SVM kernels go the other way: recall rises from 0.79 to 0.82 as the kernel gets more flexible, while precision falls from 0.51 to 0.40 and accuracy drops to 0.65. In other words they find more of the high earners but also flag many more people who do not earn that much, and the trade is not worth it on F1.

The per-class numbers from the Random Forest classification report: for the `<=50K` class, precision 0.93, recall 0.87 and F1 0.90 on 4,940 rows; for the `>50K` class, precision 0.66, recall 0.78 and F1 0.72 on 1,568 rows. So it catches about 78% of the high earners, and about two out of every three people it flags as high earners really are.

![Random Forest confusion matrix](charts/rf_confusion.png)

Logistic Regression for comparison:

![Logistic Regression confusion matrix](charts/logreg_confusion.png)

The top three levels of the Decision Tree:

![Decision tree](charts/decision_tree.png)

## How to run it

You need Python 3 with these packages:

```
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib
```

Then:

1. Put `train_data.csv` in the same folder as the notebook. Without it the first cell fails with a file-not-found error.
2. Open `income_classification.ipynb` in Jupyter or upload it to Google Colab.
3. Run all cells from top to bottom. The order matters: each cell uses the frame the previous one left behind, and the models need the arrays built in cell 4.

The run writes seven files into the working folder: `ordinal_encoder.joblib`, `label_encoder.joblib`, `minmax_scaler.joblib`, `X_train_smote.csv`, `y_train_smote.csv`, `X_val.csv` and `y_val.csv`.

## Known limitations

- `train_data.csv` is not in the repository, so the notebook does not run as published until the data file is supplied.
- The data is not split three ways. There is a training half and a validation half, and the validation half is used both to compare models and to report the final numbers. A separate test set, or cross-validation, would give a fairer estimate.
- `OrdinalEncoder` is applied to every categorical column, including the ones that have no natural order, such as `workclass`, `occupation`, `native-country`, `race` and `relationship`. That gives the model a false sense of order, where `occupation` 7 looks "between" 6 and 8. One-hot encoding, or `OneHotEncoder`, would avoid it.
- SMOTE runs after the categorical columns are encoded, so the synthetic rows it generates have fractional, averaged values in columns that are really categories. The models accept them, but they do not correspond to any real person.
- Outliers are clipped only in `fnlwgt` and `age`. `capital-gain` and `capital-loss` keep their extreme values.
- The correlation heatmap is computed on the frame that still contains the encoded label, so the target's correlation with each feature is included among the feature-to-feature correlations.
- There is no hyperparameter search and no cross-validation. Every setting is fixed by hand, and the numbers above come from one split with one seed.
- The trained models are not saved. Only the encoders and the scaler are written with `joblib`, so nothing in the folder can be used to predict on new data without rerunning the notebook.
- The notebook writes seven files into the working folder on every run, and none of them are cleaned up.
- Accuracy is reported next to precision, recall and F1, but on an uneven class split the F1 and the recall of the minority class are the numbers that say whether the model is useful. The table is sorted by F1 for that reason.
- There is no feature importance or coefficient analysis, so the notebook does not say which columns the models actually rely on.
- The class names are hard-coded as `<=50K` and `>50K` in the confusion matrix labels, so a different label column would be mislabelled in the plots.
