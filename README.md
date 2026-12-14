# Customer Churn Prediction -- Supervised Learning

A machine learning project to predict whether a telecom customer is
likely to leave (churn) using the IBM Telco Customer Churn dataset. The
project compares K-Nearest Neighbors (KNN), Gaussian Naive Bayes,
Support Vector Machine (SVM), and Decision Tree classifiers.

## Objectives

-   Explore customer and service data to identify churn patterns.
-   Clean data and engineer useful features.
-   Address class imbalance using SMOTE on training data only.
-   Train and compare four supervised classification models.
-   Evaluate models using business-relevant metrics.
-   Save a trained model for later use.

## Dataset

**File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

The target column is `Churn`: - `No` -- customer did not churn. - `Yes`
-- customer churned.

Place the CSV in the same folder as the notebook, or update `DATA_PATH`
in the data-loading cell.

## Project Workflow

### Step 1 -- Problem Framing

Covers customer churn, CAC, CLV, confusion-matrix outcomes, class
imbalance, the four algorithms, and the precision-versus-recall business
trade-off.

### Step 2 -- Exploratory Data Analysis

-   Load and inspect the dataset.
-   Convert `TotalCharges` to numeric and identify missing values.
-   Review churn-class distribution.
-   Create countplots and histograms for numerical and categorical
    features.
-   Examine churn rates by contract and tenure group.
-   Compare monthly charges by churn status.
-   Plot a numerical correlation heatmap.

### Step 3 -- Data Preprocessing and Feature Engineering

-   Drop the `customerID` identifier.
-   Impute missing `TotalCharges` values using the median.
-   Create `tenure_group`, `num_services`, and `AutoPay`.
-   Encode binary and categorical features.
-   Split into training and test sets (80:20) using stratification.
-   Fit imputation and scaling transformations on training data only.
-   Apply SMOTE to training data only; keep test data unchanged.

### Step 4 -- KNN and Naive Bayes

Train a KNN baseline, tune the number of neighbours, and evaluate
Gaussian Naive Bayes.

### Step 5 -- SVM and Decision Tree

Train an RBF-kernel SVM and Decision Tree, compare parameters, and
inspect tree feature importance.

### Step 6 -- Model Evaluation

Compare Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion
matrices, ROC curves, and training time. Recall for churn is important
because a false negative means the business misses a customer who is
actually leaving. Precision also matters when retention-team capacity or
offer budgets are limited.

### Step 7 -- Error Analysis

Inspect false negatives and compare their tenure, monthly charges, and
contract types with the wider group of actual churners. Review Decision
Tree feature importance. These patterns are predictive associations, not
proof of causation.

### Step 8 -- Model Saving

The notebook saves `churn_model.pkl`. The saved estimator expects the
same encoded and scaled feature columns produced by the notebook; it is
not a raw-CSV preprocessing API.

## Technologies

-   Python, Pandas, NumPy
-   Matplotlib, Seaborn
-   Scikit-learn
-   imbalanced-learn (SMOTE)
-   Joblib
-   Jupyter Notebook / Google Colab

## Installation

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib jupyter
```

## How to Run

1.  Clone or download this repository.
2.  Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the project folder.
3.  Install the dependencies.
4.  Open `CustomerChurn_SupervisedLearning.ipynb` in Jupyter or Google
    Colab.
5.  Run all notebook cells from top to bottom.
6.  Review the generated plots, metrics, and error-analysis output.
7.  The model-saving section creates `churn_model.pkl`.

## Repository Structure

``` text
Customer-Churn-Prediction/
├── CustomerChurn_SupervisedLearning.ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── churn_model.pkl                 # generated after running Step 8
├── README.md
└── requirements.txt                # optional
```

## Results

Run the notebook and replace the placeholders below with actual measured
results. Do not report estimated scores as model results.

  Model                             Accuracy   Precision   Recall   F1-score   ROC-AUC
  ---------------------- ------------------- ----------- -------- ---------- ---------
  KNN                      Pending execution         ---      ---        ---       ---
  Gaussian Naive Bayes     Pending execution         ---      ---        ---       ---
  SVM (RBF)                Pending execution         ---      ---        ---       ---
  Decision Tree            Pending execution         ---      ---        ---       ---

## Important Notes

-   SMOTE is applied only to the training set to prevent test-data
    leakage.
-   The imputer and scaler are fitted on training data and then applied
    to test data.
-   Keep the original test set unchanged for final evaluation.
-   The saved model expects preprocessed features in the same order as
    the training notebook.
-   Update this README with actual findings and the selected model after
    executing the notebook.

## Conclusion

This project demonstrates an end-to-end supervised learning workflow for
telecom customer churn prediction, from exploratory analysis and feature
engineering through model comparison, error analysis, and model saving.
Select the final model using measured performance and the business cost
of missed churners versus unnecessary retention offers.
