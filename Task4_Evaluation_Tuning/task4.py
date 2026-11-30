import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_curve, roc_auc_score
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from sklearn.model_selection import train_test_split

df = pd.read_csv("loan_customer_dataset.csv")

print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

df["signup_date"] = pd.to_datetime(
    df["signup_date"],
    errors="coerce"
)

df["signup_year"] = df["signup_date"].dt.year
df["signup_month"] = df["signup_date"].dt.month
df["signup_day"] = df["signup_date"].dt.day

df = df.drop(columns=["customer_id", "signup_date"])

X = df.drop(columns=["loan_default"])
y = df["loan_default"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)
print("Training Data:", X_train.shape)
print("Validation Data:", X_val.shape)
print("Testing Data:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nValidation Target Distribution:")
print(y_val.value_counts())

print("\nTest Target Distribution:")
print(y_test.value_counts())

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns
categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

trained_models = {}
results = []

for name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_val)
    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )
    print(name)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, predictions))

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df)

results_df.to_csv(
    "classification_metrics.csv",
    index=False
)

roc_models = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost"
]

plt.figure(figsize=(9, 6))

for name in roc_models:

    model = trained_models[name]

    probabilities = model.predict_proba(X_val)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_val,
        probabilities
    )

    auc_score = roc_auc_score(
        y_val,
        probabilities
    )

    print(name, "ROC-AUC:", round(auc_score, 4))

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_score:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Guess"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curves - Model Comparison")

plt.legend()
plt.grid(True)

plt.savefig("roc_curves.png")
plt.show()

best_threshold_result = None

for name, model in trained_models.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    for threshold in np.unique(probabilities):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_val,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            predictions,
            zero_division=0
        )

        if recall >= 0.75:

            if (
                best_threshold_result is None
                or precision > best_threshold_result["Precision"]
            ):

                best_threshold_result = {
                    "Model": name,
                    "Threshold": threshold,
                    "Precision": precision,
                    "Recall": recall
                }

if best_threshold_result is not None:

    print("Selected Model:", best_threshold_result["Model"])

    print(
        "Selected Threshold:",
        round(best_threshold_result["Threshold"], 4)
    )

    print(
        "Precision:",
        round(best_threshold_result["Precision"], 4)
    )

    print(
        "Recall:",
        round(best_threshold_result["Recall"], 4)
    )

else:
    print("No tested threshold achieved 75% recall.")

rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ))
])

param_grid = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [3, 5, 8],
    "classifier__min_samples_split": [2, 5, 10]
}

rf_grid = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

rf_grid.fit(X_train, y_train)

print("\nBest Parameters:")
print(rf_grid.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(round(rf_grid.best_score_, 4))

rf_best_model = rf_grid.best_estimator_

rf_val_predictions = rf_best_model.predict(X_val)

print("\nTuned Random Forest Validation Results:")

print("Accuracy:",
      round(accuracy_score(y_val, rf_val_predictions), 4))

print("Precision:",
      round(precision_score(y_val, rf_val_predictions, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_val, rf_val_predictions, zero_division=0), 4))

print("F1 Score:",
      round(f1_score(y_val, rf_val_predictions, zero_division=0), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, rf_val_predictions))

xgb_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    ))
])

param_distributions = {
    "classifier__n_estimators": [100, 200, 300, 400],
    "classifier__max_depth": [2, 3, 4, 5, 6],
    "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
    "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0]
}

xgb_random = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=param_distributions,
    n_iter=15,
    cv=3,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

xgb_random.fit(X_train, y_train)

print("\nBest Parameters:")
print(xgb_random.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(round(xgb_random.best_score_, 4))

xgb_best_model = xgb_random.best_estimator_


xgb_val_predictions = xgb_best_model.predict(X_val)

print("\nTuned XGBoost Validation Results:")

print("Accuracy:",
      round(accuracy_score(y_val, xgb_val_predictions), 4))

print("Precision:",
      round(precision_score(y_val, xgb_val_predictions, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_val, xgb_val_predictions, zero_division=0), 4))

print("F1 Score:",
      round(f1_score(y_val, xgb_val_predictions, zero_division=0), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, xgb_val_predictions))

X_reg = df.drop(columns=["loan_amount", "loan_default"])
y_reg = df["loan_amount"]

X_reg_train, X_reg_temp, y_reg_train, y_reg_temp = train_test_split(
    X_reg,
    y_reg,
    test_size=0.40,
    random_state=42
)

X_reg_val, X_reg_test, y_reg_val, y_reg_test = train_test_split(
    X_reg_temp,
    y_reg_temp,
    test_size=0.50,
    random_state=42
)

reg_numeric_features = X_reg_train.select_dtypes(
    include=["number"]
).columns

reg_categorical_features = X_reg_train.select_dtypes(
    include=["object", "str", "category"]
).columns

reg_numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

reg_categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

reg_preprocessor = ColumnTransformer(transformers=[
    ("num", reg_numeric_transformer, reg_numeric_features),
    ("cat", reg_categorical_transformer, reg_categorical_features)
])

regression_model = Pipeline(steps=[
    ("preprocessor", reg_preprocessor),
    ("regressor", Ridge(alpha=1.0))
])

regression_model.fit(X_reg_train, y_reg_train)

reg_predictions = regression_model.predict(X_reg_val)

mean_prediction = y_reg_train.mean()

baseline_predictions = np.full(
    len(y_reg_val),
    mean_prediction
)

reg_mae = mean_absolute_error(y_reg_val, reg_predictions)
reg_rmse = np.sqrt(mean_squared_error(y_reg_val, reg_predictions))
reg_r2 = r2_score(y_reg_val, reg_predictions)

print("MAE:", round(reg_mae, 2))
print("RMSE:", round(reg_rmse, 2))
print("R2 Score:", round(reg_r2, 4))

print("\nMEAN BASELINE")

baseline_mae = mean_absolute_error(
    y_reg_val,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_reg_val, baseline_predictions)
)

baseline_r2 = r2_score(
    y_reg_val,
    baseline_predictions
)

print("MAE:", round(baseline_mae, 2))
print("RMSE:", round(baseline_rmse, 2))
print("R2 Score:", round(baseline_r2, 4))

regression_results = pd.DataFrame({
    "Model": ["Ridge Regression", "Mean Baseline"],
    "MAE": [reg_mae, baseline_mae],
    "RMSE": [reg_rmse, baseline_rmse],
    "R2": [reg_r2, baseline_r2]
})

print("\nREGRESSION COMPARISON")
print(regression_results)

regression_results.to_csv(
    "regression_comparison.csv",
    index=False
)

from sklearn.metrics import roc_auc_score, classification_report

best_model = xgb_best_model

print("\n========== BEST MODEL ==========")
print("Best Model: Tuned XGBoost")
print("Validation F1 Score: 0.7037")
X_train_full = pd.concat([X_train, X_val])
y_train_full = pd.concat([y_train, y_val])

best_model.fit(X_train_full, y_train_full)

test_predictions = best_model.predict(X_test)

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_accuracy = accuracy_score(y_test, test_predictions)

test_precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_auc = roc_auc_score(
    y_test,
    test_probabilities
)

print("Model: Tuned XGBoost")
print("Accuracy:", round(test_accuracy, 4))
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1 Score:", round(test_f1, 4))
print("ROC-AUC:", round(test_auc, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

final_results = pd.DataFrame([{
    "Best Model": "Tuned XGBoost",
    "Accuracy": test_accuracy,
    "Precision": test_precision,
    "Recall": test_recall,
    "F1": test_f1,
    "ROC-AUC": test_auc
}])

final_results.to_csv(
    "final_test_results.csv",
    index=False
)

