import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import cross_val_score
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder,
    FunctionTransformer
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("loan_customer_dataset.csv", sep=",")

print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print(df.head())
print("\nLoan Default Distribution:")
print(df["loan_default"].value_counts())

print("\nLoan Default Percentage:")
print(df["loan_default"].value_counts(normalize=True) * 100)

df = df.drop(columns=["customer_id"])

df["signup_date"] = pd.to_datetime(df["signup_date"])

X = df.drop(columns=["loan_default"])
y = df["loan_default"]

def create_features(data):

    data = data.copy()

    # Convert signup_date into datetime
    data["signup_date"] = pd.to_datetime(
        data["signup_date"],
        errors="coerce"
    )

    # Extract date features
    data["signup_year"] = data["signup_date"].dt.year
    data["signup_month"] = data["signup_date"].dt.month
    data["signup_day"] = data["signup_date"].dt.day

    # Create income and loan ratio
    data["income_loan_ratio"] = (
        data["income"] / (data["loan_amount"] + 1)
    )

    # Log transformation
    data["log_loan_amount"] = np.log1p(
        data["loan_amount"].clip(lower=0)
    )

    # Drop original date column
    data = data.drop(columns=["signup_date"])

    return data
X_features = create_features(X)

print("New features created:")
print("1. signup_year")
print("2. signup_month")
print("3. signup_day")
print("4. income_loan_ratio")
print("5. log_loan_amount")

print("\nUpdated dataset shape:", X_features.shape)

numeric_columns = X_features.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = [
    "gender",
    "employment_type",
    "marital_status",
    "property_area"
]

ordinal_columns = ["education_level"]

print("\nNumeric Columns:", numeric_columns)
print("Categorical Columns:", categorical_columns)
print("Ordinal Columns:", ordinal_columns)

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

education_order = [
    "High School",
    "Diploma",
    "Graduate",
    "Postgraduate"
]

ordinal_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[education_order],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
    ("ordinal", ordinal_pipeline, ordinal_columns)
])

model_pipeline = Pipeline(steps=[
    ("feature_engineering", FunctionTransformer(
        create_features,
        validate=False
    )),
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=2000))
])

scores = cross_val_score(
    model_pipeline,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("Fold Accuracy:", np.round(scores, 4))

print(
    "Pipeline CV accuracy:",
    round(scores.mean(), 4)
)

print(
    "Standard Deviation:",
    round(scores.std(), 4)
)

knn_numeric_pipeline = Pipeline(steps=[
    ("imputer", KNNImputer(n_neighbors=5)),
    ("scaler", StandardScaler())
])

knn_preprocessor = ColumnTransformer(transformers=[
    ("numeric", knn_numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
    ("ordinal", ordinal_pipeline, ordinal_columns)
])

knn_model_pipeline = Pipeline(steps=[
    ("feature_engineering", FunctionTransformer(
        create_features,
        validate=False
    )),
    ("preprocessing", knn_preprocessor),
    ("model", LogisticRegression(max_iter=2000))
])

knn_scores = cross_val_score(
    knn_model_pipeline,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("KNN Fold Accuracy:", np.round(knn_scores, 4))
print("KNN CV Accuracy:", round(knn_scores.mean(), 4))

model_pipeline.fit(X, y)

print("Model training completed!")

joblib.dump(
    model_pipeline,
    "loan_default_pipeline.joblib"
)

loaded_pipeline = joblib.load(
    "loan_default_pipeline.joblib"
)

new_customers = pd.DataFrame({

    "signup_date": [
        "2025-01-15",
        "2024-06-20",
        "2023-11-10"
    ],

    "age": [25, 45, 35],

    "gender": ["Male", "Female", "Male"],

    "employment_type": [
        "Salaried",
        "Business",
        "Self-employed"
    ],

    "education_level": [
        "Graduate",
        "Postgraduate",
        "Diploma"
    ],

    "marital_status": [
        "Single",
        "Married",
        "Married"
    ],

    "property_area": [
        "Urban",
        "Semiurban",
        "Rural"
    ],

    "income": [60000, 90000, 35000],

    "loan_amount": [300000, 800000, 600000],

    "loan_term_months": [36, 60, 48],

    "credit_score": [750, 680, 520],

    "existing_loans": [0, 2, 3]

})

predictions = loaded_pipeline.predict(new_customers)

print("\n===== PREDICTIONS FOR 3 NEW CUSTOMERS =====")

for i, prediction in enumerate(predictions, start=1):

    result = "Default" if prediction == 1 else "No Default"

    print(f"Customer {i}: {result}")

print("\nPredictions:", predictions.tolist())

from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

# Baseline model
baseline = Pipeline([
    ("feature_engineering", FunctionTransformer(
        create_features, validate=False
    )),
    ("preprocessing", preprocessor),
    ("model", DummyClassifier(strategy="most_frequent"))
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

baseline_scores = cross_val_score(
    baseline, X, y, cv=cv, scoring="accuracy"
)

print("\n===== BASELINE MODEL =====")
print("Baseline Fold Accuracy:", baseline_scores)
print("Baseline CV Accuracy:", round(baseline_scores.mean(), 4))

