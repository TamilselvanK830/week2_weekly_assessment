
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, classification_report

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("loan_customer_dataset.csv")

print("Dataset Shape:", df.shape)

df = df.drop(columns=["customer_id"])

# Separate features and target
X = df.drop(columns=["loan_default"])
y = df["loan_default"]


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

def create_features(data):

    data = data.copy()

    data["signup_date"] = pd.to_datetime(
        data["signup_date"], errors="coerce"
    )

    data["signup_year"] = data["signup_date"].dt.year
    data["signup_month"] = data["signup_date"].dt.month
    data["signup_day"] = data["signup_date"].dt.day

    data["income_loan_ratio"] = (
        data["income"] / (data["loan_amount"] + 1)
    )

    data["log_loan_amount"] = np.log1p(
        data["loan_amount"].clip(lower=0)
    )

    data = data.drop(columns=["signup_date"])

    return data


X = create_features(X)


# ==========================================
# 3. TRAIN VALIDATION SPLIT
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)


# ==========================================
# 4. PREPROCESSING
# ==========================================

numeric_columns = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = [
    "gender",
    "employment_type",
    "marital_status",
    "property_area"
]

ordinal_columns = ["education_level"]


numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[[
            "High School",
            "Diploma",
            "Graduate",
            "Postgraduate"
        ]],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])


preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
    ("ordinal", ordinal_pipeline, ordinal_columns)
])


# ==========================================
# 5. LOGISTIC REGRESSION
# ==========================================

logistic_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=2000))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

logistic_accuracy = accuracy_score(
    y_val, logistic_predictions
)

print("\n===== LOGISTIC REGRESSION =====")
print("Validation Accuracy:", round(logistic_accuracy, 4))


# ==========================================
# 6. DECISION TREE
# ==========================================

decision_tree = Pipeline([
    ("preprocessing", preprocessor),
    ("model", DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

decision_tree.fit(X_train, y_train)

tree_predictions = decision_tree.predict(X_val)

tree_accuracy = accuracy_score(
    y_val, tree_predictions
)

print("\n===== DECISION TREE =====")
print("Validation Accuracy:", round(tree_accuracy, 4))


# ==========================================
# 7. RANDOM FOREST WITH OOB SCORE
# ==========================================

random_forest = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        oob_score=True,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    ))
])

random_forest.fit(X_train, y_train)

forest_predictions = random_forest.predict(X_val)

forest_accuracy = accuracy_score(
    y_val, forest_predictions
)

forest_model = random_forest.named_steps["model"]

print("\n===== RANDOM FOREST =====")
print("Validation Accuracy:", round(forest_accuracy, 4))
print("OOB Score:", round(forest_model.oob_score_, 4))


# ==========================================
# 8. XGBOOST WITH EARLY STOPPING
# ==========================================

# Preprocess training and validation data separately.
# Fit preprocessing only on training data.

xgb_preprocessor = preprocessor

X_train_processed = xgb_preprocessor.fit_transform(X_train)
X_val_processed = xgb_preprocessor.transform(X_val)

xgb_model = XGBClassifier(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    early_stopping_rounds=20,
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(
    X_train_processed,
    y_train,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)

xgb_predictions = xgb_model.predict(X_val_processed)

xgb_accuracy = accuracy_score(
    y_val, xgb_predictions
)

print("\n===== XGBOOST =====")
print("Validation Accuracy:", round(xgb_accuracy, 4))
print("Best Iteration:", xgb_model.best_iteration)


# ==========================================
# 9. RESULTS TABLE
# ==========================================

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],
    "Validation Score": [
        logistic_accuracy,
        tree_accuracy,
        forest_accuracy,
        xgb_accuracy
    ]
})

print("\n===== MODEL COMPARISON =====")
print(results)

results.to_csv("classification_results.csv", index=False)


# ==========================================
# 10. CLASSIFICATION REPORTS
# ==========================================

print("\n===== XGBOOST CLASSIFICATION REPORT =====")
print(classification_report(y_val, xgb_predictions))



# ==========================================
# 11. LOGISTIC REGRESSION PROBABILITIES
# ==========================================

print("\n===== LOGISTIC REGRESSION PROBABILITIES =====")

probabilities = logistic_model.predict_proba(
    X_val.iloc[:5]
)

predictions = logistic_model.predict(
    X_val.iloc[:5]
)

probability_results = pd.DataFrame({
    "Actual": y_val.iloc[:5].values,
    "Predicted": predictions,
    "Probability_No_Default": probabilities[:, 0],
    "Probability_Default": probabilities[:, 1]
})

print(probability_results.round(4))


# ==========================================
# 12. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

print("\n===== RANDOM FOREST TOP 5 FEATURES =====")

forest_preprocessor = random_forest.named_steps["preprocessing"]

feature_names = forest_preprocessor.get_feature_names_out()

forest_importance = random_forest.named_steps[
    "model"
].feature_importances_

forest_results = pd.DataFrame({
    "Feature": feature_names,
    "Importance": forest_importance
})

forest_results = forest_results.sort_values(
    by="Importance",
    ascending=False
)

print(forest_results.head(5).to_string(index=False))


# ==========================================
# 13. XGBOOST FEATURE IMPORTANCE
# ==========================================

print("\n===== XGBOOST TOP 5 FEATURES =====")

xgb_feature_importance = xgb_model.feature_importances_

xgb_results = pd.DataFrame({
    "Feature": feature_names,
    "Importance": xgb_feature_importance
})

xgb_results = xgb_results.sort_values(
    by="Importance",
    ascending=False
)

print(xgb_results.head(5).to_string(index=False))


# ==========================================
# 14. LINEAR REGRESSION, RIDGE AND LASSO
# ==========================================

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n===== REGRESSION MODELS =====")

# Target: loan_amount
X_reg = df.drop(columns=["loan_amount"])
y_reg = df["loan_amount"]

# Remove customer ID and target-related engineered features
X_reg = X_reg.drop(
    columns=["customer_id", "loan_default"],
    errors="ignore"
)

# Create features without using loan_amount
def regression_features(data):
    data = data.copy()

    data["signup_date"] = pd.to_datetime(
        data["signup_date"], errors="coerce"
    )

    data["signup_year"] = data["signup_date"].dt.year
    data["signup_month"] = data["signup_date"].dt.month
    data["signup_day"] = data["signup_date"].dt.day

    data = data.drop(columns=["signup_date"])

    return data


X_reg = regression_features(X_reg)

# Split data
X_reg_train, X_reg_val, y_reg_train, y_reg_val = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

# Identify columns
reg_numeric = X_reg_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

reg_categorical = [
    "gender",
    "employment_type",
    "marital_status",
    "property_area"
]

reg_ordinal = ["education_level"]

# Preprocessing
reg_numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

reg_categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

reg_ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[[
            "High School",
            "Diploma",
            "Graduate",
            "Postgraduate"
        ]],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])

reg_preprocessor = ColumnTransformer([
    ("numeric", reg_numeric_pipeline, reg_numeric),
    ("categorical", reg_categorical_pipeline, reg_categorical),
    ("ordinal", reg_ordinal_pipeline, reg_ordinal)
])

# Three regression models
regression_models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000)
}

regression_results = []

for name, model in regression_models.items():

    pipeline = Pipeline([
        ("preprocessing", reg_preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_reg_train, y_reg_train)

    predictions = pipeline.predict(X_reg_val)

    mae = mean_absolute_error(y_reg_val, predictions)
    rmse = np.sqrt(mean_squared_error(y_reg_val, predictions))
    r2 = r2_score(y_reg_val, predictions)

    fitted_model = pipeline.named_steps["model"]

    regression_results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    # Print coefficients
    print("First 10 Coefficients:")
    print(fitted_model.coef_[:10].round(4))

    # Count Lasso zero coefficients
    if name == "Lasso":
        zero_count = np.sum(
            np.isclose(fitted_model.coef_, 0)
        )

        print("Lasso Zero Coefficients:", zero_count)

# Results table
regression_table = pd.DataFrame(regression_results)

print("\n===== REGRESSION COMPARISON =====")
print(regression_table)

regression_table.to_csv(
    "regression_results.csv",
    index=False
)

# ==========================================
# 15. K-MEANS CLUSTERING
# ==========================================

import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

print("\n===== K-MEANS CLUSTERING =====")

# Select three numeric columns
cluster_data = df[
    ["income", "credit_score", "loan_amount"]
].copy()

# Handle missing values
imputer = SimpleImputer(strategy="median")
cluster_imputed = imputer.fit_transform(cluster_data)

# Scale features
scaler = StandardScaler()
cluster_scaled = scaler.fit_transform(cluster_imputed)

# Test K from 2 to 8
inertia_values = []
silhouette_values = []
k_values = range(2, 9)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(cluster_scaled)

    inertia_values.append(kmeans.inertia_)

    score = silhouette_score(
        cluster_scaled,
        cluster_labels
    )

    silhouette_values.append(score)

    print(
        f"K = {k} | "
        f"Inertia = {kmeans.inertia_:.2f} | "
        f"Silhouette Score = {score:.4f}"
    )


# ==========================================
# 16. ELBOW CURVE
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("K-Means Elbow Curve")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(True)

plt.savefig("kmeans_elbow.png", dpi=300)
plt.show()


# ==========================================
# 17. SILHOUETTE SCORE PLOT
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    silhouette_values,
    marker="o"
)

plt.title("K-Means Silhouette Scores")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.grid(True)

plt.savefig("kmeans_silhouette.png", dpi=300)
plt.show()


# ==========================================
# 18. FINAL CUSTOMER SEGMENTS
# ==========================================

best_k = list(k_values)[
    np.argmax(silhouette_values)
]

print("\nBest K based on Silhouette Score:", best_k)

final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["customer_segment"] = final_kmeans.fit_predict(
    cluster_scaled
)

print("\n===== CUSTOMER SEGMENT SUMMARY =====")

segment_summary = df.groupby("customer_segment")[
    ["income", "credit_score", "loan_amount"]
].mean().round(2)

print(segment_summary)

print("\nNumber of Customers in Each Segment:")
print(df["customer_segment"].value_counts().sort_index())

# Save customer segments
df.to_csv("customer_segments.csv", index=False)

print("\nK-Means clustering completed!")
