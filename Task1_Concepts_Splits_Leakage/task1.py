import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

df = pd.read_csv("Customer-Churn.csv")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df = df.drop(columns=["customerID"])

X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

print("\nDataset Shape:", df.shape)
print("Target Distribution:")
print(y.value_counts())

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\n===== DATA SPLIT =====")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("Training percentage:", round(len(X_train)/len(X)*100, 2))
print("Validation percentage:", round(len(X_val)/len(X)*100, 2))
print("Testing percentage:", round(len(X_test)/len(X)*100, 2))

numeric_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# 4. Decision Tree overfitting
depths = [1, 3, 5, 10, None]

train_scores = []
val_scores = []

for depth in depths:

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_prediction = model.predict(X_train)
    val_prediction = model.predict(X_val)

    train_accuracy = accuracy_score(
        y_train, train_prediction
    )

    val_accuracy = accuracy_score(
        y_val, val_prediction
    )

    train_scores.append(train_accuracy)
    val_scores.append(val_accuracy)

    print(
        f"Depth {depth}: "
        f"Train {train_accuracy:.2f} "
        f"Validation {val_accuracy:.2f}"
    )

# Plot train vs validation accuracy
depth_labels = ["1", "3", "5", "10", "None"]

plt.figure(figsize=(9, 5))

plt.plot(
    depth_labels, train_scores,
    marker="o", label="Training Accuracy"
)

plt.plot(
    depth_labels, val_scores,
    marker="o", label="Validation Accuracy"
)

plt.xlabel("Decision Tree Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree - Overfitting Demonstration")
plt.legend()
plt.grid(True)

plt.savefig("decision_tree_overfitting.png")
plt.show()

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

cv_scores = cross_val_score(
    logistic_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("Fold Scores:", np.round(cv_scores, 4))
print("Mean Accuracy:", round(cv_scores.mean(), 4))
print("Standard Deviation:", round(cv_scores.std(), 4))

# Use numeric columns for scaling demonstration
numeric_data = X[numeric_columns].fillna(
    X[numeric_columns].median()
)

wrong_scaler = StandardScaler()
wrong_scaled = wrong_scaler.fit_transform(numeric_data)

wrong_X_train, wrong_X_test = train_test_split(
    wrong_scaled,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(
    "Incorrect scaling: scaler fitted using the full dataset."
)

correct_X_train, correct_X_test, _, _ = train_test_split(
    numeric_data,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

correct_scaler = StandardScaler()

correct_train_scaled = correct_scaler.fit_transform(
    correct_X_train
)

correct_test_scaled = correct_scaler.transform(
    correct_X_test
)

print("Correct scaling: scaler fitted only on training data.")
print("Training data mean after scaling:",
      np.round(correct_train_scaled.mean(axis=0), 4))
print("Test data transformed using training scaler.")

print("\n===== DATA LEAKAGE EXPLANATION =====")
print("1. Incorrect scaling uses the entire dataset before splitting.")
print("2. It allows information from test data to influence preprocessing.")
print("3. Correct scaling fits the scaler using training data only.")
print("4. Validation and test data are transformed using the fitted scaler.")

problems = {
    "Spam Detection": "Supervised",
    "Customer Segmentation": "Unsupervised",
    "House Price Prediction": "Supervised",
    "Anomaly Detection": "Usually Unsupervised"
}

for problem, learning_type in problems.items():
    print(problem, ":", learning_type)

print("\n===== MACHINE LEARNING WORKFLOW =====")

workflow = [
    "1. Collect the dataset",
    "2. Understand and explore the data",
    "3. Clean and preprocess the data",
    "4. Split data into train, validation and test sets",
    "5. Train Machine Learning models",
    "6. Evaluate and tune the models",
    "7. Save, deploy and monitor the model"
]

for step in workflow:
    print(step)

