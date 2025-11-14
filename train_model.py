import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Load dataset
data = pd.read_csv("deepslice_data.csv")
data = data.drop_duplicates()

# Detect target column
target_col = [col for col in data.columns if "slice" in col.lower() and "type" in col.lower()]
if len(target_col) == 0:
    raise ValueError("Target column not found!")
target_col = target_col[0]
print(f"Target column: {target_col}")

# Split features and target
X = data.drop(target_col, axis=1)
y = data[target_col]

# One-hot encode categorical features
X = pd.get_dummies(X, drop_first=True)

# Add stronger noise to numeric features to reduce overfitting
for col in X.select_dtypes(include=["float64", "int64"]).columns:
    X[col] += np.random.normal(0, 0.2 * X[col].std(), size=X.shape[0])  # increased from 0.05 to 0.2

# Optional: Drop 20% of features randomly to make prediction harder
drop_features = np.random.choice(X.columns, size=int(0.2 * X.shape[1]), replace=False)
X = X.drop(columns=drop_features)
print(f"Dropped features: {drop_features}")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train a deliberately underfitted tree
clf = DecisionTreeClassifier(
    random_state=42,
    max_depth=2,           # very shallow tree
    min_samples_split=50,  # high min split
    min_samples_leaf=25    # high min leaf
)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(clf, "deepslice_model.pkl")
print("Model saved as 'deepslice_model.pkl'")
