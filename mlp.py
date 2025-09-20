#  Machine Learning Project Pipeline
# Author: Nabil Jebali
# Dataset: test.csv (uploaded)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


#  Load Dataset

df = pd.read_csv("test.csv")

print("🔹 First 5 rows of the dataset:")
print(df.head())
print("\n🔹 Dataset Info:")
print(df.info())
print("\n🔹 Missing Values:")
print(df.isnull().sum())


#  Data Preprocessing

### Fill missing numerical values with median, categorical with mode
for col in df.columns:
    if df[col].dtype == "object":
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

### Encode categorical variables
label_encoders = {}
for col in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

### Remove duplicates
df.drop_duplicates(inplace=True)


#  Feature Engineering


### Example: create interaction features
if df.shape[1] > 2:
    df["feature_sum"] = df.sum(axis=1)
    df["feature_mean"] = df.mean(axis=1)


#  Data Visualization


### Distribution of target (assume last column is target)
target_col = df.columns[-1]

plt.figure(figsize=(6,4))
sns.countplot(x=target_col, data=df)
plt.title("Target Variable Distribution")
plt.show()

### Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


#  Model Selection


X = df.drop(columns=[target_col])
y = df[target_col]

### Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

### Detect problem type (classification vs regression)
if y.nunique() <= 20 and y.dtype in [np.int64, np.int32]:
    problem_type = "classification"
else:
    problem_type = "regression"

print(f"\n📌 Detected Problem Type: {problem_type}")


#  Train & Evaluate Model


if problem_type == "classification":
    model = RandomForestClassifier(random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n✅ Model Evaluation:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

elif problem_type == "regression":
    model = RandomForestRegressor(random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n✅ Model Evaluation:")
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    print("R² Score:", r2_score(y_test, y_pred))


#  Cross Validation & Hyperparameter Tuning


if problem_type == "classification":
    scores = cross_val_score(model, X_scaled, y, cv=5, scoring="accuracy")
    print("\n📊 Cross Validation Accuracy:", scores.mean())

    param_grid = {"n_estimators": [50, 100, 200],
                  "max_depth": [None, 5, 10]}
    grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring="accuracy")
    grid.fit(X_scaled, y)
    print("\n🔧 Best Hyperparameters:", grid.best_params_)

elif problem_type == "regression":
    scores = cross_val_score(model, X_scaled, y, cv=5, scoring="r2")
    print("\n📊 Cross Validation R²:", scores.mean())

    param_grid = {"n_estimators": [50, 100, 200],
                  "max_depth": [None, 5, 10]}
    grid = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=3, scoring="r2")
    grid.fit(X_scaled, y)
    print("\n🔧 Best Hyperparameters:", grid.best_params_)
