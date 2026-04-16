import pandas as pd
import pickle

# -----------------------
# STEP 1: Load Data
# -----------------------
df = pd.read_csv("data/churn.csv")

# -----------------------
# STEP 2: Data Cleaning
# -----------------------

# Drop unnecessary column
if "customerID" in df.columns:
    df = df.drop("customerID", axis=1)

# Fix TotalCharges issue
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill missing values
df = df.fillna(df.mean(numeric_only=True))

print("Data cleaned")

# -----------------------
# STEP 3: Encode Categorical Data
# -----------------------
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

print("Categorical data encoded")

# -----------------------
# STEP 4: Split Data
# -----------------------
from sklearn.model_selection import train_test_split

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Data split completed")

# -----------------------
# STEP 5: Train Model
# -----------------------
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model trained")

# -----------------------
# STEP 6: Evaluate Model
# -----------------------
from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
# Save feature column names
pickle.dump(X.columns.tolist(), open("model/features.pkl", "wb"))
# -----------------------
# STEP 7: Save Model
# -----------------------
pickle.dump(model, open("model/churn_model.pkl", "wb"))

print("Model saved successfully!")