
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Project folders
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "url_samples.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "url_model.joblib"

# Load dataset
data = pd.read_csv(DATA_PATH)

# Check required columns
if not {"url", "label"}.issubset(data.columns):
    raise ValueError("Dataset must contain url and label columns.")

data = data.dropna(subset=["url", "label"])
X = data["url"].astype(str)
y = data["label"].astype(int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Create model pipeline
model = Pipeline([
    ("vectorizer", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Save model
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)

print("\nURL Model Saved Successfully!")
print("Saved at:", MODEL_PATH)
