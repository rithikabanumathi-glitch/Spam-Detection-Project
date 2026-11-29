from pathlib import Path
import pickle
import re

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "spam_sms_noisy-1.csv"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


data = pd.read_csv(DATA_PATH)

print("SPAM SMS CLASSIFICATION PROJECT")
print("-------------------------------")
print("Total Rows:", len(data))
print("Total Columns:", len(data.columns))
print("\nColumn Names:")
print(data.columns.tolist())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Rows:")
print(data.duplicated().sum())

data = data.dropna(subset=["label", "message"]).copy()
data["label"] = data["label"].astype(str).str.lower().str.strip()
data = data[data["label"].isin(["ham", "spam"])].copy()
data = data.drop_duplicates(subset=["label", "message"]).copy()

data["clean_message"] = data["message"].apply(clean_text)
data = data[data["clean_message"] != ""].copy()
data["label_encoded"] = data["label"].map({"ham": 0, "spam": 1})

print("\nClean Dataset:")
print("Rows:", len(data))
print("Label Counts:")
print(data["label"].value_counts())

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(data["clean_message"])
y = data["label_encoded"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nFINAL MODEL RESULTS")
print("-------------------")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall   :", round(recall * 100, 2), "%")
print("F1-Score :", round(f1 * 100, 2), "%")

with (BASE_DIR / "spam_model.pkl").open("wb") as file:
    pickle.dump(model, file)

with (BASE_DIR / "tfidf_vectorizer.pkl").open("wb") as file:
    pickle.dump(vectorizer, file)

print("\nModel and vectorizer saved successfully.")