import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

MODEL_PATH = "sentiment_model.pkl"
VECT_PATH = "vectorizer.pkl"


def train_model(cleaned_csv="cleaned_tweets.csv"):
    if not os.path.exists(cleaned_csv):
        print("❌ Error: cleaned_tweets.csv not found. Run data_preprocessing.py first or fetch tweets.")
        return False

    df = pd.read_csv(cleaned_csv)
    if "clean_text" not in df.columns or "sentiment" not in df.columns:
        print("❌ cleaned_tweets.csv must have 'clean_text' and 'sentiment' columns to train.")
        return False

    df = df[df["clean_text"].notnull()]
    if "emoji_score" not in df.columns:
        df["emoji_score"] = 0

    df["combined_text"] = df["clean_text"].astype(str) + " " + df["emoji_score"].astype(str)
    X = df["combined_text"]
    y = df["sentiment"]

    vectorizer = TfidfVectorizer(max_features=3000)
    X_vect = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_vect, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECT_PATH)
    print("\n✅ Model and vectorizer saved.")
    return True


if __name__ == "__main__":
    train_model()
