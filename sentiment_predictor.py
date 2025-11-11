import joblib
import os
import pandas as pd
from data_preprocessing import compute_emoji_score
from model_training import train_model

MODEL_PATH = "sentiment_model.pkl"
VECT_PATH = "vectorizer.pkl"


def model_exists():
    return os.path.exists(MODEL_PATH) and os.path.exists(VECT_PATH)


def train_model_if_possible(force=False):
    """Train model if cleaned_tweets.csv exists with labels. Returns True if model files exist after."""
    # If model exists and not force, nothing to do
    if model_exists() and not force:
        return True

    # Try to find labeled cleaned data
    try:
        df = pd.read_csv("cleaned_tweets.csv")
    except FileNotFoundError:
        return False

    if "sentiment" not in df.columns:
        return False

    # Call training routine (model_training.train_model)
    trained = train_model(cleaned_csv="cleaned_tweets.csv")
    return trained and model_exists()


def predict_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if model_exists():
        try:
            model = joblib.load(MODEL_PATH)
            vect = joblib.load(VECT_PATH)

            if "combined_text" not in df.columns:
                df["emoji_score"] = df.get("emoji_score", df["text"].astype(str).apply(compute_emoji_score))
                df["combined_text"] = df.get("clean_text", df["text"]).astype(str) + " " + df["emoji_score"].astype(str)

            X = vect.transform(df["combined_text"])
            preds = model.predict(X)
            df["sentiment"] = preds
            return df
        except Exception as e:
            print("⚠️ Failed to use model, falling back to rule-based:", e)

    # Rule-based fallback
    def rule_based_label(row):
        text = str(row.get("clean_text") or row.get("text") or "").lower()
        emoji_s = int(row.get("emoji_score", 0)) if pd.notnull(row.get("emoji_score", 0)) else compute_emoji_score(row.get("text", ""))
        positive_keywords = ["love", "great", "good", "amazing", "awesome", "fantastic", "happy", "like", "best"]
        negative_keywords = ["bad", "terrible", "worst", "hate", "awful", "sad", "angry", "dislike"]

        score = 0
        for w in positive_keywords:
            if w in text:
                score += 1
        for w in negative_keywords:
            if w in text:
                score -= 1
        score += emoji_s

        if score > 0:
            return "Positive"
        elif score < 0:
            return "Negative"
        else:
            return "Neutral"

    df["sentiment"] = df.apply(rule_based_label, axis=1)
    return df
