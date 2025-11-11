import re
import emoji
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

# Ensure NLTK data
try:
    _ = stopwords.words("english")
except Exception:
    nltk.download("punkt")
    nltk.download("stopwords")

stop_words = set(stopwords.words("english"))


def compute_emoji_score(text: str) -> int:
    if not isinstance(text, str):
        return 0
    positive = set(list("😀😃😄😁😆😅😂🤣😊😍😘😋😎😇🙂😉❤️💖💕👍👏🙏🥰🔥"))
    negative = set(list("😞😔😟😢😭😩😫😠😡🤬👎💔😕😣🙁☹️😤😖"))
    pos = sum(1 for ch in text if ch in positive)
    neg = sum(1 for ch in text if ch in negative)
    return pos - neg


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = emoji.replace_emoji(text, replace="")
    text = re.sub(r"[^A-Za-z0-9\s]", "", text)
    text = text.lower().strip()
    tokens = word_tokenize(text)
    filtered_words = [w for w in tokens if w not in stop_words]
    return " ".join(filtered_words)


def preprocess_data(filename="tweets.csv"):
    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print(f"❌ Error: File '{filename}' not found.")
        return pd.DataFrame()

    if "text" not in df.columns:
        print("❌ Error: 'text' column not found in dataset.")
        return pd.DataFrame()

    print("✅ Cleaning tweets... please wait...")
    df["clean_text"] = df["text"].astype(str).apply(clean_text)
    df["emoji_score"] = df["text"].astype(str).apply(compute_emoji_score)
    print("✅ Cleaning completed!")

    try:
        df.to_csv("cleaned_tweets.csv", index=False)
    except Exception:
        pass

    return df


if __name__ == "__main__":
    df = preprocess_data("tweets.csv")
    print(df.head())
