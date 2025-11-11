import os
import tweepy
import pandas as pd
from datetime import datetime

BEARER_TOKEN = os.getenv("TWITTER_BEARER_TOKEN")
client = None
if BEARER_TOKEN:
    try:
        client = tweepy.Client(bearer_token=BEARER_TOKEN, wait_on_rate_limit=True)
    except Exception as e:
        print("⚠️ Failed to create Tweepy client:", e)
        client = None


def fetch_tweets(keyword, count=50):
    """Fetch recent tweets for keyword. Saves to tweets.csv and returns DataFrame.
       If API fails or no token provided, returns sample data DataFrame."""
    if client is None:
        print("⚠️ No Twitter token provided — using sample data.")
        return load_sample_data()

    try:
        max_results = min(count, 100)
        query = f"{keyword} lang:en -is:retweet"
        resp = client.search_recent_tweets(
            query=query,
            tweet_fields=["created_at", "public_metrics", "author_id", "text"],
            max_results=max_results,
        )

        tweet_data = []
        if resp and resp.data:
            for t in resp.data:
                text = t.text
                date = t.created_at if hasattr(t, "created_at") else datetime.utcnow()
                likes = t.public_metrics.get("like_count", 0) if t.public_metrics else 0
                retweets = t.public_metrics.get("retweet_count", 0) if t.public_metrics else 0
                tweet_data.append([date, f"User_{t.author_id}", text, likes, retweets])
        else:
            print("No tweets found for keyword — using sample data.")
            return load_sample_data()

        df = pd.DataFrame(tweet_data, columns=["date", "user", "text", "likes", "retweets"])
        df.to_csv("tweets.csv", index=False)
        return df

    except Exception as e:
        print("⚠️ Twitter API fetch failed:", e)
        print("Using sample tweets instead...")
        return load_sample_data()


def load_sample_data():
    data = [
        ["2025-11-10", "user1", "I love AI 😍", 10, 2],
        ["2025-11-10", "user2", "This update is terrible 😡", 5, 1],
        ["2025-11-10", "user3", "Just an average day 😊", 3, 0],
    ]
    df = pd.DataFrame(data, columns=["date", "user", "text", "likes", "retweets"])
    df.to_csv("tweets.csv", index=False)
    return df
