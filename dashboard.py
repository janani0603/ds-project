import streamlit as st
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from data_preprocessing import preprocess_data
from sentiment_predictor import predict_sentiment

st.set_page_config(page_title="Twitter Sentiment Dashboard", layout="wide")
st.title("Twitter Sentiment Analysis Dashboard")

try:
    df = pd.read_csv("cleaned_tweets.csv")
except FileNotFoundError:
    df = preprocess_data("tweets.csv")

if df is None or df.empty:
    st.error("No data found. Please fetch tweets with the Flask app first or provide tweets.csv.")
else:
    if "sentiment" not in df.columns:
        df = predict_sentiment(df)

    st.subheader("Sentiment Distribution")
    st.bar_chart(df["sentiment"].value_counts())

    st.subheader("Word Cloud - Positive Tweets")
    text_pos = " ".join(df[df["sentiment"] == "Positive"]["clean_text"].astype(str))
    if text_pos.strip():
        wc = WordCloud(width=800, height=400, background_color="white").generate(text_pos)
        fig, ax = plt.subplots()
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
    else:
        st.info("No positive tweets to build a word cloud.")

    st.subheader("Emoji Sentiment Frequency")
    if "emoji_score" not in df.columns:
        df["emoji_score"] = df["text"].astype(str).apply(lambda t: 0)
    emoji_df = df.groupby("sentiment")["emoji_score"].sum().reset_index()
    if not emoji_df.empty:
        emoji_df = emoji_df.set_index("sentiment")
        st.bar_chart(emoji_df)
    else:
        st.info("No emoji data available.")
