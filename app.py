from flask import Flask, render_template, request
from twitter_api_fetch import fetch_tweets
from data_preprocessing import preprocess_data
from sentiment_predictor import predict_sentiment, model_exists, train_model_if_possible
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io, base64

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    sentiment_summary = {"Positive": 0, "Negative": 0, "Neutral": 0}
    tweets_list = []
    chart = None
    error = None

    if request.method == "POST":
        keyword = request.form.get("keyword", "").strip()
        if not keyword:
            error = "Please enter a keyword."
            return render_template("index.html", tweets=tweets_list, chart=chart, error=error)

        # Fetch tweets -> writes tweets.csv
        df_raw = fetch_tweets(keyword, count=50)

        # Preprocess -> writes cleaned_tweets.csv and returns DataFrame
        df = preprocess_data("tweets.csv")
        if df.empty:
            error = "No tweets available after preprocessing."
            return render_template("index.html", tweets=tweets_list, chart=chart, error=error)

        # Ensure model available or try auto-train
        if not model_exists():
            trained = train_model_if_possible()
            if not trained:
                app.logger.info("Model not available and auto-training not possible. Using rule-based fallback.")

        # Predict sentiment (uses model if available)
        df = predict_sentiment(df)

        # Prepare UI data and counts
        tweets_list = df[["text", "sentiment", "emoji_score"]].to_dict(orient="records")
        for s in df["sentiment"]:
            if s in sentiment_summary:
                sentiment_summary[s] += 1
            else:
                sentiment_summary["Neutral"] += 1

        # Plot pie chart
        fig, ax = plt.subplots()
        sizes = list(sentiment_summary.values())
        labels = list(sentiment_summary.keys())
        colors = ["#2ecc71", "#e74c3c", "#95a5a6"]
        ax.pie(sizes, labels=labels, autopct="%1.1f%%", colors=colors)
        ax.set_title("Sentiment Distribution")
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        chart = base64.b64encode(buf.getvalue()).decode("utf-8")
        plt.close()

    return render_template("index.html", tweets=tweets_list, chart=chart, error=error)


@app.route("/train", methods=["GET", "POST"])
def train_route():
    message = ""
    if request.method == "POST":
        trained = train_model_if_possible(force=True)
        if trained:
            message = "Model trained and saved successfully."
        else:
            message = 'Training failed: ensure cleaned_tweets.csv exists with a labeled "sentiment" column.'
    return render_template("train.html", message=message)


if __name__ == "__main__":
    app.run(debug=True)
