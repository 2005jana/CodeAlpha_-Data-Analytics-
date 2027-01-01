"""
CodeAlpha M1 - Data Analytics Internship
TASK 4: Sentiment Analysis
============================================================
PDF Requirements:
- Analyze text data to classify it as positive, negative or neutral.
- Use NLP techniques and lexicons to detect specific emotions.
- Apply analysis on data from sources like Amazon reviews, social media, and news sites.
- Understand public opinion and trends through sentiment patterns.
- Use results to inform marketing, product development, or social insights.

Usage:
    python task4_sentiment_analysis.py --input reviews.csv --text-column review_text
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import re
import string

# Try to import NLP libraries; provide clear install instructions if missing
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False

# ==================== CONFIGURATION ====================
plt.style.use("default")
sns.set_palette("Set2")
OUTPUT_DIR = "sentiment_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]


def load_data(filepath, text_column):
    """
    Load dataset from CSV and validate the text column exists.
    """
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset: {filepath}")
    print(f"       Shape: {df.shape[0]} rows x {df.shape[1]} columns")

    if text_column not in df.columns:
        available = ", ".join(df.columns.tolist())
        raise ValueError(f"Column '{text_column}' not found. Available columns: {available}")

    return df


def preprocess_text(text):
    """
    Basic text preprocessing: lowercase, remove punctuation, extra whitespace.
    """
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(rf"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_textblob_sentiment(text):
    """
    Classify sentiment using TextBlob polarity.
    Positive: polarity > 0
    Negative: polarity < 0
    Neutral: polarity == 0
    """
    if not TEXTBLOB_AVAILABLE:
        return "Neutral"
    polarity = TextBlob(str(text)).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"


def get_vader_sentiment(text, analyzer):
    """
    Classify sentiment using VADER compound score.
    Positive: compound >= 0.05
    Negative: compound <= -0.05
    Neutral: between -0.05 and 0.05
    """
    if not VADER_AVAILABLE:
        return "Neutral"
    scores = analyzer.polarity_scores(str(text))
    compound = scores["compound"]
    if compound >= 0.05:
        return "Positive"
    elif compound <= -0.05:
        return "Negative"
    else:
        return "Neutral"


def analyze_sentiment(df, text_column, method="vader"):
    """
    Apply sentiment analysis to the text column using the specified method.
    """
    df = df.copy()
    df["cleaned_text"] = df[text_column].apply(preprocess_text)

    if method == "vader" and VADER_AVAILABLE:
        analyzer = SentimentIntensityAnalyzer()
        df["sentiment"] = df["cleaned_text"].apply(lambda t: get_vader_sentiment(t, analyzer))
        print("[INFO] Sentiment analysis completed using VADER lexicon.")
    elif method == "textblob" and TEXTBLOB_AVAILABLE:
        df["sentiment"] = df["cleaned_text"].apply(get_textblob_sentiment)
        print("[INFO] Sentiment analysis completed using TextBlob.")
    else:
        # Fallback: try VADER, then TextBlob
        if VADER_AVAILABLE:
            analyzer = SentimentIntensityAnalyzer()
            df["sentiment"] = df["cleaned_text"].apply(lambda t: get_vader_sentiment(t, analyzer))
            print("[INFO] Sentiment analysis completed using VADER (fallback).")
        elif TEXTBLOB_AVAILABLE:
            df["sentiment"] = df["cleaned_text"].apply(get_textblob_sentiment)
            print("[INFO] Sentiment analysis completed using TextBlob (fallback).")
        else:
            raise ImportError(
                "Neither vaderSentiment nor textblob is installed. "
                "Install with: pip install vaderSentiment textblob"
            )

    return df


def summarize_sentiment(df):
    """
    Print sentiment distribution summary.
    """
    print("\n" + "=" * 60)
    print("SENTIMENT ANALYSIS RESULTS")
    print("=" * 60)

    sentiment_counts = df["sentiment"].value_counts()
    total = len(df)

    print(f"\nTotal records analyzed: {total}")
    for sentiment in SENTIMENT_ORDER:
        count = sentiment_counts.get(sentiment, 0)
        percentage = (count / total * 100) if total > 0 else 0
        print(f"  {sentiment:10s}: {count:4d} ({percentage:5.2f}%)")

    # If a date column exists, show sentiment trend over time
    date_cols = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]
    if date_cols:
        print(f"\n[INFO] Date column(s) detected: {date_cols}. You can plot sentiment trends over time.")


def plot_sentiment_distribution(df, save_path):
    """
    Bar chart of sentiment distribution.
    """
    plt.figure(figsize=(10, 6))
    sentiment_counts = df["sentiment"].value_counts().reindex(SENTIMENT_ORDER)
    colors = ["#55a868", "#ccb974", "#c44e52"]  # green, yellow, red
    sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, palette=colors)
    plt.title("Sentiment Distribution", fontsize=16, fontweight="bold", pad=15)
    plt.xlabel("Sentiment", fontsize=12)
    plt.ylabel("Number of Records", fontsize=12)
    for i, v in enumerate(sentiment_counts.values):
        plt.text(i, v + 0.5, str(v), ha="center", va="bottom", fontweight="bold")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVED] {save_path}")
    plt.show()


def plot_sentiment_pie(df, save_path):
    """
    Pie chart of sentiment distribution.
    """
    plt.figure(figsize=(8, 8))
    sentiment_counts = df["sentiment"].value_counts().reindex(SENTIMENT_ORDER)
    colors = ["#55a868", "#ccb974", "#c44e52"]
    wedges, texts, autotexts = plt.pie(
        sentiment_counts.values,
        labels=sentiment_counts.index,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        textprops={"fontsize": 12}
    )
    plt.title("Sentiment Proportion", fontsize=16, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVED] {save_path}")
    plt.show()


def plot_word_frequency(df, text_column, save_path, top_n=20):
    """
    Plot most frequent words in the text data (basic NLP insight).
    """
    from collections import Counter

    stopwords = {
        "the", "and", "is", "in", "to", "of", "a", "an", "it", "that", "this",
        "for", "on", "with", "as", "was", "were", "be", "been", "have", "has",
        "had", "do", "does", "did", "will", "would", "could", "should", "can",
        "may", "might", "must", "shall", "i", "you", "he", "she", "we", "they",
        "them", "their", "his", "her", "its", "our", "your", "my", "me", "him"
    }

    all_words = []
    for text in df[text_column].dropna():
        words = str(text).lower().split()
        words = [w for w in words if w not in stopwords and len(w) > 2]
        all_words.extend(words)

    word_counts = Counter(all_words)
    top_words = word_counts.most_common(top_n)

    if not top_words:
        print("[WARNING] No words found for frequency analysis.")
        return

    words, counts = zip(*top_words)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=list(counts), y=list(words), palette="viridis")
    plt.title(f"Top {top_n} Most Frequent Words", fontsize=16, fontweight="bold", pad=15)
    plt.xlabel("Frequency", fontsize=12)
    plt.ylabel("Word", fontsize=12)
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVED] {save_path}")
    plt.show()


def save_results(df, output_csv):
    """
    Save the dataframe with sentiment column to CSV.
    """
    df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"[SUCCESS] Results saved to '{output_csv}'")


# ==================== MAIN ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 4: Sentiment Analysis")
    parser.add_argument("--input", type=str, default="reviews.csv",
                        help="Path to input CSV file (default: reviews.csv)")
    parser.add_argument("--text-column", type=str, default="review_text",
                        help="Name of the text column to analyze (default: review_text)")
    parser.add_argument("--method", type=str, default="vader",
                        choices=["vader", "textblob", "auto"],
                        help="Sentiment analysis method (default: vader)")
    args = parser.parse_args()

    print("=" * 60)
    print("TASK 4: Sentiment Analysis")
    print("=" * 60)

    if not os.path.exists(args.input):
        print(f"[ERROR] Input file '{args.input}' not found.")
        print("       Prepare a CSV with a text column (e.g., Amazon reviews, tweets, news headlines).")
        print("       Example columns: review_text, date, product, rating")
    else:
        try:
            df = load_data(args.input, args.text_column)
            df = analyze_sentiment(df, args.text_column, method=args.method)
            summarize_sentiment(df)

            # Visualizations
            plot_sentiment_distribution(df, os.path.join(OUTPUT_DIR, "sentiment_distribution.png"))
            plot_sentiment_pie(df, os.path.join(OUTPUT_DIR, "sentiment_pie.png"))
            plot_word_frequency(df, args.text_column, os.path.join(OUTPUT_DIR, "word_frequency.png"))

            # Save results
            output_csv = os.path.join(OUTPUT_DIR, "sentiment_results.csv")
            save_results(df, output_csv)

            print("\n" + "=" * 60)
            print("TASK 4 COMPLETE")
            print("=" * 60)
            print("Deliverables:")
            print("  - task4_sentiment_analysis.py (this script)")
            print(f"  - {OUTPUT_DIR}/ (3 PNG visualizations + sentiment_results.csv)")
            print("  - Upload to GitHub repo: CodeAlpha_ProjectName")

        except Exception as e:
            print(f"[ERROR] {e}")
