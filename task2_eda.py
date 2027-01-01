"""
CodeAlpha M1 - Data Analytics Internship
TASK 2: Exploratory Data Analysis (EDA)
============================================================
PDF Requirements:
- Ask meaningful questions about the dataset before analysis.
- Explore the data structure, including variables and data types.
- Identify trends, patterns and anomalies within the data.
- Test hypotheses and validate assumptions using statistics and visualization.
- Detect potential data issues or problems to address in further analysis.

Usage:
    python task2_eda.py --input scraped_books.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import re

# ==================== CONFIGURATION ====================
plt.style.use("seaborn-v0_8-muted")
sns.set_palette("Set2")
OUTPUT_DIR = "eda_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data(filepath):
    """
    Load dataset from CSV.
    """
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset: {filepath}")
    print(f"       Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def explore_structure(df):
    """
    Explore data structure: variables, data types, missing values, duplicates.
    """
    print("\n" + "=" * 60)
    print("1. DATA STRUCTURE")
    print("=" * 60)

    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Data Types & Non-Null Counts ---")
    print(df.info())

    print("\n--- Summary Statistics (Numeric) ---")
    print(df.describe())

    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "No missing values found.")

    print("\n--- Duplicate Rows ---")
    dup_count = df.duplicated().sum()
    print(f"Duplicate rows: {dup_count}")

    print("\n--- Unique Values per Column ---")
    for col in df.columns:
        print(f"  {col}: {df[col].nunique()} unique values")


def clean_price_column(df):
    """
    Clean the price column: remove currency symbols, convert to float.
    """
    if "price" in df.columns:
        df["price_numeric"] = (
            df["price"]
            .astype(str)
            .str.replace(r"[^\d\.]", "", regex=True)
        )
        df["price_numeric"] = pd.to_numeric(df["price_numeric"], errors="coerce")
        print("\n[INFO] Created 'price_numeric' column from 'price'.")
    return df


def map_rating(df):
    """
    Map text ratings to numeric values for analysis.
    """
    if "rating" in df.columns:
        rating_map = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
        df["rating_numeric"] = df["rating"].map(rating_map)
        print("[INFO] Created 'rating_numeric' column from 'rating'.")
    return df


def answer_meaningful_questions(df):
    """
    Ask and answer meaningful questions about the dataset.
    """
    print("\n" + "=" * 60)
    print("2. MEANINGFUL QUESTIONS & INSIGHTS")
    print("=" * 60)

    # Q1: Price statistics
    if "price_numeric" in df.columns:
        print("\nQ1: What is the price distribution?")
        print(f"   Average price: £{df['price_numeric'].mean():.2f}")
        print(f"   Median price:  £{df['price_numeric'].median():.2f}")
        print(f"   Min price:     £{df['price_numeric'].min():.2f}")
        print(f"   Max price:     £{df['price_numeric'].max():.2f}")

    # Q2: Rating distribution
    if "rating" in df.columns:
        print("\nQ2: How are ratings distributed?")
        print(df["rating"].value_counts().sort_index())

    # Q3: Availability status
    if "availability" in df.columns:
        print("\nQ3: What is the stock availability?")
        print(df["availability"].value_counts())

    # Q4: Books by rating (if numeric mapping exists)
    if "rating_numeric" in df.columns and "price_numeric" in df.columns:
        print("\nQ4: Average price by rating?")
        print(df.groupby("rating")["price_numeric"].mean().round(2))


def identify_trends_patterns_anomalies(df):
    """
    Identify trends, patterns, and anomalies in the data.
    """
    print("\n" + "=" * 60)
    print("3. TRENDS, PATTERNS & ANOMALIES")
    print("=" * 60)

    if "price_numeric" in df.columns:
        # Price outliers using IQR method
        Q1 = df["price_numeric"].quantile(0.25)
        Q3 = df["price_numeric"].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df["price_numeric"] < lower_bound) | (df["price_numeric"] > upper_bound)]

        print(f"\nPrice Outliers (IQR method): {len(outliers)} books")
        if not outliers.empty:
            print(outliers[["title", "price", "price_numeric"]].head(10))

        # Most expensive and cheapest books
        print("\nTop 5 most expensive books:")
        print(df.nlargest(5, "price_numeric")[["title", "price", "rating"]])
        print("\nTop 5 cheapest books:")
        print(df.nsmallest(5, "price_numeric")[["title", "price", "rating"]])


def test_hypotheses(df):
    """
    Simple hypothesis testing / assumption validation.
    Example: Is there a relationship between rating and price?
    """
    print("\n" + "=" * 60)
    print("4. HYPOTHESIS TESTING & ASSUMPTION VALIDATION")
    print("=" * 60)

    if "rating_numeric" in df.columns and "price_numeric" in df.columns:
        correlation = df["rating_numeric"].corr(df["price_numeric"])
        print(f"\nHypothesis: Higher-rated books have higher prices.")
        print(f"Correlation between rating and price: {correlation:.3f}")
        if abs(correlation) < 0.1:
            print("Result: Weak or no correlation. Hypothesis NOT supported.")
        elif correlation > 0:
            print("Result: Positive correlation. Hypothesis supported.")
        else:
            print("Result: Negative correlation. Hypothesis NOT supported.")


def detect_data_issues(df):
    """
    Detect potential data issues or problems.
    """
    print("\n" + "=" * 60)
    print("5. DATA ISSUE DETECTION")
    print("=" * 60)

    issues = []

    # Missing values
    if df.isnull().any().any():
        issues.append("Missing values detected in one or more columns.")

    # Duplicates
    if df.duplicated().any():
        issues.append("Duplicate rows detected.")

    # Negative or zero prices
    if "price_numeric" in df.columns:
        invalid_prices = df[(df["price_numeric"] <= 0)]
        if not invalid_prices.empty:
            issues.append(f"{len(invalid_prices)} rows have invalid (<=0) prices.")

    # Null titles
    if "title" in df.columns:
        null_titles = df[df["title"].isnull() | (df["title"] == "N/A")]
        if not null_titles.empty:
            issues.append(f"{len(null_titles)} rows have missing or placeholder titles.")

    if issues:
        print("\nIssues found:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("\nNo major data issues detected.")


def create_visualizations(df):
    """
    Create basic EDA visualizations.
    """
    print("\n" + "=" * 60)
    print("6. EDA VISUALIZATIONS")
    print("=" * 60)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Price distribution
    if "price_numeric" in df.columns:
        sns.histplot(df["price_numeric"], kde=True, ax=axes[0, 0], color="#4c72b0")
        axes[0, 0].set_title("Price Distribution")
        axes[0, 0].set_xlabel("Price (£)")

    # 2. Rating count
    if "rating" in df.columns:
        rating_order = ["One", "Two", "Three", "Four", "Five"]
        sns.countplot(data=df, x="rating", order=rating_order, ax=axes[0, 1], color="#55a868")
        axes[0, 1].set_title("Book Rating Distribution")
        axes[0, 1].set_xlabel("Rating")
        axes[0, 1].set_ylabel("Count")

    # 3. Price by rating (box plot)
    if "rating_numeric" in df.columns and "price_numeric" in df.columns:
        sns.boxplot(data=df, x="rating", y="price_numeric",
                    order=rating_order, ax=axes[1, 0], color="#c44e52")
        axes[1, 0].set_title("Price by Rating")
        axes[1, 0].set_xlabel("Rating")
        axes[1, 0].set_ylabel("Price (£)")

    # 4. Availability status
    if "availability" in df.columns:
        df["availability"].value_counts().plot(
            kind="pie", autopct="%1.1f%%", ax=axes[1, 1], colors=["#8172b2", "#ccb974"]
        )
        axes[1, 1].set_title("Availability Status")
        axes[1, 1].set_ylabel("")

    plt.tight_layout()
    viz_path = os.path.join(OUTPUT_DIR, "eda_visualizations.png")
    plt.savefig(viz_path, dpi=300, bbox_inches="tight")
    print(f"[SUCCESS] EDA visualizations saved to '{viz_path}'")
    plt.show()


# ==================== MAIN ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 2: Exploratory Data Analysis")
    parser.add_argument("--input", type=str, default="scraped_books.csv",
                        help="Path to input CSV file (default: scraped_books.csv)")
    args = parser.parse_args()

    print("=" * 60)
    print("TASK 2: Exploratory Data Analysis (EDA)")
    print("=" * 60)

    if not os.path.exists(args.input):
        print(f"[ERROR] Input file '{args.input}' not found.")
        print("       Run task1_web_scraping.py first to generate it.")
    else:
        df = load_data(args.input)
        df = clean_price_column(df)
        df = map_rating(df)

        explore_structure(df)
        answer_meaningful_questions(df)
        identify_trends_patterns_anomalies(df)
        test_hypotheses(df)
        detect_data_issues(df)
        create_visualizations(df)

        print("\n" + "=" * 60)
        print("TASK 2 COMPLETE")
        print("=" * 60)
        print("Deliverables:")
        print("  - task2_eda.py (this script)")
        print("  - eda_output/eda_visualizations.png")
        print("  - Upload to GitHub repo: CodeAlpha_ProjectName")
