"""
CodeAlpha M1 - Data Analytics Internship
TASK 3: Data Visualization
============================================================
PDF Requirements:
- Transform raw data into visual formats like charts, graphs, and dashboards.
- Use tools like Matplotlib, Seaborn, or Tableau for creating visuals.
- Design visuals that enhance understanding and reveal insights clearly.
- Craft compelling data stories that support decision-making.
- Build a strong portfolio with impactful and well-designed visualizations.

Usage:
    python task3_visualization.py --input scraped_books.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import re

# ==================== CONFIGURATION ====================
plt.style.use("default")
sns.set_palette("viridis")
OUTPUT_DIR = "visualization_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Rating order for consistent categorical plots
RATING_ORDER = ["One", "Two", "Three", "Four", "Five"]


def load_data(filepath):
    """
    Load dataset from CSV.
    """
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset: {filepath}")
    print(f"       Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def prepare_data(df):
    """
    Prepare data for visualization: clean price, map rating to numeric.
    """
    if "price" in df.columns:
        df["price_numeric"] = (
            df["price"]
            .astype(str)
            .str.replace(r"[^\d\.]", "", regex=True)
        )
        df["price_numeric"] = pd.to_numeric(df["price_numeric"], errors="coerce")

    if "rating" in df.columns:
        rating_map = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
        df["rating_numeric"] = df["rating"].map(rating_map)

    return df


def plot_price_distribution(df, save_path):
    """
    Histogram + KDE of book prices.
    """
    plt.figure(figsize=(10, 6))
    sns.histplot(df["price_numeric"], bins=20, kde=True, color="#4c72b0", edgecolor="white")
    plt.title("Distribution of Book Prices", fontsize=16, fontweight="bold", pad=15)
    plt.xlabel("Price (£)", fontsize=12)
    plt.ylabel("Number of Books", fontsize=12)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVED] {save_path}")
    plt.show()


def plot_rating_distribution(df, save_path):
    """
    Count plot of book ratings.
    """
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="rating", order=RATING_ORDER, color="#55a868")
    plt.title("Distribution of Book Ratings", fontsize=16, fontweight="bold", pad=15)
    plt.xlabel("Rating (Stars)", fontsize=12)
    plt.ylabel("Number of Books", fontsize=12)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVED] {save_path}")
    plt.show()


def plot_price_by_rating(df, save_path):
    """
    Box plot showing price distribution by rating category.
    """
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="rating", y="price_numeric",
                order=RATING_ORDER, palette="coolwarm")
    plt.title("Price Distribution by Book Rating", fontsize=16, fontweight="bold", pad=15)
    plt.xlabel("Rating (Stars)", fontsize=12)
    plt.ylabel("Price (£)", fontsize=12)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVED] {save_path}")
    plt.show()


def plot_availability(df, save_path):
    """
    Pie chart or bar chart for stock availability.
    """
    plt.figure(figsize=(8, 8))
    availability_counts = df["availability"].value_counts()
    colors = ["#8172b2", "#ccb974"]
    wedges, texts, autotexts = plt.pie(
        availability_counts.values,
        labels=availability_counts.index,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        textprops={"fontsize": 12}
    )
    plt.title("Book Availability Status", fontsize=16, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVED] {save_path}")
    plt.show()


def plot_top_expensive_books(df, save_path, top_n=10):
    """
    Horizontal bar chart of the most expensive books.
    """
    top_books = df.nlargest(top_n, "price_numeric")
    plt.figure(figsize=(10, 8))
    sns.barplot(data=top_books, x="price_numeric", y="title",
                palette="rocket_r", orient="h")
    plt.title(f"Top {top_n} Most Expensive Books", fontsize=16, fontweight="bold", pad=15)
    plt.xlabel("Price (£)", fontsize=12)
    plt.ylabel("Book Title", fontsize=12)
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVED] {save_path}")
    plt.show()


def plot_price_vs_rating_scatter(df, save_path):
    """
    Scatter plot: price vs rating (numeric).
    """
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x="rating_numeric", y="price_numeric",
                    hue="rating", palette="viridis", s=100, alpha=0.7, edgecolor="black")
    plt.title("Price vs Rating Scatter Plot", fontsize=16, fontweight="bold", pad=15)
    plt.xlabel("Rating (1–5 Stars)", fontsize=12)
    plt.ylabel("Price (£)", fontsize=12)
    plt.xticks([1, 2, 3, 4, 5])
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVED] {save_path}")
    plt.show()


def create_dashboard(df, save_path):
    """
    Create a multi-panel dashboard combining key visuals.
    """
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)

    # Panel 1: Price distribution (top-left)
    ax1 = fig.add_subplot(gs[0, 0])
    sns.histplot(df["price_numeric"], bins=15, kde=True, ax=ax1, color="#4c72b0")
    ax1.set_title("Price Distribution", fontweight="bold")
    ax1.set_xlabel("Price (£)")
    ax1.grid(axis="y", alpha=0.3)

    # Panel 2: Rating count (top-middle)
    ax2 = fig.add_subplot(gs[0, 1])
    sns.countplot(data=df, x="rating", order=RATING_ORDER, ax=ax2, color="#55a868")
    ax2.set_title("Rating Distribution", fontweight="bold")
    ax2.set_xlabel("Rating")
    ax2.set_ylabel("Count")
    ax2.grid(axis="y", alpha=0.3)

    # Panel 3: Price by rating box plot (top-right)
    ax3 = fig.add_subplot(gs[0, 2])
    sns.boxplot(data=df, x="rating", y="price_numeric",
                order=RATING_ORDER, ax=ax3, palette="coolwarm")
    ax3.set_title("Price by Rating", fontweight="bold")
    ax3.set_xlabel("Rating")
    ax3.set_ylabel("Price (£)")

    # Panel 4: Availability pie (middle-left)
    ax4 = fig.add_subplot(gs[1, 0])
    avail_counts = df["availability"].value_counts()
    ax4.pie(avail_counts.values, labels=avail_counts.index, autopct="%1.1f%%",
            colors=["#8172b2", "#ccb974"], textprops={"fontsize": 10})
    ax4.set_title("Availability", fontweight="bold")

    # Panel 5: Top expensive books (middle-center to middle-right)
    ax5 = fig.add_subplot(gs[1, 1:])
    top_books = df.nlargest(8, "price_numeric")
    sns.barplot(data=top_books, x="price_numeric", y="title", ax=ax5, palette="rocket_r", orient="h")
    ax5.set_title("Top 8 Most Expensive Books", fontweight="bold")
    ax5.set_xlabel("Price (£)")
    ax5.set_ylabel("Book Title")

    # Panel 6: Price vs Rating scatter (bottom row spanning all)
    ax6 = fig.add_subplot(gs[2, :])
    sns.scatterplot(data=df, x="rating_numeric", y="price_numeric",
                    hue="rating", palette="viridis", s=80, alpha=0.7, edgecolor="black", ax=ax6)
    ax6.set_title("Price vs Rating Scatter", fontweight="bold")
    ax6.set_xlabel("Rating (1–5 Stars)")
    ax6.set_ylabel("Price (£)")
    ax6.set_xticks([1, 2, 3, 4, 5])
    ax6.grid(alpha=0.3)

    fig.suptitle("CodeAlpha Data Analytics Dashboard — Book Prices & Ratings",
                 fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVED] Dashboard saved to '{save_path}'")
    plt.show()


# ==================== MAIN ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 3: Data Visualization")
    parser.add_argument("--input", type=str, default="scraped_books.csv",
                        help="Path to input CSV file (default: scraped_books.csv)")
    args = parser.parse_args()

    print("=" * 60)
    print("TASK 3: Data Visualization")
    print("=" * 60)

    if not os.path.exists(args.input):
        print(f"[ERROR] Input file '{args.input}' not found.")
        print("       Run task1_web_scraping.py first to generate it.")
    else:
        df = load_data(args.input)
        df = prepare_data(df)

        # Individual visuals
        plot_price_distribution(df, os.path.join(OUTPUT_DIR, "01_price_distribution.png"))
        plot_rating_distribution(df, os.path.join(OUTPUT_DIR, "02_rating_distribution.png"))
        plot_price_by_rating(df, os.path.join(OUTPUT_DIR, "03_price_by_rating.png"))
        plot_availability(df, os.path.join(OUTPUT_DIR, "04_availability.png"))
        plot_top_expensive_books(df, os.path.join(OUTPUT_DIR, "05_top_expensive_books.png"))
        plot_price_vs_rating_scatter(df, os.path.join(OUTPUT_DIR, "06_price_vs_rating_scatter.png"))

        # Combined dashboard
        create_dashboard(df, os.path.join(OUTPUT_DIR, "dashboard.png"))

        print("\n" + "=" * 60)
        print("TASK 3 COMPLETE")
        print("=" * 60)
        print("Deliverables:")
        print("  - task3_visualization.py (this script)")
        print(f"  - {OUTPUT_DIR}/ (7 PNG visualizations + dashboard)")
        print("  - Upload to GitHub repo: CodeAlpha_ProjectName")
