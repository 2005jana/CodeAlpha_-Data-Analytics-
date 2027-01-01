"""
CodeAlpha M1 - Data Analytics Internship
TASK 1: Web Scraping
============================================================
PDF Requirements:
- Use Python libraries like BeautifulSoup or Scrapy to extract data from websites.
- Identify and collect relevant datasets from public web pages.
- If you don't code, use automated tools like Octoparse or ParseHub.
- Learn to handle HTML structure and web navigation to gather accurate data.
- Create custom datasets tailored to specific analysis needs.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import os

# ==================== CONFIGURATION ====================
# Target website: public, no login required (example: books.toscrape.com)
BASE_URL = "http://books.toscrape.com/"
OUTPUT_CSV = "scraped_books.csv"
DELAY_BETWEEN_REQUESTS = 1  # seconds, to be respectful to the server

# ==================== SCRAPING FUNCTIONS ====================

def fetch_page(url):
    """
    Fetch HTML content from a given URL.
    """
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/120.0 Safari/537.36"
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        return response.text
    except Exception as e:
        print(f"[ERROR] Failed to fetch {url}: {e}")
        return None


def parse_books(html):
    """
    Parse book data from HTML using BeautifulSoup.
    Extracts: title, price, availability, rating, product URL.
    """
    soup = BeautifulSoup(html, "html.parser")
    books = []

    # Each book is inside an <article> with class 'product_pod'
    for article in soup.find_all("article", class_="product_pod"):
        # Title from <h3> > <a> title attribute
        title_tag = article.find("h3").find("a")
        title = title_tag.get("title", "N/A") if title_tag else "N/A"

        # Price from <p> class 'price_color'
        price_tag = article.find("p", class_="price_color")
        price = price_tag.get_text(strip=True) if price_tag else "N/A"

        # Availability from <p> class 'instock availability'
        avail_tag = article.find("p", class_="instock availability")
        availability = avail_tag.get_text(strip=True) if avail_tag else "N/A"

        # Rating from <p> class 'star-rating' -> second class is the rating word
        rating_tag = article.find("p", class_="star-rating")
        rating_classes = rating_tag.get("class", []) if rating_tag else []
        rating = rating_classes[1] if len(rating_classes) > 1 else "N/A"

        # Product URL from <h3> > <a> href
        link_tag = article.find("h3").find("a") if article.find("h3") else None
        product_url = ""
        if link_tag and link_tag.get("href"):
            # href is relative like 'catalogue/a-light-in-the-attic_1000/index.html'
            product_url = requests.compat.urljoin(BASE_URL, link_tag["href"])

        books.append({
            "title": title,
            "price": price,
            "availability": availability,
            "rating": rating,
            "product_url": product_url
        })

    return books


def scrape_multiple_pages(num_pages=1):
    """
    Scrape multiple pages to build a custom dataset.
    """
    all_books = []

    for page in range(1, num_pages + 1):
        if page == 1:
            url = BASE_URL
        else:
            url = f"{BASE_URL}catalogue/page-{page}.html"

        print(f"[INFO] Scraping page {page}: {url}")
        html = fetch_page(url)
        if html:
            books = parse_books(html)
            all_books.extend(books)
            print(f"       Found {len(books)} books on page {page}")
        else:
            print(f"       Skipping page {page} due to fetch error")

        # Be respectful: delay between requests
        if page < num_pages:
            time.sleep(DELAY_BETWEEN_REQUESTS)

    return all_books


def save_to_csv(data, filename):
    """
    Save scraped data to a CSV file (custom dataset).
    """
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False, encoding="utf-8")
    print(f"[SUCCESS] Saved {len(df)} records to '{filename}'")
    return df


# ==================== MAIN ====================

if __name__ == "__main__":
    print("=" * 60)
    print("TASK 1: Web Scraping")
    print("=" * 60)

    # Scrape 3 pages (you can increase this number)
    scraped_data = scrape_multiple_pages(num_pages=3)

    if scraped_data:
        df = save_to_csv(scraped_data, OUTPUT_CSV)
        print("\nPreview of scraped dataset:")
        print(df.head())
        print("\nColumns:", list(df.columns))
        print("\nNext steps:")
        print("  - Use this CSV for Task 2 (EDA) and Task 3 (Visualization)")
        print("  - Upload scraper.py + scraped_books.csv to GitHub repo: CodeAlpha_ProjectName")
    else:
        print("[WARNING] No data scraped. Check your internet connection or target URL.")
