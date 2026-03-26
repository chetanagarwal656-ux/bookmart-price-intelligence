"""
Web scraper for books.toscrape.com - competitor price intelligence.
Respects rate limits and implements fuzzy matching for catalog alignment.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import re
from difflib import SequenceMatcher


BASE_URL = "https://books.toscrape.com"


def scrape_books_page(url: str, session: requests.Session) -> list[dict]:
    """Scrape a single page of books from books.toscrape.com."""
    books = []
    try:
        response = session.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        for article in soup.find_all("article", class_="product_pod"):
            # Title
            title_tag = article.find("h3").find("a")
            title = title_tag.get("title", title_tag.text.strip())

            # Price - strip £ symbol and convert
            price_text = article.find("p", class_="price_color").text.strip()
            price = float(re.sub(r"[^\d.]", "", price_text))

            # Rating (word → number)
            rating_map = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
            rating_class = article.find("p", class_="star-rating")["class"][1]
            rating = rating_map.get(rating_class, 0)

            # Availability
            availability = article.find("p", class_="availability").text.strip()

            books.append({
                "competitor_title": title,
                "competitor_price": price,
                "rating": rating,
                "availability": availability,
            })
    except Exception as e:
        print(f"Error scraping {url}: {e}")
    return books


def scrape_all_books(max_pages: int = 10, progress_callback=None) -> pd.DataFrame:
    """
    Scrape up to max_pages pages from books.toscrape.com.
    Returns a DataFrame with competitor book data.
    """
    all_books = []
    session = requests.Session()
    session.headers.update({"User-Agent": "BookMart-PriceBot/1.0 (educational use)"})

    page = 1
    url = f"{BASE_URL}/catalogue/page-{page}.html"

    while page <= max_pages:
        if progress_callback:
            progress_callback(page, max_pages)

        books = scrape_books_page(url, session)
        if not books:
            break

        all_books.extend(books)

        # Check for next page
        try:
            response = session.get(url, timeout=10)
            soup = BeautifulSoup(response.text, "html.parser")
            next_btn = soup.find("li", class_="next")
            if not next_btn:
                break
            next_href = next_btn.find("a")["href"]
            page += 1
            url = f"{BASE_URL}/catalogue/{next_href}"
        except Exception:
            break

        time.sleep(0.5)  # Respectful rate limiting

    return pd.DataFrame(all_books)


def fuzzy_similarity(a: str, b: str) -> float:
    """Compute fuzzy similarity between two strings (0–1)."""
    a = a.lower().strip()
    b = b.lower().strip()
    return SequenceMatcher(None, a, b).ratio()


def match_competitor_prices(
    products_df: pd.DataFrame,
    competitor_df: pd.DataFrame,
    threshold: float = 0.6,
) -> pd.DataFrame:
    """
    Fuzzy-match BookMart products to competitor catalog.
    Returns merged DataFrame with price comparison columns.
    """
    results = []
    competitor_titles = competitor_df["competitor_title"].tolist()

    for _, row in products_df.iterrows():
        search_title = str(row.get("competitor_match", row["title"]))
        best_score = 0.0
        best_match = None

        for ct in competitor_titles:
            score = fuzzy_similarity(search_title, ct)
            if score > best_score:
                best_score = score
                best_match = ct

        if best_score >= threshold and best_match:
            comp_row = competitor_df[
                competitor_df["competitor_title"] == best_match
            ].iloc[0]
            results.append({
                **row.to_dict(),
                "competitor_title": best_match,
                "competitor_price": comp_row["competitor_price"],
                "competitor_rating": comp_row["rating"],
                "match_score": round(best_score, 3),
                "price_diff": round(row["selling_price"] - comp_row["competitor_price"], 2),
                "price_diff_pct": round(
                    (row["selling_price"] - comp_row["competitor_price"])
                    / comp_row["competitor_price"] * 100, 1
                ),
            })
        else:
            results.append({
                **row.to_dict(),
                "competitor_title": None,
                "competitor_price": None,
                "competitor_rating": None,
                "match_score": round(best_score, 3),
                "price_diff": None,
                "price_diff_pct": None,
            })

    return pd.DataFrame(results)
