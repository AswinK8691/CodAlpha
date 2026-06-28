import csv
import os
import time
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://books.toscrape.com/catalogue/"
OUTPUT_DIR = "output"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "books_dataset.csv")


def fetch_page(url: str) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()
    return response.text


def parse_book(card: object) -> dict:
    title_tag = card.select_one("h3 a")
    title = title_tag.get("title") or title_tag.get_text(strip=True)
    price = card.select_one(".price_color").get_text(strip=True)
    rating_container = card.select_one(".star-rating")
    rating_classes = rating_container.get("class", []) if rating_container else []
    rating_map = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
    rating = next((rating_map[item] for item in rating_classes if item in rating_map), None)
    availability = card.select_one(".availability").get_text(" ", strip=True)
    image_tag = card.select_one("img")
    image_url = image_tag.get("src") if image_tag else ""
    relative_link = title_tag.get("href") if title_tag else ""
    detail_url = urljoin(BASE_URL, relative_link)

    return {
        "title": title,
        "price": price,
        "rating": rating,
        "availability": availability,
        "image_url": image_url,
        "detail_url": detail_url,
    }


def scrape_books(pages: int = 3) -> list[dict]:
    books = []
    for page_number in range(1, pages + 1):
        page_url = f"{BASE_URL}page-{page_number}.html"
        print(f"Scraping {page_url}")
        html = fetch_page(page_url)
        soup = BeautifulSoup(html, "html.parser")
        cards = soup.select("article.product_pod")

        if not cards:
            break

        for card in cards:
            books.append(parse_book(card))

        time.sleep(0.5)

    return books


def save_books(books: list[dict], output_path: str) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["title", "price", "rating", "availability", "image_url", "detail_url"],
        )
        writer.writeheader()
        writer.writerows(books)
    return output_path


if __name__ == "__main__":
    books = scrape_books(3)
    output_path = save_books(books, OUTPUT_FILE)
    print(f"Scraped {len(books)} books and saved them to {output_path}")
