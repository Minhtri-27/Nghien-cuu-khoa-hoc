import random
import time
import urllib.robotparser

from bs4 import BeautifulSoup
import pandas as pd
import requests


def check_robots_allowed(base_url, target_path, user_agent="*"):
    """Kiểm tra quyền thu thập theo quy định robots.txt"""
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(f"{base_url}/robots.txt")
    rp.read()
    return rp.can_fetch(user_agent, f"{base_url}{target_path}")


def polite_crawl_sample(base_url, listing_path, max_pages=3):
    if not check_robots_allowed(base_url, listing_path):
        raise PermissionError("Đường dẫn bị hạn chế trong robots.txt!")

    headers = {"User-Agent": "AcademicResearchBot/1.0 (Hanoi Real Estate AVM Study)"}
    records = []

    for page in range(1, max_pages + 1):
        url = f"{base_url}{listing_path}?page={page}"
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code != 200:
            print(f"Dừng tại trang {page} - Status code: {response.status_code}")
            break

        soup = BeautifulSoup(response.text, "html.parser")
        # Ví dụ bóc tách các thẻ tin rao (tùy chỉnh selector theo cấu trúc HTML thực tế)
        for item in soup.select(".listing-card"):
            records.append(
                {
                    "title": item.select_one(".title").get_text(strip=True) if item.select_one(".title") else None,
                    "price_raw": item.select_one(".price").get_text(strip=True) if item.select_one(".price") else None,
                    "area_raw": item.select_one(".area").get_text(strip=True) if item.select_one(".area") else None,
                    "location_raw": (
                        item.select_one(".location").get_text(strip=True) if item.select_one(".location") else None
                    ),
                }
            )

        # Giới hạn tốc độ request (Rate Limiting) 2 - 4 giây/trang
        time.sleep(random.uniform(2.0, 4.0))

    return pd.DataFrame(records)
