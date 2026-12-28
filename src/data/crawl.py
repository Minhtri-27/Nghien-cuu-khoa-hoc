"""Bước 1: Thu thập tin rao bất động sản có kiểm tra robots.txt và rate limit."""

import random
import time
import urllib.robotparser

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.config import ensure_dirs

USER_AGENT = "AcademicResearchBot/1.0 (Hanoi Real Estate AVM Study)"


def check_robots_allowed(base_url: str, target_path: str, user_agent: str = "*") -> bool:
    """Kiểm tra quyền thu thập theo quy định robots.txt."""
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(f"{base_url}/robots.txt")
    try:
        rp.read()
    except Exception as exc:
        raise PermissionError(f"Không đọc được robots.txt tại {base_url}: {exc}") from exc
    return rp.can_fetch(user_agent, f"{base_url}{target_path}")


def polite_crawl_sample(base_url: str, listing_path: str, max_pages: int = 3) -> pd.DataFrame:
    """Crawl có đạo đức: tôn trọng robots.txt, delay 2-4s giữa các trang."""
    if not check_robots_allowed(base_url, listing_path, user_agent=USER_AGENT):
        raise PermissionError("Đường dẫn bị hạn chế trong robots.txt!")

    headers = {"User-Agent": USER_AGENT}
    records: list[dict] = []

    for page in range(1, max_pages + 1):
        url = f"{base_url}{listing_path}?page={page}"
        try:
            response = requests.get(url, headers=headers, timeout=15)
        except requests.RequestException as exc:
            print(f"Lỗi request trang {page}: {exc}")
            break

        if response.status_code != 200:
            print(f"Dừng tại trang {page} - Status code: {response.status_code}")
            break

        soup = BeautifulSoup(response.text, "html.parser")
        # Selector là ví dụ; chỉnh lại theo cấu trúc HTML của nguồn thực tế.
        for item in soup.select(".listing-card"):
            records.append(
                {
                    "title": _text(item, ".title"),
                    "price_raw": _text(item, ".price"),
                    "area_raw": _text(item, ".area"),
                    "location_raw": _text(item, ".location"),
                }
            )

        if page < max_pages:
            time.sleep(random.uniform(2.0, 4.0))

    return pd.DataFrame(records)


def _text(item, selector: str):
    node = item.select_one(selector)
    return node.get_text(strip=True) if node else None


def save_raw(df: pd.DataFrame, path=None) -> None:
    """Lưu dữ liệu thô vào data/raw/."""
    from src.config import RAW_CSV

    ensure_dirs()
    target = path or RAW_CSV
    df.to_csv(target, index=False)
    print(f"Đã lưu {len(df)} bản ghi thô -> {target}")
