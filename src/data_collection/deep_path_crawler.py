"""Sinh URL đường dẫn sâu cho domain lành tính.

Mục 1.2 cấm HTTP GET/POST tới trang của URL đích. Module này không crawl mạng.
Đường dẫn sâu được sinh xác định từ tên domain, hoặc đọc từ HTML mà người gọi đã có sẵn.
"""

from __future__ import annotations

import hashlib
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

from src.features.lexical import registered_domain_of

RESEARCH_USER_AGENT = "SecurityResearchBot/1.0 (academic; phishing-url-defense)"

# Đường dẫn trung tính, cố ý không nhồi từ khóa phishing để tránh tự tạo rò rỉ nhãn.
PATH_POOL: tuple[str, ...] = (
    "about",
    "contact",
    "products/catalog",
    "news/2024/update",
    "blog/post",
    "support/article",
    "category/list",
    "help/faq",
    "company/team",
    "docs/getting-started",
    "store/item",
    "events/annual",
    "media/press",
    "search",
    "careers/jobs",
)


def build_request_headers() -> dict[str, str]:
    """Header định danh nếu một pipeline nghiên cứu khác cần đối chiếu.

    Module này không tự gửi request.
    """
    return {"User-Agent": RESEARCH_USER_AGENT}


def generate_deep_paths(domain: str, per_domain: int = 3) -> list[str]:
    """Sinh tối đa `per_domain` URL https cùng domain, có path sâu hơn root."""
    cleaned = (domain or "").strip().lower().strip(".")
    if per_domain <= 0 or not cleaned or "/" in cleaned or " " in cleaned:
        return []
    digest = hashlib.sha256(cleaned.encode("utf-8")).digest()
    chosen: list[str] = []
    cursor = 0
    while len(chosen) < per_domain and cursor < len(PATH_POOL) * 2:
        index = digest[cursor % len(digest)] % len(PATH_POOL)
        path = PATH_POOL[index]
        cursor += 1
        if path in chosen:
            continue
        chosen.append(path)
    if len(chosen) < per_domain:
        for path in PATH_POOL:
            if path not in chosen:
                chosen.append(path)
            if len(chosen) >= per_domain:
                break
    return [f"https://{cleaned}/{path}" for path in chosen[:per_domain]]


class _HrefParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value:
                self.hrefs.append(value)


def paths_from_html(domain: str, html: str, per_domain: int = 3, base_url: str | None = None) -> list[str]:
    """Lọc thẻ a href nội bộ từ HTML cục bộ. Không mở kết nối mạng."""
    cleaned = (domain or "").strip().lower().strip(".")
    if per_domain <= 0 or not cleaned or not html:
        return []
    parser = _HrefParser()
    parser.feed(html)
    root = base_url or f"https://{cleaned}/"
    registered = registered_domain_of(root)
    selected: list[str] = []
    seen: set[str] = set()
    for href in parser.hrefs:
        lowered = href.strip().lower()
        if not lowered or lowered.startswith(("#", "javascript:", "mailto:", "data:", "tel:")):
            continue
        absolute = urljoin(root, href)
        parsed = urlparse(absolute)
        if parsed.scheme not in {"http", "https"}:
            continue
        if registered_domain_of(absolute) != registered:
            continue
        path = parsed.path or "/"
        if path in {"", "/"}:
            continue
        normalized = f"{parsed.scheme}://{parsed.netloc}{path}"
        if normalized in seen:
            continue
        seen.add(normalized)
        selected.append(normalized)
        if len(selected) >= per_domain:
            break
    return selected
