"""Đặc trưng từ vựng của URL. Chỉ phân tích chuỗi, không truy cập mạng."""

from __future__ import annotations

import ipaddress
import math
from collections import Counter
from dataclasses import dataclass
from urllib.parse import urlparse

import tldextract

SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "verify",
    "secure",
    "update",
    "banking",
    "account",
    "confirm",
    "service",
    "signin",
)

# Nhóm TLD bị lạm dụng trong các chiến dịch phishing công khai.
# Không gắn cờ cả một mã quốc gia chỉ vì mã đó.
SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "zip",
        "mov",
        "top",
        "xyz",
        "gq",
        "tk",
        "ml",
        "cf",
        "ga",
        "work",
        "click",
        "country",
        "kim",
        "science",
        "party",
        "review",
        "trade",
        "download",
        "racing",
        "accountant",
        "loan",
        "men",
        "bid",
        "stream",
        "gdn",
        "ooo",
        "surf",
        "cam",
        "rest",
        "support",
        "fit",
        "quest",
        "cyou",
        "bond",
        "sbs",
        "cfd",
        "buzz",
    }
)

LEXICAL_COLUMNS: list[str] = [
    "f_len_url",
    "f_len_domain",
    "f_len_path",
    "f_len_query",
    "f_count_dots",
    "f_count_hyphens",
    "f_count_at",
    "f_count_question",
    "f_count_percent",
    "f_count_equal",
    "f_has_ip_address",
    "f_entropy_url",
    "f_entropy_domain",
    "f_digit_ratio_url",
    "f_subdomain_depth",
    "f_has_suspicious_keywords",
    "f_tld_is_suspicious",
]

# Snapshot PSL đi kèm thư viện. Không tải danh sách hậu tố qua mạng khi trích đặc trưng.
_TLD_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())


def shannon_entropy(value: str) -> float:
    """Shannon entropy (bit) trên phân phối ký tự."""
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


class _EmptyExtract:
    subdomain = ""
    domain = ""
    suffix = ""
    registered_domain = ""


def _is_ip(host: str) -> bool:
    if not host:
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class ParsedURL:
    raw: str
    host: str
    path: str
    query: str
    subdomain: str
    registered_domain: str
    suffix: str


def parse_url(url: str) -> ParsedURL:
    """Tách host, path, query và registered domain. Không ném lỗi với URL hỏng."""
    raw = (url or "").strip()
    candidate = raw if "://" in raw else (f"http://{raw}" if raw else "http://")
    try:
        parsed = urlparse(candidate)
    except ValueError:
        parsed = urlparse("http://")

    host = parsed.hostname or ""
    try:
        extracted = _TLD_EXTRACT(candidate)
    except Exception:
        extracted = _EmptyExtract()

    try:
        registered = extracted.top_domain_under_public_suffix or ""
    except AttributeError:
        registered = extracted.registered_domain or ""
    if not registered and _is_ip(host):
        registered = host
    if not registered:
        registered = host or "unknown"

    return ParsedURL(
        raw=raw,
        host=host,
        path=parsed.path or "",
        query=parsed.query or "",
        subdomain=extracted.subdomain or "",
        registered_domain=registered.lower(),
        suffix=(extracted.suffix or "").lower(),
    )


def registered_domain_of(url: str) -> str:
    return parse_url(url).registered_domain


def extract_lexical(url: str) -> dict[str, float]:
    return extract_lexical_from_parsed(parse_url(url))


def extract_lexical_from_parsed(parsed: ParsedURL) -> dict[str, float]:
    raw = parsed.raw
    keyword_source = f"{parsed.subdomain}/{parsed.path}?{parsed.query}".lower()
    keyword_hits = sum(keyword_source.count(word) for word in SUSPICIOUS_KEYWORDS)
    suffix_last = parsed.suffix.split(".")[-1] if parsed.suffix else ""
    suspicious_tld = 1.0 if suffix_last in SUSPICIOUS_TLDS or parsed.suffix in SUSPICIOUS_TLDS else 0.0
    if parsed.subdomain:
        subdomain_depth = float(len([part for part in parsed.subdomain.split(".") if part]))
    else:
        subdomain_depth = 0.0
    digits = sum(character.isdigit() for character in raw)

    return {
        "f_len_url": float(len(raw)),
        "f_len_domain": float(len(parsed.host)),
        "f_len_path": float(len(parsed.path)),
        "f_len_query": float(len(parsed.query)),
        "f_count_dots": float(raw.count(".")),
        "f_count_hyphens": float(raw.count("-")),
        "f_count_at": float(raw.count("@")),
        "f_count_question": float(raw.count("?")),
        "f_count_percent": float(raw.count("%")),
        "f_count_equal": float(raw.count("=")),
        "f_has_ip_address": 1.0 if _is_ip(parsed.host) else 0.0,
        "f_entropy_url": float(shannon_entropy(raw)),
        "f_entropy_domain": float(shannon_entropy(parsed.host)),
        "f_digit_ratio_url": float(digits / len(raw)) if raw else 0.0,
        "f_subdomain_depth": subdomain_depth,
        "f_has_suspicious_keywords": float(keyword_hits),
        "f_tld_is_suspicious": suspicious_tld,
    }
