"""Đặc trưng DNS / RDAP / WHOIS. Mỗi truy vấn host bị chặn ở mức 2 giây."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Any, Callable

import dns.exception
import dns.resolver
import numpy as np

logger = logging.getLogger(__name__)

NETWORK_COLUMNS: list[str] = [
    "f_dns_has_a_record",
    "f_dns_ip_count",
    "f_dns_has_mx_record",
    "f_domain_age_days",
    "f_dns_ttl",
]

RESEARCH_USER_AGENT = "SecurityResearchBot/1.0 (academic; phishing-url-defense)"
_MAX_TIMEOUT = 2.0


def _nan_features() -> dict[str, float]:
    return {column: float(np.nan) for column in NETWORK_COLUMNS}


def _cap_timeout(timeout: float) -> float:
    value = float(timeout)
    if value <= 0:
        return _MAX_TIMEOUT
    return min(value, _MAX_TIMEOUT)


def _ascii_host(host: str) -> str:
    try:
        return host.encode("idna").decode("ascii")
    except Exception:
        return host


def _is_ip(host: str) -> bool:
    from src.features.lexical import _is_ip as lexical_is_ip

    return lexical_is_ip(host)


def _build_resolver(timeout: float) -> dns.resolver.Resolver:
    resolver = dns.resolver.Resolver()
    resolver.timeout = timeout
    resolver.lifetime = timeout
    return resolver


def _resolve(resolver: dns.resolver.Resolver, host: str, record_type: str) -> Any | None:
    try:
        return resolver.resolve(host, record_type, lifetime=resolver.lifetime)
    except (
        dns.resolver.NXDOMAIN,
        dns.resolver.NoAnswer,
        dns.resolver.NoNameservers,
        dns.exception.Timeout,
    ):
        return None
    except Exception:
        logger.debug("DNS %s %s failed", record_type, host, exc_info=True)
        return None


def _age_from_rdap_payload(payload: dict[str, Any]) -> float | None:
    for event in payload.get("events") or []:
        action = str(event.get("eventAction", "")).lower()
        if action not in {"registration", "registered"}:
            continue
        raw_date = event.get("eventDate")
        if not raw_date:
            continue
        try:
            created = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00"))
        except ValueError:
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - created).days
        if age_days >= 0:
            return float(age_days)
    return None


def _default_rdap_get(domain: str, timeout: float) -> dict[str, Any] | None:
    import httpx

    url = f"https://rdap.org/domain/{domain}"
    try:
        response = httpx.get(
            url,
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": RESEARCH_USER_AGENT, "Accept": "application/rdap+json, application/json"},
        )
    except Exception:
        logger.debug("RDAP lookup failed for %s", domain, exc_info=True)
        return None
    if response.status_code != 200:
        return None
    try:
        payload = response.json()
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _whois_age_days(domain: str, timeout: float) -> float:
    result: dict[str, float] = {}

    def _run() -> None:
        try:
            import whois
        except Exception:
            return
        try:
            record = whois.whois(domain)
            created = getattr(record, "creation_date", None)
        except Exception:
            return
        if isinstance(created, list):
            created = next((item for item in created if item is not None), None)
        if created is None:
            return
        try:
            if getattr(created, "tzinfo", None) is None:
                created = created.replace(tzinfo=timezone.utc)
            age_days = (datetime.now(timezone.utc) - created).days
        except Exception:
            return
        if age_days >= 0:
            result["age"] = float(age_days)

    worker = threading.Thread(target=_run, name=f"whois-{domain}", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        return float(np.nan)
    return float(result.get("age", np.nan))


def domain_age_days(
    domain: str,
    timeout: float,
    rdap_get: Callable[[str, float], dict[str, Any] | None] | None = None,
    use_whois: bool = True,
) -> float:
    """Số ngày kể từ ngày đăng ký. Trả về NaN khi WHOIS ẩn hoặc truy vấn lỗi."""
    timeout = _cap_timeout(timeout)
    getter = rdap_get or _default_rdap_get
    payload = getter(domain, timeout)
    if isinstance(payload, dict):
        age = _age_from_rdap_payload(payload)
        if age is not None:
            return age
    if not use_whois:
        return float(np.nan)
    return _whois_age_days(domain, timeout)


def lookup_network_features(
    host: str,
    timeout: float = _MAX_TIMEOUT,
    resolver: dns.resolver.Resolver | None = None,
    rdap_get: Callable[[str, float], dict[str, Any] | None] | None = None,
    use_whois: bool = True,
) -> dict[str, float]:
    """Tra cứu thụ động một hostname. Không tải nội dung HTTP của host đó."""
    timeout = _cap_timeout(timeout)
    cleaned = (host or "").strip().lower().strip(".")
    if not cleaned or any(character in cleaned for character in "/\\@? #"):
        features = _nan_features()
        features["f_dns_has_a_record"] = 0.0
        features["f_dns_ip_count"] = 0.0
        features["f_dns_has_mx_record"] = 0.0
        return features

    if _is_ip(cleaned):
        features = _nan_features()
        features["f_dns_has_a_record"] = 1.0
        features["f_dns_ip_count"] = 1.0
        features["f_dns_has_mx_record"] = 0.0
        return features

    ascii_host = _ascii_host(cleaned)
    active_resolver = resolver or _build_resolver(timeout)
    answer_a = _resolve(active_resolver, ascii_host, "A")
    answer_mx = _resolve(active_resolver, ascii_host, "MX")

    if answer_a is None:
        has_a = 0.0
        ip_count = 0.0
        ttl = float(np.nan)
    else:
        addresses = [getattr(item, "address", None) for item in answer_a]
        ip_count = float(sum(address is not None for address in addresses))
        has_a = 1.0 if ip_count > 0 else 0.0
        rrset = getattr(answer_a, "rrset", None)
        ttl_value = getattr(rrset, "ttl", None)
        ttl = float(ttl_value) if ttl_value is not None else float(np.nan)

    has_mx = 1.0 if answer_mx is not None and len(answer_mx) > 0 else 0.0
    age = domain_age_days(ascii_host, timeout, rdap_get=rdap_get, use_whois=use_whois)
    return {
        "f_dns_has_a_record": has_a,
        "f_dns_ip_count": ip_count,
        "f_dns_has_mx_record": has_mx,
        "f_domain_age_days": age,
        "f_dns_ttl": ttl,
    }


class NetworkFeatureLookup:
    """Bộ nhớ đệm trong tiến trình để không hỏi lại cùng một host trong một batch."""

    def __init__(
        self,
        timeout: float = _MAX_TIMEOUT,
        resolver: dns.resolver.Resolver | None = None,
        rdap_get: Callable[[str, float], dict[str, Any] | None] | None = None,
    ) -> None:
        self.timeout = _cap_timeout(timeout)
        self.resolver = resolver
        self.rdap_get = rdap_get
        self._cache: dict[str, dict[str, float]] = {}

    def features_for_host(self, host: str) -> dict[str, float]:
        key = (host or "").strip().lower()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        features = lookup_network_features(
            key,
            timeout=self.timeout,
            resolver=self.resolver,
            rdap_get=self.rdap_get,
        )
        self._cache[key] = features
        return features
