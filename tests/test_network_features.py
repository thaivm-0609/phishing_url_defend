"""Kiểm thử truy vấn mạng thụ động với resolver và RDAP giả lập."""

from __future__ import annotations

import math
from types import SimpleNamespace

import dns.resolver

from src.features.network import _cap_timeout, lookup_network_features


class _Answer(list):
    def __init__(self, items, ttl=None):
        super().__init__(items)
        self.rrset = SimpleNamespace(ttl=ttl)


class _SuccessResolver:
    lifetime = 2.0
    timeout = 2.0

    def resolve(self, host, record_type, lifetime=None):
        assert lifetime <= 2.0
        if record_type == "A":
            return _Answer(
                [SimpleNamespace(address="203.0.113.10"), SimpleNamespace(address="203.0.113.11")],
                ttl=120,
            )
        if record_type == "MX":
            return _Answer([SimpleNamespace(preference=10)], ttl=60)
        raise AssertionError(record_type)


class _MissingResolver:
    lifetime = 2.0
    timeout = 2.0

    def resolve(self, host, record_type, lifetime=None):
        raise dns.resolver.NXDOMAIN


def test_timeout_is_capped_at_two_seconds():
    assert _cap_timeout(9) == 2.0
    assert _cap_timeout(0.4) == 0.4


def test_successful_dns_and_rdap_lookup():
    def rdap_get(domain, timeout):
        assert timeout <= 2.0
        assert domain == "example.com"
        return {"events": [{"eventAction": "registration", "eventDate": "2020-01-01T00:00:00Z"}]}

    features = lookup_network_features(
        "example.com",
        timeout=2,
        resolver=_SuccessResolver(),
        rdap_get=rdap_get,
        use_whois=False,
    )
    assert features["f_dns_has_a_record"] == 1
    assert features["f_dns_ip_count"] == 2
    assert features["f_dns_has_mx_record"] == 1
    assert features["f_dns_ttl"] == 120
    assert features["f_domain_age_days"] > 1000


def test_nxdomain_and_timeout_become_zero_or_nan():
    features = lookup_network_features(
        "missing.example",
        resolver=_MissingResolver(),
        rdap_get=lambda domain, timeout: None,
        use_whois=False,
    )
    assert features["f_dns_has_a_record"] == 0
    assert features["f_dns_ip_count"] == 0
    assert features["f_dns_has_mx_record"] == 0
    assert math.isnan(features["f_dns_ttl"])
    assert math.isnan(features["f_domain_age_days"])


def test_ip_host_skips_external_lookup():
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Không được truy vấn mạng khi host đã là địa chỉ IP")

    features = lookup_network_features(
        "203.0.113.8",
        resolver=forbidden,
        rdap_get=forbidden,
        use_whois=False,
    )
    assert features["f_dns_has_a_record"] == 1
    assert features["f_dns_ip_count"] == 1
    assert features["f_dns_has_mx_record"] == 0
    assert math.isnan(features["f_domain_age_days"])
