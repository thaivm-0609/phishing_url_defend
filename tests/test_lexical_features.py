"""Kiểm thử đặc trưng từ vựng trên các URL đặc biệt."""

from __future__ import annotations

import math

from src.features.extractor import FEATURE_COLUMNS
from src.features.lexical import extract_lexical, shannon_entropy


def test_feature_columns_do_not_include_raw_identifiers():
    forbidden = {"url", "registered_domain", "domain", "collected_at", "source", "label"}
    assert forbidden.isdisjoint(FEATURE_COLUMNS)


def test_entropy_of_constant_and_empty_strings():
    assert shannon_entropy("") == 0
    assert shannon_entropy("aaaa") == 0
    assert shannon_entropy("ab") > 0


def test_ipv4_host_and_keyword_in_path():
    features = extract_lexical("http://1.2.3.4/login")
    assert features["f_has_ip_address"] == 1
    assert features["f_has_suspicious_keywords"] >= 1
    assert features["f_subdomain_depth"] == 0


def test_ipv6_host():
    features = extract_lexical("http://[2001:db8::1]/login")
    assert features["f_has_ip_address"] == 1
    assert features["f_len_domain"] == len("2001:db8::1")


def test_custom_port_is_not_part_of_domain_length():
    features = extract_lexical("http://example.com:8443/a")
    assert features["f_len_domain"] == len("example.com")
    assert features["f_has_ip_address"] == 0
    assert features["f_len_path"] == len("/a")


def test_at_sign_userinfo():
    features = extract_lexical("http://user:pass@example.com/reset")
    assert features["f_count_at"] >= 1
    assert features["f_has_ip_address"] == 0
    assert features["f_len_domain"] == len("example.com")


def test_deep_subdomain_and_spec_example():
    spec = extract_lexical("http://login.secure.example.com/a")
    assert spec["f_subdomain_depth"] == 2
    deep = extract_lexical("http://a.b.c.d.example.com/p")
    assert deep["f_subdomain_depth"] == 4


def test_suspicious_keywords_are_counted():
    features = extract_lexical("http://login.example.com/verify")
    assert features["f_has_suspicious_keywords"] >= 2


def test_suspicious_tld_flag():
    assert extract_lexical("http://safe.example.tk/a")["f_tld_is_suspicious"] == 1
    assert extract_lexical("https://example.com/")["f_tld_is_suspicious"] == 0


def test_digit_ratio_and_character_counts():
    url = "http://123.com/456"
    features = extract_lexical(url)
    assert features["f_digit_ratio_url"] == sum(character.isdigit() for character in url) / len(url)
    assert features["f_count_dots"] == url.count(".")
    assert math.isclose(features["f_digit_ratio_url"], 6 / 18)


def test_unicode_and_punycode_do_not_crash():
    unicode_features = extract_lexical("http://ví-dụ.vn/đường")
    punycode_features = extract_lexical("http://xn--p1ai.example.com/path")
    assert unicode_features["f_len_url"] > 0
    assert punycode_features["f_has_ip_address"] == 0
    assert punycode_features["f_subdomain_depth"] >= 1
