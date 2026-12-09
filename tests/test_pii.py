import pytest

from gateway.pii import PII_TYPES_ALL, Redactor, detect, luhn_valid, verhoeff_check_digit, verhoeff_valid


def types(text):
    return [f.type for f in detect(text, PII_TYPES_ALL)]


def test_verhoeff_roundtrip():
    for base in ["23456789012", "99999999999", "20000000000"]:
        full = base + verhoeff_check_digit(base)
        assert verhoeff_valid(full)
        bad = full[:-1] + str((int(full[-1]) + 1) % 10)
        assert not verhoeff_valid(bad)


def test_luhn():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("mail me at a.b-c+tag@mail.example.co.in", ["email"]),
        ("call +91 98765 43210", ["phone"]),
        ("call 09876543210", ["phone"]),
        ("call (555) 867-5309", ["phone"]),
        ("aadhaar 2345 6789 0124", ["aadhaar"]),
        ("my aadhaar no is 2345 6789 0123", ["aadhaar"]),  # bad checksum, but labelled as Aadhaar
        ("PAN: ABCPK1234F", ["pan"]),
        ("card 4111-1111-1111-1111", ["credit_card"]),
        ("key sk-proj-abcdefghijklmnopqrstuvwxyz123456", ["secret"]),
        ("AKIAIOSFODNN7EXAMPLE", ["secret"]),
        ("server 10.0.0.12", ["ipv4"]),
    ],
)
def test_detects(text, expected):
    assert types(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Order ORD-482913 shipped on 12/05/2026",
        "Invoice INV-2024-00045 total Rs 12,450.00",
        "version 2.10.3",
        "pincode 560001",
        "random 12 digits 2345 6789 0123",  # fails Verhoeff and no Aadhaar context
        "card-like 4111 1111 1111 1112",  # fails Luhn
        "all same 0000 0000 0000 0000",
        "ABCDE12345",  # not a PAN shape
    ],
)
def test_no_false_positive(text):
    assert detect(text, [t for t in PII_TYPES_ALL if t != "ipv4"]) == []


def test_card_not_split_into_phone():
    assert types("pay with 4111 1111 1111 1111 now") == ["credit_card"]


def test_mask_mode():
    r = Redactor(types=list(PII_TYPES_ALL))
    out = r.redact("a@b.com and c@d.com, phone 9876543210")
    assert out == "[EMAIL] and [EMAIL], phone [PHONE]"
    assert r.counts == {"email": 2, "phone": 1}


def test_pseudonymize_is_stable_and_reversible():
    r = Redactor(types=["email"], mode="pseudonymize")
    out = r.redact("x@y.com wrote to z@y.com, cc x@y.com")
    assert out == "<EMAIL_1> wrote to <EMAIL_2>, cc <EMAIL_1>"
    assert r.restore("Reply to <EMAIL_2> and <EMAIL_1>") == "Reply to z@y.com and x@y.com"


def test_only_enabled_types():
    assert detect("a@b.com 9876543210", ["phone"])[0].type == "phone"
