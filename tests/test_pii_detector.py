"""Unit tests for checksum-validated PII & secret detection and redaction."""

from __future__ import annotations

from app.detectors.pii import PIIDetector, iban_valid, luhn_valid, ssn_valid


def test_luhn_checksum_filters_fake_card_numbers() -> None:
    assert luhn_valid("4532015112830366") is True  # Valid Visa Luhn
    assert luhn_valid("4532015112830367") is False  # Invalid Luhn check digit
    assert luhn_valid("0000000000000000") is False  # Trivial repeated digits


def test_ssn_and_iban_validators() -> None:
    assert ssn_valid("123-45-6789") is True
    assert ssn_valid("000-12-3456") is False
    assert ssn_valid("666-12-3456") is False
    assert ssn_valid("900-12-3456") is False
    assert iban_valid("DE89 3704 0044 0532 0130 00") is True
    assert iban_valid("DE00 3704 0044 0532 0130 00") is False


def test_detects_and_redacts_multiple_pii_and_secret_types() -> None:
    det = PIIDetector()
    text = (
        "Contact jane.doe@acme.example or (415) 555-0199 from 192.168.10.42. "
        "Card 4532-0151-1283-0366, SSN 123-45-6789, IBAN DE89 3704 0044 0532 0130 00, "
        "OpenAI key sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456, AWS AKIAIOSFODNN7EXAMPLE."
    )
    findings = det.inspect(text)
    found_types = {f.entity_type for f in findings}
    assert found_types == {
        "EMAIL",
        "PHONE_NUMBER",
        "IP_ADDRESS",
        "CREDIT_CARD",
        "US_SSN",
        "IBAN",
        "API_KEY",
    }

    redacted = det.redact(text, findings)
    assert "jane.doe@acme.example" not in redacted
    assert "4532-0151-1283-0366" not in redacted
    assert "123-45-6789" not in redacted
    assert "sk-proj-" not in redacted
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted
    assert "[REDACTED:EMAIL]" in redacted
    assert "[REDACTED:CREDIT_CARD]" in redacted
    assert "[REDACTED:US_SSN]" in redacted
    assert "[REDACTED:API_KEY]" in redacted

    # Ensure masked previews never expose full sensitive values
    for f in findings:
        assert "123-45-6789" not in f.masked_preview
        assert "4532-0151-1283-0366" not in f.masked_preview


def test_detects_jwt_and_private_key_pem() -> None:
    det = PIIDetector()
    jwt_val = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA...\n-----END RSA PRIVATE KEY-----"
    text = f"Auth: Bearer {jwt_val}\nKey:\n{pem}"
    findings = det.inspect(text)
    types = {f.entity_type for f in findings}
    assert "JWT_TOKEN" in types
    assert "PRIVATE_KEY" in types


def test_no_false_positives_on_invalid_luhn_or_versions() -> None:
    det = PIIDetector()
    text = "Release v1.2.3.4 shipped on 2026-11-30 with order id 4532-0151-1283-0367 and code 000-00-0000."
    findings = det.inspect(text)
    assert findings == []


def test_entity_type_filtering() -> None:
    det = PIIDetector()
    text = "Email bob@example.com, SSN 123-45-6789."
    findings = det.inspect(text, entity_types=["EMAIL"])
    assert len(findings) == 1
    assert findings[0].entity_type == "EMAIL"
