"""Tests for experience and seniority extraction."""

from analyzer.experience import (
    check_experience,
    extract_jd_required_years,
    extract_resume_years,
)


def test_extract_jd_required_years() -> None:
    """Extract required years from JD text."""
    assert extract_jd_required_years("3+ years Python experience") == 3
    assert extract_jd_required_years("No years mentioned") is None


def test_extract_resume_years_from_ranges_and_explicit() -> None:
    """Estimate resume years from date ranges and explicit mentions."""
    assert extract_resume_years("Software Engineer (2020 - 2024)") == 4
    assert extract_resume_years("5+ years of experience in Python") == 5


def test_check_experience_comparison() -> None:
    """Compare resume years against JD required years."""
    res_ok = check_experience("2019 - 2024 Software Engineer", "Requires 3+ years")
    assert res_ok.meets_requirement is True

    res_short = check_experience("2023 - 2024 Intern", "Requires 3+ years")
    assert res_short.meets_requirement is False
