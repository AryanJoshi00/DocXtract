import random
from decimal import Decimal

import generate_dataset as generator
import pytest

from docxtract.normalize import find_dates, gstin_is_valid, parse_amount, words_to_amount


@pytest.mark.parametrize("text, iso", [
    ("05/03/2026", "2026-03-05"),        # day first
    ("5-3-26", "2026-03-05"),
    ("12.11.2025", "2025-11-12"),
    ("2026-03-05", "2026-03-05"),
    ("5 March 2026", "2026-03-05"),
    ("5th March, 2026", "2026-03-05"),
    ("05-Mar-2026", "2026-03-05"),
    ("March 5, 2026", "2026-03-05"),
    ("12/25/2026", "2026-12-25"),        # can only be month first
    ("29/02/2028", "2028-02-29"),
])
def test_date_formats(text, iso):
    assert [(value, valid) for _, _, value, valid in find_dates(f"on {text}.")] == [(iso, True)]


@pytest.mark.parametrize("text", ["31/02/2026", "29/02/2026", "31 April 2026", "00/01/2026"])
def test_impossible_dates_are_kept_and_marked(text):
    assert [(value, valid) for _, _, value, valid in find_dates(text)] == [(text, False)]


@pytest.mark.parametrize("text", ["version 3.14", "ref 25-26/651", "10.0.19041", "INV-2026-0042", "call 1-800"])
def test_things_that_are_not_dates(text):
    assert find_dates(text) == []


@pytest.mark.parametrize("text, value", [
    ("₹ 1,23,456.50", "123456.50"),
    ("Rs. 5,000/-", "5000.00"),
    ("INR 100000", "100000.00"),
    ("$1,234.99", "1234.99"),
    ("₹2.5 lakh", "250000.00"),
    ("Rs 3 crore", "30000000.00"),
])
def test_amounts(text, value):
    assert parse_amount(text) == Decimal(value)


def test_words_round_trip_against_the_generator():
    rng = random.Random(3)
    for _ in range(500):
        amount = Decimal(rng.randrange(1, 10**9)) / 100
        assert words_to_amount(generator.amount_in_words(amount)) == amount


def test_unknown_wording_is_not_guessed():
    assert words_to_amount("Rupees one dozen only") is None
    assert words_to_amount("Rupees Only") is None


def test_gstin_check_digit():
    rng = random.Random(4)
    for _ in range(200):
        assert gstin_is_valid(generator.gstin(rng, "27"))
        assert not gstin_is_valid(generator.gstin(rng, "27", valid=False))
    assert not gstin_is_valid("27ZZZZ")
