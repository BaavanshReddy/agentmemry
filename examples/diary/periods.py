"""
periods.py: find a time period such as "last month" in a question.
"""

import re
from datetime import datetime, timedelta

MONTHS = [
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
]


def _month_start(year: int, month: int) -> datetime:
    """Start of a month. Month 0 is last December, month 13 is next January."""
    return datetime(year + (month - 1) // 12, (month - 1) % 12 + 1, 1)


def find_period(question: str, now: datetime = None):
    """
    Return (since, until) for the first period found, or (None, None).
    Weeks start on Monday. "In March" means the most recent March.
    """
    now = now or datetime.now()
    today = datetime(now.year, now.month, now.day)
    day = timedelta(days=1)
    week = today - today.weekday() * day
    fixed = {
        "today": (today, today + day),
        "yesterday": (today - day, today),
        "this week": (week, week + 7 * day),
        "last week": (week - 7 * day, week),
        "this month": (_month_start(now.year, now.month), _month_start(now.year, now.month + 1)),
        "last month": (_month_start(now.year, now.month - 1), _month_start(now.year, now.month)),
        "this year": (datetime(now.year, 1, 1), datetime(now.year + 1, 1, 1)),
        "last year": (datetime(now.year - 1, 1, 1), datetime(now.year, 1, 1)),
    }
    text = question.lower()
    for phrase, period in fixed.items():
        if re.search(rf"\b{phrase}\b", text):
            return period

    match = re.search(r"\b(?:last|past) (\d{1,4}) days\b", text)
    if match:
        return today - int(match[1]) * day, today + day

    match = re.search(rf"\b(?:in|during|since) ({'|'.join(MONTHS)})\b(?: (\d{{4}}))?", text)
    if match:
        month = MONTHS.index(match[1]) + 1
        year = int(match[2]) if match[2] else now.year - (month > now.month)
        until = _month_start(year, month + 1)
        if match[0].startswith("since"):
            until = today + day
        return _month_start(year, month), until
    return None, None
