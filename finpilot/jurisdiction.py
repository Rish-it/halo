"""Keep each SFT row inside one jurisdiction's money conventions.

A row that deals in rupees (rupee marks, lakh, crore, Indian digit grouping or a rupee calculation) must not use US or UK
terms, and a row that deals in another currency must not use Indian number forms or mix in rupees.
"""

from __future__ import annotations

import json
import re

from fintools import TOOLS
from gen_data import UNIVERSAL

INDIA_ONLY_TOOLS = frozenset(TOOLS) - UNIVERSAL
RUPEE_MARK = re.compile(r"₹|\bRs\.?(?![a-z])|\bINR\b|\brupees?\b", re.IGNORECASE)
FOREIGN_MARK = re.compile(r"[$£€]\s?\d|\b(?:USD|GBP|EUR)\b|\b(?:dollars?|pounds?|euros?)\b", re.IGNORECASE)
INDIAN_FORM = re.compile(r"\blakhs?\b|\bcrores?\b|(?<![\d,])\d{1,2}(?:,\d{2})+,\d{3}(?![\d,])", re.IGNORECASE)
US_UK_TERM = re.compile(r"social security|\b40[13]\(?[kb]\)?|\bU\.[SK]\.|\broth\b|medicare|\bw-2\b|national insurance"
                        r"|certificate of deposit|\b(?:IRA|IRS|ISA|FICA|HMRC)\b", re.IGNORECASE)
US_UK_CAPITALS = re.compile(r"\b(?:CDs?|US|UK)\b")  # lower case these are ordinary words


def _row_text(row: dict) -> tuple[str, set[str]]:
    """Every non-system message's text and call arguments, and the currencies the row's calls use."""
    parts, currencies = [], set()
    for message in row["messages"]:
        if message["role"] == "system":
            continue
        parts.append(message.get("content") or "")
        for call in message.get("tool_calls") or []:
            name, args = call["function"]["name"], call["function"]["arguments"]
            args = json.loads(args) if isinstance(args, str) else args
            parts.append(json.dumps(args, ensure_ascii=False))
            if name in INDIA_ONLY_TOOLS:
                currencies.add("INR")
            elif name in UNIVERSAL:
                currencies.add(args.get("currency", "INR"))  # the calculators' default
            elif "currency" in args:
                currencies.add(args["currency"])
    return "\n".join(parts), currencies


def validate_jurisdiction(row: dict) -> None:
    """Raise ValueError when ``row`` mixes rupees with another currency or uses the wrong country's terms; system
    prompts are skipped because they describe every currency the assistant supports."""
    text, currencies = _row_text(row)
    forms = [m[0] for m in INDIAN_FORM.finditer(text)]
    rupees = "INR" in currencies or bool(RUPEE_MARK.search(text)) or bool(forms)
    foreign = bool(currencies - {"INR"}) or bool(FOREIGN_MARK.search(text))
    if foreign and forms:
        raise ValueError(f"Non-rupee row uses Indian number forms {forms}: {text[:200]!r}")
    if rupees and foreign:
        raise ValueError(f"Row mixes rupees with another currency: {text[:200]!r}")
    if rupees and (terms := US_UK_TERM.findall(text) + US_UK_CAPITALS.findall(text)):
        raise ValueError(f"Rupee row uses US or UK terms {terms}: {text[:200]!r}")
