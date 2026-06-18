#!/usr/bin/env python3
"""
Analyzes a Limited Partnership Agreement PDF and extracts private market terms
using pattern matching and text analysis — no AI/API required.
"""

import re
import sys
import argparse
import textwrap
from dataclasses import dataclass, field
from typing import Optional
import pdfplumber


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Finding:
    term: str
    excerpt: str
    page: Optional[int] = None


@dataclass
class Category:
    name: str
    terms: list[dict]  # each dict: {name, patterns, hint}
    findings: dict = field(default_factory=dict)  # term name -> list[Finding]


# ---------------------------------------------------------------------------
# Term definitions (name, regex patterns, hint for display)
# ---------------------------------------------------------------------------

CATEGORIES: list[Category] = [
    Category("Fee Structure", [
        {
            "name": "Management Fee",
            "patterns": [
                r"management fee[s]?.{0,300}?(?:\d+[\.,]?\d*\s*%|\bpercent\b)",
                r"annual(?:ized)? fee.{0,200}?(?:\d+[\.,]?\d*\s*%|\bpercent\b)",
                r"(?:\d+[\.,]?\d*\s*%|\bpercent\b).{0,100}?management fee",
            ],
        },
        {
            "name": "Management Fee Offset",
            "patterns": [
                r"management fee offset.{0,400}",
                r"offset.{0,200}management fee",
                r"monitoring fee.{0,200}offset",
                r"fee offset.{0,300}",
            ],
        },
        {
            "name": "Management Fee Step-Down",
            "patterns": [
                r"step.?down.{0,300}",
                r"reduced.{0,100}management fee.{0,200}",
                r"management fee.{0,200}reduced.{0,100}post.invest",
            ],
        },
        {
            "name": "Carried Interest",
            "patterns": [
                r"carried interest.{0,400}",
                r"carry.{0,200}(?:\d+[\.,]?\d*\s*%|\bpercent\b)",
                r"(?:\d+[\.,]?\d*\s*%|\bpercent\b).{0,100}carry(?:\s|[^-])",
                r"performance fee.{0,300}",
            ],
        },
        {
            "name": "Organizational Expenses",
            "patterns": [
                r"organizational expense[s]?.{0,400}",
                r"formation expense[s]?.{0,300}",
                r"org(?:anization)?\.?\s+expense[s]?.{0,300}",
            ],
        },
        {
            "name": "Transaction / Monitoring Fees",
            "patterns": [
                r"transaction fee[s]?.{0,300}",
                r"monitoring fee[s]?.{0,300}",
                r"advisory fee[s]?.{0,300}",
                r"deal fee[s]?.{0,300}",
            ],
        },
    ]),

    Category("Economics & Returns", [
        {
            "name": "Hurdle Rate / Preferred Return",
            "patterns": [
                r"hurdle rate.{0,400}",
                r"preferred return.{0,400}",
                r"preferred.{0,100}(?:\d+[\.,]?\d*\s*%|\bpercent\b)",
                r"(?:\d+[\.,]?\d*\s*%|\bpercent\b).{0,100}preferred return",
                r"pref(?:erred)?.{0,200}(?:\d+[\.,]?\d*\s*%|\bpercent\b)",
            ],
        },
        {
            "name": "Distribution Waterfall",
            "patterns": [
                r"distribution waterfall.{0,500}",
                r"order of distribution[s]?.{0,500}",
                r"distributions shall be made.{0,500}",
                r"distribut.{0,100}(?:first|second|third|fourth).{0,300}",
                r"waterfall.{0,400}",
            ],
        },
        {
            "name": "Clawback",
            "patterns": [
                r"clawback.{0,500}",
                r"claw.?back.{0,400}",
                r"giveback.{0,400}",
                r"repay.{0,200}carried interest.{0,200}",
            ],
        },
        {
            "name": "Recycling",
            "patterns": [
                r"recycl.{0,400}",
                r"recycle.{0,400}",
                r"reinvest.{0,200}proceed[s]?.{0,200}",
                r"returned capital.{0,200}reinvest",
            ],
        },
        {
            "name": "Catch-Up",
            "patterns": [
                r"catch.?up.{0,400}",
                r"GP catch.?up.{0,400}",
            ],
        },
    ]),

    Category("Fund Structure & Timeline", [
        {
            "name": "Fund Term",
            "patterns": [
                r"fund term.{0,300}",
                r"term of the (?:fund|partnership).{0,300}",
                r"(?:fund|partnership).{0,50}term.{0,200}(?:year|anniv)",
                r"shall (?:continue|terminate).{0,300}(?:year|anniv)",
                r"dissolution.{0,200}(?:year|anniv)",
            ],
        },
        {
            "name": "Investment Period",
            "patterns": [
                r"investment period.{0,400}",
                r"commitment period.{0,400}",
                r"deployment period.{0,300}",
            ],
        },
        {
            "name": "Final Close / First Close",
            "patterns": [
                r"final closing.{0,400}",
                r"final close.{0,300}",
                r"first closing.{0,300}",
                r"first close.{0,300}",
                r"initial closing.{0,300}",
            ],
        },
        {
            "name": "GP Commitment",
            "patterns": [
                r"general partner.{0,100}commit.{0,300}",
                r"GP commit.{0,300}",
                r"sponsor commit.{0,300}",
                r"general partner(?:'s)? contribution.{0,300}",
            ],
        },
        {
            "name": "Minimum LP Commitment",
            "patterns": [
                r"minimum (?:capital )?commitment.{0,300}",
                r"minimum subscription.{0,300}",
                r"minimum invest.{0,300}",
            ],
        },
        {
            "name": "Fund Size / Target",
            "patterns": [
                r"target (?:size|capital|commitments?).{0,300}",
                r"maximum (?:size|capital|commitments?).{0,300}",
                r"hard cap.{0,300}",
                r"aggregate capital commitments.{0,300}",
            ],
        },
    ]),

    Category("Capital Management", [
        {
            "name": "Capital Calls / Drawdowns",
            "patterns": [
                r"capital call.{0,400}",
                r"drawdown.{0,400}",
                r"capital contribution notice.{0,400}",
                r"contribution notice.{0,300}",
                r"funding notice.{0,300}",
            ],
        },
        {
            "name": "Default / Missed Capital Call",
            "patterns": [
                r"default(?:ing)? (?:limited partner|LP).{0,400}",
                r"fail(?:ure)? to (?:fund|contribute|pay).{0,400}",
                r"defaulted commitment.{0,300}",
                r"defaulting investor.{0,300}",
            ],
        },
        {
            "name": "Distribution Timing",
            "patterns": [
                r"distributions?.{0,100}(?:shall|will|must).{0,200}(?:paid|made|distributed).{0,200}",
                r"distribut.{0,100}within.{0,200}(?:day|business day)",
                r"distribut.{0,100}(?:\d+)\s*(?:business )?days.{0,200}",
            ],
        },
        {
            "name": "NAV Calculation",
            "patterns": [
                r"net asset value.{0,400}",
                r"\bNAV\b.{0,300}",
                r"valuation policy.{0,400}",
                r"fair value.{0,300}",
                r"fair market value.{0,300}",
            ],
        },
    ]),

    Category("Governance & Control", [
        {
            "name": "LPAC / Advisory Committee",
            "patterns": [
                r"LPAC.{0,500}",
                r"LP advisory committee.{0,500}",
                r"limited partner advisory committee.{0,500}",
                r"advisory committee.{0,400}",
                r"advisory board.{0,300}",
            ],
        },
        {
            "name": "Key Man Provision",
            "patterns": [
                r"key.?man.{0,500}",
                r"key person.{0,500}",
                r"key individual.{0,400}",
                r"key executive.{0,300}",
                r"principal.{0,100}devot.{0,200}",
            ],
        },
        {
            "name": "No-Fault Dissolution",
            "patterns": [
                r"no.fault (?:removal|dissolution|termination).{0,400}",
                r"no.cause (?:removal|dissolution|termination).{0,400}",
                r"removal of the general partner.{0,400}",
                r"remove the general partner.{0,400}",
                r"dissolution.{0,100}vote.{0,200}",
            ],
        },
        {
            "name": "GP Removal / For Cause",
            "patterns": [
                r"removal for cause.{0,400}",
                r"cause.{0,100}removal.{0,300}",
                r"cause.{0,200}general partner.{0,300}",
                r"for cause.{0,300}",
            ],
        },
        {
            "name": "Excuse / Exclusion Rights",
            "patterns": [
                r"excus(?:e|al|ed).{0,400}",
                r"exclud.{0,200}(?:investment|deal).{0,200}",
                r"opt.out.{0,300}",
                r"excuse rights.{0,300}",
                r"investor may excuse.{0,300}",
            ],
        },
    ]),

    Category("LP Rights & Protections", [
        {
            "name": "Most Favored Nation (MFN)",
            "patterns": [
                r"most favou?red nation.{0,400}",
                r"\bMFN\b.{0,400}",
                r"most favou?red.{0,300}",
            ],
        },
        {
            "name": "Co-Investment Rights",
            "patterns": [
                r"co.invest.{0,400}",
                r"co.?investment right[s]?.{0,400}",
                r"co.?invest right[s]?.{0,300}",
                r"side.by.side.{0,300}",
            ],
        },
        {
            "name": "Side Letters",
            "patterns": [
                r"side letter[s]?.{0,400}",
                r"separate agreement[s]?.{0,200}(?:LP|investor|limited partner).{0,200}",
            ],
        },
        {
            "name": "Transfer Restrictions",
            "patterns": [
                r"transfer.{0,100}(?:restrict|prohibit|limit).{0,400}",
                r"transferability.{0,400}",
                r"may not transfer.{0,300}",
                r"assignment.{0,200}(?:restrict|prohibit|consent|prior approval).{0,300}",
                r"transfer of (?:limited partner|LP) interest.{0,400}",
            ],
        },
        {
            "name": "Indemnification",
            "patterns": [
                r"indemnif.{0,500}",
                r"indemnit.{0,400}",
                r"held harmless.{0,300}",
                r"exculpat.{0,400}",
            ],
        },
        {
            "name": "Confidentiality",
            "patterns": [
                r"confidential.{0,400}",
                r"non.disclosure.{0,300}",
                r"disclosure.{0,100}(?:restrict|prohibit|shall not).{0,300}",
            ],
        },
    ]),

    Category("Performance Metrics", [
        {
            "name": "IRR",
            "patterns": [
                r"internal rate of return.{0,400}",
                r"\bIRR\b.{0,400}",
                r"net IRR.{0,300}",
                r"gross IRR.{0,300}",
            ],
        },
        {
            "name": "TVPI / MOIC",
            "patterns": [
                r"\bTVPI\b.{0,400}",
                r"\bMOIC\b.{0,400}",
                r"total value.{0,100}paid.?in.{0,300}",
                r"multiple.{0,100}invested capital.{0,300}",
                r"multiple on invested capital.{0,300}",
            ],
        },
        {
            "name": "DPI",
            "patterns": [
                r"\bDPI\b.{0,400}",
                r"distribution.{0,100}paid.?in.{0,300}",
            ],
        },
        {
            "name": "RVPI",
            "patterns": [
                r"\bRVPI\b.{0,400}",
                r"residual value.{0,100}paid.?in.{0,300}",
            ],
        },
    ]),

    Category("Tax & Regulatory", [
        {
            "name": "ERISA",
            "patterns": [
                r"\bERISA\b.{0,500}",
                r"plan asset[s]?.{0,400}",
                r"benefit plan investor[s]?.{0,400}",
                r"25% limitation.{0,300}",
            ],
        },
        {
            "name": "UBTI / Tax Blocker",
            "patterns": [
                r"\bUBTI\b.{0,400}",
                r"unrelated business taxable income.{0,400}",
                r"blocker.{0,300}",
                r"blocker corp.{0,300}",
                r"tax.exempt.{0,200}invest.{0,200}",
            ],
        },
        {
            "name": "Withholding Tax",
            "patterns": [
                r"withholding tax.{0,400}",
                r"withholding.{0,200}(?:\d+[\.,]?\d*\s*%|\bpercent\b).{0,200}",
                r"tax withholding.{0,300}",
            ],
        },
        {
            "name": "FATCA / CRS",
            "patterns": [
                r"\bFATCA\b.{0,400}",
                r"\bCRS\b.{0,300}",
                r"foreign account tax compliance.{0,400}",
                r"common reporting standard.{0,400}",
            ],
        },
    ]),
]


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
    """Return list of (page_number, text) tuples."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        print(f"Extracting text from {total} pages...", file=sys.stderr)
        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            pages.append((i, text))
            if i % 20 == 0:
                print(f"  {i}/{total} pages...", file=sys.stderr)
    return pages


# ---------------------------------------------------------------------------
# Pattern matching
# ---------------------------------------------------------------------------

def clean_excerpt(text: str) -> str:
    """Normalize whitespace in an extracted excerpt."""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_matches(pages: list[tuple[int, str]], patterns: list[str]) -> list[Finding]:
    """Search all pages for any of the given patterns; return unique findings."""
    seen_excerpts: set[str] = set()
    findings: list[Finding] = []

    for page_num, page_text in pages:
        for pattern in patterns:
            try:
                for m in re.finditer(pattern, page_text, re.IGNORECASE | re.DOTALL):
                    start = max(0, m.start() - 100)
                    end = min(len(page_text), m.end() + 200)
                    # Expand to sentence boundaries where possible
                    while start > 0 and page_text[start] not in ".!?\n":
                        start -= 1
                    while end < len(page_text) and page_text[end] not in ".!?\n":
                        end += 1
                    excerpt = clean_excerpt(page_text[start:end + 1])
                    if len(excerpt) < 20:
                        continue
                    # Deduplicate near-identical excerpts
                    key = excerpt[:80].lower()
                    if key not in seen_excerpts:
                        seen_excerpts.add(key)
                        findings.append(Finding(term="", excerpt=excerpt, page=page_num))
            except re.error:
                pass

    # Limit to the 3 most relevant (earliest / richest) findings per term
    return findings[:3]


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze(pdf_path: str) -> list[Category]:
    pages = extract_pages(pdf_path)
    if not any(text for _, text in pages):
        print("Error: No text could be extracted from the PDF.", file=sys.stderr)
        sys.exit(1)

    print("Scanning for private market terms...", file=sys.stderr)
    for category in CATEGORIES:
        for term_def in category.terms:
            name = term_def["name"]
            findings = find_matches(pages, term_def["patterns"])
            category.findings[name] = findings

    return CATEGORIES


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

INDENT = "    "
WRAP = 100


def wrap(text: str, indent: str = INDENT) -> str:
    return textwrap.fill(text, width=WRAP, initial_indent=indent, subsequent_indent=indent)


def print_report(pdf_path: str, categories: list[Category]) -> None:
    print("=" * WRAP)
    print("PRIVATE MARKET TERMS ANALYSIS")
    print(f"Source: {pdf_path}")
    print("=" * WRAP)

    total_found = 0
    total_terms = 0

    for category in categories:
        found_in_cat = {
            name: findings
            for name, findings in category.findings.items()
            if findings
        }
        not_found_in_cat = [
            name for name, findings in category.findings.items() if not findings
        ]

        print(f"\n{'─' * WRAP}")
        print(f"  {category.name.upper()}")
        print(f"{'─' * WRAP}")

        for term_def in category.terms:
            name = term_def["name"]
            findings = category.findings.get(name, [])
            total_terms += 1

            if findings:
                total_found += 1
                print(f"\n  [FOUND] {name}")
                for i, f in enumerate(findings, 1):
                    pg = f"(p.{f.page})" if f.page else ""
                    label = f"  Excerpt {i} {pg}:" if len(findings) > 1 else f"  Excerpt {pg}:"
                    print(f"\n{label}")
                    print(wrap(f'"{f.excerpt}"'))
            else:
                print(f"\n  [NOT FOUND] {name}")

    print(f"\n{'=' * WRAP}")
    print(f"SUMMARY: {total_found} of {total_terms} terms found across {len(categories)} categories.")
    print("=" * WRAP)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan a Limited Partnership Agreement PDF for private market terms."
    )
    parser.add_argument("pdf_file", help="Path to the LP Agreement PDF")
    args = parser.parse_args()

    categories = analyze(args.pdf_file)
    print_report(args.pdf_file, categories)


if __name__ == "__main__":
    main()
