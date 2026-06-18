#!/usr/bin/env python3
"""
Analyzes a Limited Partnership Agreement PDF and extracts private market terms.
"""

import sys
import argparse
import pdfplumber
import anthropic

SYSTEM_PROMPT = """You are an expert in private equity and private markets fund documents,
specializing in Limited Partnership Agreements (LPAs). Your task is to analyze the provided
LP agreement text and extract all relevant private market terms, their definitions, and their
specific values or conditions as stated in the document.

Organize your findings into the following categories:

1. **Fee Structure**
   - Management Fee (rate, calculation basis, step-downs, offsets)
   - Carried Interest / Performance Fee (rate, type)
   - Organizational Expenses (cap, who bears them)
   - Other Fees

2. **Economics & Returns**
   - Hurdle Rate / Preferred Return (rate, type: simple vs. compound)
   - Carried Interest Rate
   - Distribution Waterfall (describe the waterfall structure step by step)
   - Clawback Provisions
   - Recycling Provisions

3. **Fund Structure & Timeline**
   - Fund Term (initial term + extensions)
   - Investment Period (duration + extension options)
   - Vintage Year / First Close / Final Close
   - GP Commitment (amount and/or percentage)
   - LP Commitment (minimum, typical)

4. **Capital Management**
   - Capital Call / Drawdown procedures (notice period, mechanics)
   - Default provisions for missed capital calls
   - Distribution mechanics (timing, frequency, conditions)
   - NAV Calculation methodology

5. **Governance & Control**
   - LPAC / LP Advisory Committee (composition, powers, quorum)
   - Key Man Provision (who qualifies, trigger, cure period, consequences)
   - No-Fault Dissolution rights
   - GP Removal provisions
   - Excuse / Exclusion Rights

6. **LP Rights & Protections**
   - Most Favored Nation (MFN) provisions
   - Co-investment Rights
   - Side Letter provisions / summary
   - Transfer Restrictions (LP interest transferability)
   - Indemnification (scope, limitations, insurance requirements)

7. **Performance Metrics & Definitions**
   - IRR definition and calculation method
   - TVPI / MOIC definition
   - DPI definition
   - RVPI definition
   - Any defined Benchmark or Target Returns

8. **Other Material Terms**
   - Confidentiality provisions
   - ERISA considerations
   - Tax provisions (UBTI, blocker structures)
   - Regulatory / Compliance provisions
   - Any other notable or unusual provisions

For each term found:
- State the term name clearly
- Quote or closely paraphrase the relevant provision from the document
- Note the page or section reference if discernible
- Flag any terms that appear unusual or LP-unfavorable with [NOTE]

If a term is NOT found in the document, explicitly state "Not found in document" for that term.

Be thorough, precise, and use exact figures (percentages, dollar amounts, days, etc.) where stated."""


def extract_pdf_text(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        print(f"Extracting text from {total_pages} pages...", file=sys.stderr)
        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if text:
                pages_text.append(f"--- Page {i} ---\n{text}")
            if i % 10 == 0:
                print(f"  Processed {i}/{total_pages} pages...", file=sys.stderr)
    return "\n\n".join(pages_text)


def analyze_lpa(pdf_path: str, model: str = "claude-opus-4-8") -> None:
    """Extract and analyze private market terms from an LPA PDF."""
    print(f"Loading PDF: {pdf_path}", file=sys.stderr)
    document_text = extract_pdf_text(pdf_path)

    if not document_text.strip():
        print("Error: Could not extract any text from the PDF.", file=sys.stderr)
        sys.exit(1)

    char_count = len(document_text)
    print(f"Extracted {char_count:,} characters of text.", file=sys.stderr)

    # Truncate if extremely large to stay within context limits (~750k chars ~ 200k tokens)
    max_chars = 750_000
    truncation_note = ""
    if char_count > max_chars:
        document_text = document_text[:max_chars]
        truncation_note = (
            f"\n[NOTE: Document was truncated to {max_chars:,} characters "
            f"({char_count:,} total) due to size constraints. "
            "Later sections of the document may not be reflected below.]\n"
        )
        print(
            f"Warning: Document truncated to {max_chars:,} characters.", file=sys.stderr
        )

    user_message = f"""Please analyze the following Limited Partnership Agreement and extract all private market terms,
their definitions, and specific values as instructed.
{truncation_note}
DOCUMENT TEXT:
{document_text}"""

    client = anthropic.Anthropic()

    print("\n" + "=" * 80, file=sys.stderr)
    print("Analyzing document with Claude...", file=sys.stderr)
    print("=" * 80 + "\n", file=sys.stderr)

    print("=" * 80)
    print("PRIVATE MARKET TERMS ANALYSIS")
    print(f"Document: {pdf_path}")
    print("=" * 80)
    print()

    with client.messages.stream(
        model=model,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print()
    print("\n" + "=" * 80)
    print("Analysis complete.")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze a Limited Partnership Agreement PDF for private market terms."
    )
    parser.add_argument("pdf_file", help="Path to the LP Agreement PDF file")
    parser.add_argument(
        "--model",
        default="claude-opus-4-8",
        help="Claude model to use (default: claude-opus-4-8)",
    )
    args = parser.parse_args()

    analyze_lpa(args.pdf_file, model=args.model)


if __name__ == "__main__":
    main()
