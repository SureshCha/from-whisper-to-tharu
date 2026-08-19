"""Scrape Webonary MP-Tharu dictionary for Tharu-Nepali word/phrase pairs.

Webonary blocks urllib/requests (403), so this script uses playwright — a real
Chromium browser — which loads pages exactly like a human would.

Installation (one-time):
    pip install playwright
    playwright install chromium

Usage:
    python -m data_acquisition.dictionary.scrape_webonary
    python -m data_acquisition.dictionary.scrape_webonary --headless false   # watch browser
    python -m data_acquisition.dictionary.scrape_webonary --max-pages 5      # quick test

Output:
    data_acquisition/dictionary/out/webonary_tharu_nepali.tsv
    Columns: tharu_word TAB nepali_gloss TAB english_gloss TAB pos TAB example_tharu TAB example_nepali
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import time
from pathlib import Path

# Fix Windows console encoding for Devanagari output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

_HERE = Path(__file__).resolve().parent
_OUT = _HERE / "out" / "webonary_tharu_nepali.tsv"

BASE_URL = "https://www.webonary.org/mp-tharu"
BROWSE_URL = BASE_URL + "/browse/browse-vernacular/?lang=en"

# Devanagari letters used in Tharu/Nepali for the alphabet nav
_DEVA_LETTERS = list("अआइईउऊएऐओऔकखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह")


def _extract_entries(page_html: str) -> list[dict]:
    """Parse entry HTML from a Webonary browse page.

    Webonary uses these CSS classes (inspected from live site):
      .entry          — one dictionary entry
      .headword       — the Tharu headword
      .senseContent   — wraps one sense (can be multiple per entry)
      .definition     — Nepali definition text
      .definitionL2   — English definition (secondary)
      .partOfSpeech   — grammatical category
      .example        — example sentence container
      .exampleContent — Tharu example sentence text
      .translationL1  — Nepali translation of the example
    """
    try:
        from bs4 import BeautifulSoup  # type: ignore
    except ImportError:
        print("ERROR: beautifulsoup4 not installed. Run: pip install beautifulsoup4", file=sys.stderr)
        sys.exit(1)

    soup = BeautifulSoup(page_html, "html.parser")
    entries = []

    for entry_div in soup.select(".entry"):
        headword_el = entry_div.select_one(".headword")
        if not headword_el:
            continue
        headword = headword_el.get_text(strip=True)

        for sense in entry_div.select(".senseContent") or [entry_div]:
            pos_el = sense.select_one(".partOfSpeech")
            def_el = sense.select_one(".definition")
            def2_el = sense.select_one(".definitionL2")

            pos = pos_el.get_text(strip=True) if pos_el else ""
            nepali_def = def_el.get_text(strip=True) if def_el else ""
            english_def = def2_el.get_text(strip=True) if def2_el else ""

            # collect example sentences
            ex_th = ex_ne = ""
            ex_el = sense.select_one(".exampleContent")
            tr_el = sense.select_one(".translationL1")
            if ex_el:
                ex_th = ex_el.get_text(strip=True)
            if tr_el:
                ex_ne = tr_el.get_text(strip=True)

            if headword and (nepali_def or english_def):
                entries.append({
                    "tharu_word": headword,
                    "nepali_gloss": nepali_def,
                    "english_gloss": english_def,
                    "pos": pos,
                    "example_tharu": ex_th,
                    "example_nepali": ex_ne,
                })
    return entries


def scrape(headless: bool = True, max_pages: int | None = None, delay: float = 1.5) -> list[dict]:
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except ImportError:
        print("ERROR: playwright not installed.", file=sys.stderr)
        print("Run: pip install playwright && playwright install chromium", file=sys.stderr)
        sys.exit(1)

    all_entries: list[dict] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        page = browser.new_page()

        # Load the browse index to discover letter navigation links
        print(f"Loading browse index: {BROWSE_URL}")
        page.goto(BROWSE_URL, wait_until="networkidle", timeout=30000)
        time.sleep(delay)

        # Collect all letter/page links from the nav
        letter_links: list[str] = []
        for a in page.query_selector_all("a[href*='browse-vernacular']"):
            href = a.get_attribute("href") or ""
            if href and href not in letter_links:
                letter_links.append(href)

        # Also try building letter URLs directly if nav wasn't found
        if not letter_links:
            print("  No letter nav found — building URLs from Devanagari alphabet.")
            for letter in _DEVA_LETTERS:
                letter_links.append(f"{BROWSE_URL}&letter={letter}")

        if max_pages:
            letter_links = letter_links[:max_pages]

        print(f"  Found {len(letter_links)} letter/page URL(s) to scrape.")

        for i, url in enumerate(letter_links, 1):
            if not url.startswith("http"):
                url = BASE_URL + url
            print(f"  [{i:03d}/{len(letter_links)}] {url}", end=" ... ")
            try:
                page.goto(url, wait_until="networkidle", timeout=20000)
                time.sleep(delay)
                html = page.content()
                entries = _extract_entries(html)
                all_entries.extend(entries)
                print(f"{len(entries)} entries")
            except Exception as e:
                print(f"SKIP ({e})")
            time.sleep(delay * 0.5)

        browser.close()

    return all_entries


def main() -> None:
    ap = argparse.ArgumentParser(description="Scrape Webonary MP-Tharu dictionary via real browser.")
    ap.add_argument("--headless", type=lambda x: x.lower() != "false", default=True,
                    help="Run browser headlessly (default: true). Use --headless false to watch.")
    ap.add_argument("--max-pages", type=int, default=None,
                    help="Limit number of letter pages scraped (for testing).")
    ap.add_argument("--delay", type=float, default=1.5,
                    help="Seconds to wait between page loads (default: 1.5).")
    ap.add_argument("--out", default=str(_OUT), help="Output TSV path.")
    args = ap.parse_args()

    print("Webonary MP-Tharu scraper (uses real Chromium browser to bypass bot detection)")
    print("=" * 70)

    entries = scrape(headless=args.headless, max_pages=args.max_pages, delay=args.delay)

    if not entries:
        print("\nNo entries extracted. Try --headless false to debug the browser.")
        sys.exit(1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "tharu_word", "nepali_gloss", "english_gloss", "pos",
            "example_tharu", "example_nepali",
        ], delimiter="\t")
        writer.writeheader()
        writer.writerows(entries)

    # Also write a plain Tharu-Nepali pairs TSV compatible with the parallel corpus format
    pairs_out = out.parent / "webonary_pairs.tsv"
    with pairs_out.open("w", encoding="utf-8", newline="") as fh:
        writer2 = csv.writer(fh, delimiter="\t")
        for e in entries:
            if e["tharu_word"] and e["nepali_gloss"]:
                writer2.writerow([e["tharu_word"], e["nepali_gloss"]])
            # Also add example sentences as parallel pairs if present
            if e["example_tharu"] and e["example_nepali"]:
                writer2.writerow([e["example_tharu"], e["example_nepali"]])

    print(f"\nExtracted {len(entries):,} dictionary entries.")
    print(f"  Full output:  {out}")
    print(f"  Pairs TSV:    {pairs_out}")
    print(f"\nTo add to MT corpus, append {pairs_out.name} to data/parallel/tharu_nepali.tsv")
    print("Then run: python -m src.data_prep.run_all --config configs/data.yaml")


if __name__ == "__main__":
    main()
