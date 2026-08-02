#!/usr/bin/env python3
"""
build_aida_entity_passages.py

Enriches all 470k AIDA entity records with Wikipedia intro paragraphs,
producing a passages file for Hypencoder training.

Without descriptions, AIDA entity passages are just bare titles ("Germany"),
giving the passage encoder almost nothing to work with. This script adds the
Wikipedia intro paragraph so each passage becomes:

    "Germany [SEP] Germany, officially the Federal Republic of Germany,
     is a country in Central Europe..."

This mirrors the MedMentions setup where entity passages include canonical
name + synonyms, and is expected to significantly improve Hypencoder on AIDA.

Input:
    entities_path  — entities.json from the GET/AIDA data
                     flat list of 470k Wikipedia page titles
    HuggingFace `wikimedia/wikipedia` 20231101.en
                   — downloaded automatically on first run (~20GB, cached)

Output:
    out_path       — passages.jsonl, one record per entity:
                     {"cui": title, "text": "title [SEP] intro", "types": []}

    Entities with no matching Wikipedia article (title mismatch or missing page)
    fall back to title-only: {"cui": title, "text": title, "types": []}
    These are logged at the end.

Timing:
    First run  : 30-90 min (dataset download ~20GB + one full scan of 6.5M articles)
    Subsequent : 5-15 min  (dataset cached locally, just the scan)

Run from repo root:
    python3 src/build_aida_entity_passages.py

Or with custom paths:
    python3 src/build_aida_entity_passages.py \\
        --entities_path /path/to/entities.json \\
        --out_path data/processed/get/entities/passages.jsonl \\
        --max_intro_chars 1000
"""

import json
import argparse
import re
from pathlib import Path
from typing import Dict, Set


# ─── Defaults ─────────────────────────────────────────────────────────────────

DEFAULT_ENTITIES_PATH = Path("data/raw/get/data/entities.json")
DEFAULT_OUT_PATH      = Path("data/processed/get/entities/passages.jsonl")
DEFAULT_MAX_INTRO     = 1000   # characters — ~150 words, fits in 256 tokens


# ─── Intro extraction ─────────────────────────────────────────────────────────

def extract_intro(text: str, max_chars: int = DEFAULT_MAX_INTRO) -> str:
    """
    Extract the intro paragraph from a Wikipedia article.

    Wikipedia article text in HuggingFace starts with the intro before
    the first section header. We split on double newlines and take the
    first non-empty paragraph, then truncate at the nearest sentence
    boundary within max_chars.
    """
    if not text:
        return ""

    # Split into paragraphs on double newline
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return ""

    intro = paragraphs[0]

    # Remove Wikipedia markup artifacts that sometimes appear
    intro = re.sub(r"\s+", " ", intro).strip()

    if len(intro) <= max_chars:
        return intro

    # Truncate at the last sentence boundary within max_chars
    truncated = intro[:max_chars]
    last_period = truncated.rfind(".")
    if last_period > max_chars // 2:     # only cut at period if it's not too early
        return truncated[:last_period + 1]
    return truncated


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Build Hypencoder entity passages for AIDA using Wikipedia intros."
    )
    parser.add_argument(
        "--entities_path", default=str(DEFAULT_ENTITIES_PATH),
        help=f"Path to entities.json (flat list of Wikipedia titles). Default: {DEFAULT_ENTITIES_PATH}"
    )
    parser.add_argument(
        "--out_path", default=str(DEFAULT_OUT_PATH),
        help=f"Output passages.jsonl path. Default: {DEFAULT_OUT_PATH}"
    )
    parser.add_argument(
        "--max_intro_chars", type=int, default=DEFAULT_MAX_INTRO,
        help=f"Max characters to keep from intro paragraph. Default: {DEFAULT_MAX_INTRO}"
    )
    args = parser.parse_args()

    entities_path = Path(args.entities_path)
    out_path      = Path(args.out_path)

    print(f"\nEntities : {entities_path}")
    print(f"Output   : {out_path}")
    print(f"Max intro: {args.max_intro_chars} chars\n")

    # ── [1/4] Load entity titles ──────────────────────────────────────────────
    print("[1/4] Loading entity titles...")
    with open(entities_path) as f:
        titles = json.load(f)   # flat list of strings

    entity_set: Set[str] = set(titles)
    print(f"  {len(titles):,} entity titles loaded")
    print(f"  {len(entity_set):,} unique titles")

    # ── [2/4] Load Wikipedia dataset ─────────────────────────────────────────
    print("\n[2/4] Loading Wikipedia dataset (downloads ~20GB on first run, cached after)...")
    print("  This may take 30-90 minutes on first run...")
    from datasets import load_dataset
    wiki = load_dataset("wikimedia/wikipedia", "20231101.en", split="train")
    print(f"  {len(wiki):,} Wikipedia articles loaded")

    # ── [3/4] Build title → intro mapping ────────────────────────────────────
    print("\n[3/4] Scanning Wikipedia for entity title matches...")
    print("  (scanning all 6.5M articles to find your 470k entities)")

    title_to_intro: Dict[str, str] = {}
    n_checked = 0

    for article in wiki:
        title = article["title"]
        if title in entity_set:
            intro = extract_intro(article["text"], args.max_intro_chars)
            if intro:
                title_to_intro[title] = intro

        n_checked += 1
        if n_checked % 500_000 == 0:
            print(f"  {n_checked:,} articles scanned | {len(title_to_intro):,} entities matched so far")

    print(f"\n  Scan complete: {len(title_to_intro):,} / {len(entity_set):,} entities matched")

    # ── [4/4] Write output ────────────────────────────────────────────────────
    print("\n[4/4] Writing passages.jsonl...")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_with_intro  = 0
    n_title_only  = 0
    fallback_titles = []

    with open(out_path, "w") as f:
        for title in titles:
            intro = title_to_intro.get(title, "")
            if intro:
                passage = f"{title} [SEP] {intro}"
                n_with_intro += 1
            else:
                passage = title      # fallback: title only
                n_title_only += 1
                fallback_titles.append(title)

            record = {"cui": title, "text": passage, "types": []}
            f.write(json.dumps(record) + "\n")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n✓ Done.")
    print(f"  {n_with_intro:,} entities  — title + Wikipedia intro  ({n_with_intro/len(titles)*100:.1f}%)")
    print(f"  {n_title_only:,} entities  — title only (no Wikipedia match)  ({n_title_only/len(titles)*100:.1f}%)")
    print(f"\n  Written to: {out_path}")

    if fallback_titles:
        fallback_log = out_path.with_suffix(".fallback_titles.txt")
        with open(fallback_log, "w") as f:
            f.write("\n".join(fallback_titles))
        print(f"  Fallback titles logged to: {fallback_log}")
        print(f"\n  Sample fallback titles (title-only, no Wikipedia match):")
        for t in fallback_titles[:10]:
            print(f"    '{t}'")

    avg_chars = (
        sum(len(title_to_intro[t]) for t in title_to_intro) / max(n_with_intro, 1)
    )
    print(f"\n  Avg intro length: {avg_chars:.0f} chars")
    print(f"\n  To use this in Hypencoder training, point --entity_path at:")
    print(f"    {out_path}")


if __name__ == "__main__":
    main()
