#!/usr/bin/env python3
"""
build_get_synonym_entities.py

Parses canonical_enriched.jsonl (the same entity file used by Hypencoder's
passage encoder) and extracts ALL synonyms for each entity to build:

    entities_synonyms.json  — flat list of every synonym string (GET trie input)
    name_to_cui.json        — any synonym string → CUI (for CUI-level evaluation)
    cui_to_canonical.json   — CUI → canonical name (first synonym = preferred term)

WHY: Hypencoder benefits from synonyms + types + definitions through its passage
     encoder embedding. GET's equivalent is to put all synonyms in the trie so
     the model can generate any valid name for an entity and still get credit.
     Definitions and semantic types cannot go in the trie (too long to generate
     token-by-token) but synonym coverage gives GET the same surface-form
     awareness that Hypencoder's enriched passage gives it.

Parsing the enriched text field:
    canonical_enriched.jsonl uses a "|"-separated format:
        "Synonym1 | synonym2 | SYNONYM3 | [Semantic Type] Definition sentence."
    Synonyms are everything BEFORE the first "[Type]" tag or a long definition.
    Heuristics to detect where synonyms end:
      - token starts with "["  → semantic type marker, stop
      - token contains a period and is >60 chars → likely a definition sentence
      - token has >8 words → likely a definition phrase, stop

Run:
    python3 build_get_synonym_entities.py \\
        --entity_path data/processed/entities/canonical_enriched.jsonl \\
        --out_dir     data/raw/get/data/medmentions_sentence
"""

import json
import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Set

DEFAULT_ENTITY_PATH = Path(
    "data/processed/entities/canonical_enriched.jsonl"
)
DEFAULT_OUT_DIR = Path(
    "data/raw/get/data/medmentions_sentence"
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> List[Dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_json(obj, path: Path, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)
    print(f"  Wrote → {path}")


# ─── Synonym extraction ───────────────────────────────────────────────────────

def _looks_like_definition(token: str) -> bool:
    """
    Heuristic: is this token a definition sentence rather than a synonym?
      - starts with "[" → semantic type tag like [Neoplastic Process]
      - >8 words → likely a descriptive phrase/sentence
      - contains "." and is long → likely a definition sentence
    """
    t = token.strip()
    if t.startswith("["):
        return True
    words = t.split()
    if len(words) > 8:
        return True
    if "." in t and len(t) > 60:
        return True
    return False


def extract_synonyms(text: str) -> List[str]:
    """
    Split enriched text on " | " and collect tokens until we hit a definition
    or semantic type tag.

    Examples:
      "Breast Cancer | breast cancer | BREAST CANCER | [Neoplastic Process] A..."
      → ["Breast Cancer", "breast cancer", "BREAST CANCER"]

      "Aspirin | aspirin | ASA | Acetylsalicylic Acid | acetylsalicylic acid"
      → ["Aspirin", "aspirin", "ASA", "Acetylsalicylic Acid", "acetylsalicylic acid"]
    """
    parts = [p.strip() for p in text.split("|")]
    synonyms: List[str] = []
    for part in parts:
        if not part:
            continue
        if _looks_like_definition(part):
            break   # everything from here is type tags or definition
        synonyms.append(part)
    return synonyms


def extract_canonical(text: str) -> str:
    """First synonym = canonical (preferred) name."""
    syns = extract_synonyms(text)
    return syns[0] if syns else text.split("|")[0].strip()


# ─── Build mappings ───────────────────────────────────────────────────────────

MAX_CUIS_PER_SYNONYM = 10  # synonyms shared by more CUIs than this are category
                           # labels (e.g. "Pharmacologic Substance"), not real names


def build_synonym_maps(
    entity_path: Path,
) -> Tuple[List[str], Dict[str, str], Dict[str, str]]:
    """
    Returns:
        all_synonyms    : deduplicated list of all synonym strings (trie input)
        name_to_cui     : any synonym → CUI (for evaluation)
        cui_to_canonical: CUI → canonical name (for reporting / fallback)
    """
    records = load_jsonl(entity_path)

    # First pass: collect all synonyms and track how many CUIs each maps to
    cui_to_canonical: Dict[str, str] = {}
    cui_to_syns: Dict[str, List[str]] = {}
    syn_cui_set: Dict[str, set] = defaultdict(set)  # syn → set of CUIs it appears in

    n_entities = 0
    n_synonyms_total = 0
    n_single_name = 0

    for rec in records:
        cui  = rec["cui"]
        text = rec.get("text", "").strip()
        syns = extract_synonyms(text)

        if not syns:
            syns = [text.split("|")[0].strip()]
            n_single_name += 1

        cui_to_canonical[cui] = syns[0]
        cui_to_syns[cui] = syns
        n_entities += 1
        n_synonyms_total += len(syns)

        for syn in syns:
            if syn:
                syn_cui_set[syn].add(cui)

    # Filter out category labels: synonyms shared by too many CUIs are UMLS
    # semantic type labels (e.g. "Pharmacologic Substance" → 2000+ CUIs), not
    # real entity names. These pollute the trie and break CUI-level evaluation.
    category_labels = {s for s, cuis in syn_cui_set.items()
                       if len(cuis) > MAX_CUIS_PER_SYNONYM}
    if category_labels:
        print(f"  Filtered {len(category_labels):,} category labels "
              f"(shared by >{MAX_CUIS_PER_SYNONYM} CUIs, e.g. semantic type names):")
        examples = sorted(category_labels, key=lambda s: -len(syn_cui_set[s]))[:5]
        for s in examples:
            print(f"    '{s}' shared by {len(syn_cui_set[s]):,} CUIs")

    # Second pass: build name_to_cui excluding category labels
    name_to_cui: Dict[str, str] = {}
    real_collisions: Dict[str, List[str]] = defaultdict(list)

    for cui, syns in cui_to_syns.items():
        for syn in syns:
            if not syn or syn in category_labels:
                continue
            if syn in name_to_cui and name_to_cui[syn] != cui:
                real_collisions[syn].append(cui)
            name_to_cui[syn] = cui

    all_synonyms = list(name_to_cui.keys())

    # Report genuine collisions (rare, not category labels)
    if real_collisions:
        print(f"  NOTE: {len(real_collisions):,} synonyms still map to >1 CUI after "
              f"filtering (genuine ambiguity — last-writer wins):")
        for s, cuis in list(real_collisions.items())[:3]:
            print(f"    '{s}' ← {[name_to_cui[s]] + cuis}")

    avg_syns = n_synonyms_total / max(n_entities, 1)
    print(f"  {n_entities:,} entities → {len(all_synonyms):,} unique synonyms "
          f"(avg {avg_syns:.1f} per entity, after filtering category labels)")
    if n_single_name:
        print(f"  NOTE: {n_single_name:,} entities had no extractable synonyms")

    return all_synonyms, name_to_cui, cui_to_canonical


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Extract all synonyms from canonical_enriched.jsonl for GET trie + evaluation."
        )
    )
    parser.add_argument(
        "--entity_path", default=str(DEFAULT_ENTITY_PATH),
        help=f"Path to canonical_enriched.jsonl (default: {DEFAULT_ENTITY_PATH})"
    )
    parser.add_argument(
        "--out_dir", default=str(DEFAULT_OUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUT_DIR})"
    )
    args = parser.parse_args()

    entity_path = Path(args.entity_path)
    out_dir     = Path(args.out_dir)

    print(f"\nEntity file : {entity_path}")
    print(f"Output dir  : {out_dir}")

    print("\n[1/2] Parsing synonyms from enriched entity file...")
    all_synonyms, name_to_cui, cui_to_canonical = build_synonym_maps(entity_path)

    print("\n[2/2] Writing output files...")
    write_json(all_synonyms,     out_dir / "entities_synonyms.json")
    write_json(name_to_cui,      out_dir / "name_to_cui.json")
    write_json(cui_to_canonical, out_dir / "cui_to_canonical.json")

    # Quick sanity check
    print(f"\nSanity check:")
    test_entries = list(name_to_cui.items())[:3]
    for name, cui in test_entries:
        canonical = cui_to_canonical.get(cui, "?")
        print(f"  '{name}' → {cui} (canonical: '{canonical}')")

    print(f"\n✓ Done.")
    print(f"  entities_synonyms.json : {len(all_synonyms):,} entries → use as --label_set_file for GET")
    print(f"  name_to_cui.json       : {len(name_to_cui):,} entries → use in evaluate_get_sentence.py")
    print(f"  cui_to_canonical.json  : {len(cui_to_canonical):,} entries → CUI → preferred name")


if __name__ == "__main__":
    main()
