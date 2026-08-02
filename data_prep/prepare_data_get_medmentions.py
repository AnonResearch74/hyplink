#!/usr/bin/env python3
"""
prepare_data_get_medmentions.py

Converts MedMentions abstract-level records into the GET/AIDA input format
so that GET can be trained and evaluated on MedMentions.

Reads from:
    Entity file  : medmentions_canonical_entities.jsonl
                   fields: {cui, text, types}
    Abstract data: abstract_level_{train,dev,test}.jsonl
                   fields: {doc_id, text, gold_cuis, type_map, split}

Writes to:  data/raw/get/data/medmentions/
    train.jsonl       — GET training format
    dev.jsonl         — GET dev format
    test.jsonl        — GET test format
    entities.json     — flat list of canonical names (for prefix trie)

GET record format (mirrors AIDA):
    {"id": doc_id, "input": abstract_text, "output": ["Canonical Name", ...]}

entities.json format (mirrors AIDA):
    ["Canonical Name 1", "Canonical Name 2", ...]

NOTE on CUI → name mapping:
    "cui" in our entity file is a UMLS CUI (e.g. "C0006826").
    "text" in our entity file is the canonical name (e.g. "Breast Carcinoma").
    GET's prefix trie and output field use the canonical NAME (string),
    not the CUI — so we map gold_cuis → canonical names here.

    If two CUIs share the same canonical name (rare in UMLS but possible),
    they collapse to one entry in the trie. GET cannot distinguish them.
    We log a warning if this occurs.

Run from repo root:
    python3 src/prepare_data_get_medmentions.py

Or with custom paths:
    python3 src/prepare_data_get_medmentions.py \\
        --entity_path /path/to/medmentions_canonical_entities.jsonl \\
        --abstract_dir /path/to/abstract_level_records/ \\
        --out_dir data/raw/get/data/medmentions
"""

import json
import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple


# ─── Defaults ─────────────────────────────────────────────────────────────────

DEFAULT_ENTITY_PATH  = Path("data/processed/medmentions/entities/medmentions_canonical_entities.jsonl")
DEFAULT_ABSTRACT_DIR = Path("data/processed/medmentions/abstract")
DEFAULT_OUT_DIR      = Path("data/raw/get/data/medmentions")

SPLITS = ["train", "dev", "test"]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> List[Dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(records: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# ─── Entity KB ────────────────────────────────────────────────────────────────

def build_cui_to_name(entity_path: Path) -> Tuple[Dict[str, str], List[str]]:
    """
    Load medmentions_canonical_entities.jsonl.
    Returns:
        cui_to_name : dict mapping CUI → canonical name
        all_names   : deduplicated list of canonical names (for entities.json)
    """
    records = load_jsonl(entity_path)
    cui_to_name: Dict[str, str] = {}
    name_to_cuis: Dict[str, List[str]] = defaultdict(list)

    for rec in records:
        cui  = rec["cui"]
        name = rec["text"].strip()
        cui_to_name[cui] = name
        name_to_cuis[name].append(cui)

    # Warn about name collisions (two CUIs → same canonical name)
    collisions = {name: cuis for name, cuis in name_to_cuis.items() if len(cuis) > 1}
    if collisions:
        print(f"  WARNING: {len(collisions)} canonical names map to >1 CUI "
              f"(GET cannot distinguish them in the trie):")
        for name, cuis in list(collisions.items())[:5]:
            print(f"    '{name}' ← {cuis}")
        if len(collisions) > 5:
            print(f"    ... and {len(collisions) - 5} more")

    all_names = list(name_to_cuis.keys())   # deduplicated
    print(f"  {len(cui_to_name):,} CUIs → {len(all_names):,} unique canonical names")
    return cui_to_name, all_names


# ─── Conversion ───────────────────────────────────────────────────────────────

def convert_split(
    abstract_path: Path,
    cui_to_name: Dict[str, str],
    split: str,
) -> List[Dict]:
    """
    Convert one abstract-level split to GET format.

    Input record:  {doc_id, text, gold_cuis, type_map, split}
    Output record: {id, input, output}
        id     = doc_id
        input  = abstract text
        output = list of unique canonical names for gold CUIs
    """
    raw = load_jsonl(abstract_path)
    out = []
    n_missing = n_total = 0

    for rec in raw:
        gold_cuis = rec["gold_cuis"]
        n_total  += len(gold_cuis)

        # Map CUIs → canonical names, deduplicate, preserve order
        seen: Set[str] = set()
        gold_names: List[str] = []
        for cui in gold_cuis:
            if cui not in cui_to_name:
                n_missing += 1
                continue
            name = cui_to_name[cui]
            if name not in seen:
                seen.add(name)
                gold_names.append(name)

        if not gold_names:
            continue   # skip docs with no mappable entities

        out.append({
            "id":     rec["doc_id"],
            "input":  rec["text"],
            "output": gold_names,
        })

    kept = n_total - n_missing
    print(
        f"    {len(out):>5} records  |  "
        f"{n_missing}/{n_total} CUIs not in entity file  |  "
        f"avg gold/doc = {kept / max(len(out), 1):.1f}"
    )
    return out


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Convert MedMentions abstract-level data to GET training format."
    )
    parser.add_argument(
        "--entity_path", default=str(DEFAULT_ENTITY_PATH),
        help=f"Path to medmentions_canonical_entities.jsonl (default: {DEFAULT_ENTITY_PATH})"
    )
    parser.add_argument(
        "--abstract_dir", default=str(DEFAULT_ABSTRACT_DIR),
        help=f"Directory containing abstract_level_{{train,dev,test}}.jsonl (default: {DEFAULT_ABSTRACT_DIR})"
    )
    parser.add_argument(
        "--out_dir", default=str(DEFAULT_OUT_DIR),
        help=f"Output directory for GET-format files (default: {DEFAULT_OUT_DIR})"
    )
    args = parser.parse_args()

    entity_path  = Path(args.entity_path)
    abstract_dir = Path(args.abstract_dir)
    out_dir      = Path(args.out_dir)

    print(f"\nEntity file  : {entity_path}")
    print(f"Abstract dir : {abstract_dir}")
    print(f"Output dir   : {out_dir}")

    # ── [1/3] Build CUI → name mapping ───────────────────────────────────────
    print("\n[1/3] Loading entity KB...")
    cui_to_name, all_names = build_cui_to_name(entity_path)

    # Write entities.json (flat list of canonical names — GET's label set)
    entities_out = out_dir / "entities.json"
    write_json(all_names, entities_out)
    print(f"  Wrote {len(all_names):,} canonical names → {entities_out}")

    # ── [2/3] Convert each split ──────────────────────────────────────────────
    print("\n[2/3] Converting splits...")
    for split in SPLITS:
        # Try both naming conventions
        candidates = [
            abstract_dir / f"abstract_level_{split}.jsonl",
            abstract_dir / f"{split}.jsonl",
        ]
        abstract_path = next((p for p in candidates if p.exists()), None)

        if abstract_path is None:
            print(f"  [{split}] WARNING: no file found at {candidates} — skipping")
            continue

        print(f"  [{split}] reading from {abstract_path.name}")
        records = convert_split(abstract_path, cui_to_name, split)
        out_path = out_dir / f"{split}.jsonl"
        write_jsonl(records, out_path)

    # ── [3/3] Summary ─────────────────────────────────────────────────────────
    print("\n[3/3] Output summary:")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(out_dir)
            if p.suffix == ".jsonl":
                n = sum(1 for _ in open(p))
                print(f"  {str(rel):<40}  {n:>6,} records")
            else:
                size_kb = p.stat().st_size / 1024
                print(f"  {str(rel):<40}  {size_kb:>8.1f} KB")

    print(f"\n✓ Done. Run GET on MedMentions with:")
    print(f"  --train_file_path medmentions/train.jsonl")
    print(f"  --test_file_path  medmentions/test.jsonl")
    print(f"  --label_set_file  {out_dir}/entities.json")
    print(f"  --dataset_name    medmentions_test")


if __name__ == "__main__":
    main()
