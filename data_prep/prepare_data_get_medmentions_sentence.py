#!/usr/bin/env python3
"""
prepare_data_get_medmentions_sentence.py

Converts MedMentions **sentence-level** records (exact same split used to
train/evaluate Hypencoder) into GET/AIDA format, using ALL synonyms from the
canonical_enriched.jsonl entity file — the same information Hypencoder's
passage encoder sees.

Fairness rationale
──────────────────
Hypencoder benefits from synonyms + types + definitions via its passage encoder
embedding (all encoded into a dense vector). GET's equivalent is:
  • Trie  : all synonyms in entities_synonyms.json → model can generate any
            valid name for an entity and get credit
  • Target: the synonym that LITERALLY APPEARS in the sentence (mention-matched)
            so the model learns to generate what it actually sees in its input.
            Falls back to canonical name if no surface form matches.
  • Eval  : generated name → CUI lookup → CUI ∈ gold_cuis (not string match)

Reads from:
    canonical_enriched.jsonl  fields: {cui, text, ...}
    {train,dev,test}.jsonl    fields: {doc_id, text, gold_cuis, ...}
    entities_synonyms.json    (pre-built by build_get_synonym_entities.py)

Writes to:  data/raw/get/data/medmentions_sentence/
    train.jsonl   — GET training format (mention-matched targets)
    dev.jsonl
    test.jsonl

NOTE: Run build_get_synonym_entities.py first to generate entities_synonyms.json.

Run:
    python3 prepare_data_get_medmentions_sentence.py \\
        --entity_path data/processed/entities/canonical_enriched.jsonl \\
        --sentence_dir data/processed/sentence \\
        --out_dir data/raw/get/data/medmentions_sentence
"""

import json
import re
import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional


DEFAULT_ENTITY_PATH  = Path("data/processed/entities/canonical_enriched.jsonl")
DEFAULT_SENTENCE_DIR = Path("data/processed/sentence")
DEFAULT_OUT_DIR      = Path("data/raw/get/data/medmentions_sentence")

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


# ─── Synonym extraction (mirrors build_get_synonym_entities.py) ───────────────

def _looks_like_definition(token: str) -> bool:
    t = token.strip()
    if t.startswith("["):
        return True
    if len(t.split()) > 8:
        return True
    if "." in t and len(t) > 60:
        return True
    return False


def extract_synonyms(text: str) -> List[str]:
    """Extract short synonym strings from enriched text (stop at definition/type)."""
    parts = [p.strip() for p in text.split("|")]
    synonyms: List[str] = []
    for part in parts:
        if not part:
            continue
        if _looks_like_definition(part):
            break
        synonyms.append(part)
    return synonyms if synonyms else [text.split("|")[0].strip()]


# ─── Entity KB ────────────────────────────────────────────────────────────────

def build_entity_maps(
    entity_path: Path,
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """
    Returns:
        cui_to_canonical : CUI → canonical name (first synonym)
        cui_to_synonyms  : CUI → list of all synonyms (for mention matching)
    """
    records = load_jsonl(entity_path)
    cui_to_canonical: Dict[str, str] = {}
    cui_to_synonyms: Dict[str, List[str]] = {}

    for rec in records:
        cui  = rec["cui"]
        text = rec.get("text", "").strip()
        syns = extract_synonyms(text)
        cui_to_canonical[cui] = syns[0]
        cui_to_synonyms[cui]  = syns

    print(f"  {len(cui_to_canonical):,} entities loaded")
    avg = sum(len(v) for v in cui_to_synonyms.values()) / max(len(cui_to_synonyms), 1)
    print(f"  avg {avg:.1f} synonyms per entity")
    return cui_to_canonical, cui_to_synonyms


# ─── Mention matching ─────────────────────────────────────────────────────────

def _whole_word_pattern(term: str) -> re.Pattern:
    """Compile a case-insensitive whole-word regex for a synonym."""
    escaped = re.escape(term)
    return re.compile(r"(?<!\w)" + escaped + r"(?!\w)", re.IGNORECASE)


def find_mention_in_text(
    text: str,
    synonyms: List[str],
) -> Optional[str]:
    """
    Search for any synonym in the sentence text (case-insensitive, whole word).
    Returns the synonym string AS IT APPEARS in the entity list (not lowercased)
    so it can be used directly as a trie target.

    Tries longer synonyms first to prefer more specific matches.
    """
    # Sort by descending length — prefer longer/more specific matches
    for syn in sorted(synonyms, key=len, reverse=True):
        if len(syn) < 2:   # skip single-char synonyms (too noisy)
            continue
        try:
            pat = _whole_word_pattern(syn)
            if pat.search(text):
                return syn   # return the canonical-cased synonym string
        except re.error:
            continue        # skip synonyms with regex-unsafe chars
    return None


# ─── Conversion ───────────────────────────────────────────────────────────────

def convert_split(
    sentence_path: Path,
    cui_to_canonical: Dict[str, str],
    cui_to_synonyms: Dict[str, List[str]],
    split: str,
) -> List[Dict]:
    """
    Convert sentence-level split to GET format with mention-matched targets.

    For each gold CUI:
      1. Search sentence text for any synonym of that CUI (whole-word, case-insensitive)
      2. If found → use that synonym as the target (model learns what it sees)
      3. If not found → fall back to canonical name

    Output record: {id, input, output}
        id     = doc_id
        input  = sentence text
        output = list of target names (one per unique gold CUI, order preserved)
    """
    raw = load_jsonl(sentence_path)
    out = []

    n_total    = 0   # total gold CUI slots across all sentences
    n_missing  = 0   # CUIs not in entity file
    n_matched  = 0   # CUIs where a surface form was found in sentence
    n_fallback = 0   # CUIs where we fell back to canonical name

    for rec in raw:
        gold_cuis = rec.get("gold_cuis", [])
        text      = rec["text"]
        n_total  += len(gold_cuis)

        seen_names: Set[str] = set()
        gold_names: List[str] = []

        for cui in gold_cuis:
            if cui not in cui_to_canonical:
                n_missing += 1
                continue

            synonyms = cui_to_synonyms[cui]

            # Try mention matching first
            matched = find_mention_in_text(text, synonyms)
            if matched:
                target = matched
                n_matched += 1
            else:
                target = cui_to_canonical[cui]   # canonical fallback
                n_fallback += 1

            if target not in seen_names:
                seen_names.add(target)
                gold_names.append(target)

        if not gold_names:
            continue   # skip sentences with no mappable entities

        out.append({
            "id":     rec["doc_id"],
            "input":  text,
            "output": gold_names,
        })

    match_pct = 100 * n_matched / max(n_matched + n_fallback, 1)
    print(
        f"    {len(out):>6,} records  |  "
        f"mention-matched: {n_matched:,} ({match_pct:.1f}%)  |  "
        f"canonical fallback: {n_fallback:,}  |  "
        f"missing: {n_missing:,}/{n_total:,}  |  "
        f"avg gold/sent = {(n_matched + n_fallback) / max(len(out), 1):.2f}"
    )
    return out


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Convert sentence-level MedMentions (Hypencoder format) to GET format "
            "with mention-matched synonym targets for fair comparison."
        )
    )
    parser.add_argument(
        "--entity_path", default=str(DEFAULT_ENTITY_PATH),
        help=f"Path to canonical_enriched.jsonl (default: {DEFAULT_ENTITY_PATH})"
    )
    parser.add_argument(
        "--sentence_dir", default=str(DEFAULT_SENTENCE_DIR),
        help=f"Dir containing {{train,dev,test}}.jsonl (default: {DEFAULT_SENTENCE_DIR})"
    )
    parser.add_argument(
        "--out_dir", default=str(DEFAULT_OUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUT_DIR})"
    )
    args = parser.parse_args()

    entity_path  = Path(args.entity_path)
    sentence_dir = Path(args.sentence_dir)
    out_dir      = Path(args.out_dir)

    print(f"\nEntity file  : {entity_path}")
    print(f"Sentence dir : {sentence_dir}")
    print(f"Output dir   : {out_dir}")
    print(f"\nStrategy: mention-matched synonym targets + all-synonym trie")
    print(f"          (same synonym coverage as Hypencoder enriched passages)")

    # ── [1/3] Build entity maps ───────────────────────────────────────────────
    print("\n[1/3] Loading entity KB...")
    cui_to_canonical, cui_to_synonyms = build_entity_maps(entity_path)

    # ── [2/3] Convert splits ──────────────────────────────────────────────────
    print("\n[2/3] Converting splits...")
    for split in SPLITS:
        sentence_path = sentence_dir / f"{split}.jsonl"
        if not sentence_path.exists():
            print(f"  [{split}] WARNING: not found at {sentence_path} — skipping")
            continue

        print(f"  [{split}] reading from {sentence_path.name}")
        records = convert_split(
            sentence_path, cui_to_canonical, cui_to_synonyms, split
        )
        out_path = out_dir / f"{split}.jsonl"
        write_jsonl(records, out_path)
        print(f"           wrote → {out_path}")

    # ── [3/3] Summary ─────────────────────────────────────────────────────────
    print("\n[3/3] Output summary:")
    for p in sorted(out_dir.rglob("*.jsonl")):
        rel = p.relative_to(out_dir)
        n = sum(1 for _ in open(p))
        print(f"  {str(rel):<45}  {n:>8,} records")

    print(f"\n✓ Done.")
    print(f"\nTo train GET (from get-repo root):")
    print(f"  WANDB_MODE=disabled nohup python3 finetune_s2s.py \\")
    print(f"    --model_name_or_path experiments/medmentions_model \\")
    print(f"    --output_dir experiments/medmentions_sentence_model \\")
    print(f"    --train_file_path {out_dir}/train.jsonl \\")
    print(f"    --test_file_path  {out_dir}/test.jsonl \\")
    print(f"    --label_set_file  {out_dir}/entities_synonyms.json \\")
    print(f"    --dataset_name    medmentions_sentence \\")
    print(f"    --num_epochs 30 --train_batch_size 8 --learning_rate 1e-4 \\")
    print(f"    --eval_every_k_epoch 1 --eval_batch_size 1 \\")
    print(f"    > get_medmentions_sentence_finetune.txt 2>&1 &")


if __name__ == "__main__":
    main()
