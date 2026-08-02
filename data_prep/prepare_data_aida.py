#!/usr/bin/env python3
"""
prepare_data_aida.py

Converts GET/AIDA data into all three granularity levels expected by train.py
and eval.py, mirroring exactly what prepare_data.py does for MedMentions.

Reads from:  data/raw/get/data/
Writes to:   data/processed/get/

Output levels
─────────────
  abstract  — one record per document
              query = full article text
              gold_cuis = all unique entities in the document

  sentence  — one record per sentence (only sentences with ≥1 annotation)
              query = sentence text
              gold_cuis = entities annotated in that sentence
              sentence_id kept for doc-level aggregation at eval time

  mention   — one record per mention
              query = sentence with [START] mention [END] markers
              gold_cui = entity for that specific mention
              sentence_id kept for sentence-level aggregation at eval time

Aggregation at eval time (mirrors MedMentions):
  mention  →  sentence-level  (element-wise max across mentions in sentence)
  sentence →  document-level  (element-wise max across sentences in doc)
  → final doc-level F1 is directly comparable to GET paper Table 2

Output format (field names)
───────────────────────────
  Entity records : {cui, text, types}
  Abstract/Sentence records : {doc_id, sentence_id*, text, gold_cuis, type_map, split}
  Mention records : {doc_id, sentence_id, marked_text, gold_cui, type_map, split}
  (* sentence_id absent in abstract records)

FIELD NAME NOTE — "cui" and "gold_cuis" are MedMentions-era names carried over
into train.py and eval.py. For AIDA these fields hold Wikipedia page titles
(strings), not UMLS CUIs. We deliberately keep the same names so that train.py
and eval.py work unchanged for both datasets. Think of "cui" as a generic entity
ID field: for MedMentions it is a UMLS CUI (e.g. "C0006826"), for AIDA it is a
Wikipedia title (e.g. "European Commission"). Nothing in the training or eval
logic cares about the format of these strings — they are only ever used as
lookup keys and set-membership checks.

type_map = {} and types = [] throughout — AIDA entities have no semantic types.

Run from repo root:
    python3 src/prepare_data_aida.py
Or with custom paths:
    python3 src/prepare_data_aida.py \\
        --raw_dir /path/to/get/data \\
        --out_dir data/processed/get
"""

import json
import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple


# ─── Defaults ─────────────────────────────────────────────────────────────────

DEFAULT_RAW_DIR = Path("data/raw/get/data")
DEFAULT_OUT_DIR = Path("data/processed/get")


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


def split_into_sentences(words: List[str]) -> List[Tuple[int, int]]:
    """
    Split a whitespace-tokenised word list into sentence spans.

    AIDA/CoNLL-style text already has punctuation as separate tokens,
    so "." "!" "?" as standalone tokens are reliable sentence boundaries.

    Returns list of (start_word_idx, end_word_idx_inclusive).
    Empty spans are filtered out.
    """
    sentences: List[Tuple[int, int]] = []
    start = 0
    for i, word in enumerate(words):
        if word in {".", "!", "?"}:
            if start <= i:
                sentences.append((start, i))
            start = i + 1
    # Trailing words after the last punctuation (e.g. headlines with no ".")
    if start < len(words):
        sentences.append((start, len(words) - 1))
    return sentences


# ─── Entity records ───────────────────────────────────────────────────────────

def build_entity_records(entities_path: Path) -> Tuple[List[Dict], Set[str]]:
    """
    Load entities.json (a JSON list of 470k Wikipedia page titles).

    Returns:
        entity_records : list of {cui, text, types} dicts
        entity_set     : set of all titles for fast membership checks
    """
    with open(entities_path) as f:
        titles = json.load(f)   # plain list of strings

    print(f"  Loaded {len(titles):,} Wikipedia entity titles")
    entity_set = set(titles)
    records = [{"cui": title, "text": title, "types": []} for title in titles]
    return records, entity_set


# ─── Abstract records ─────────────────────────────────────────────────────────

def build_abstract_records(
    raw_records: List[Dict],
    split: str,
    entity_set: Set[str],
) -> List[Dict]:
    """
    One record per document.

    Raw fields used:
        id     → doc_id
        input  → text       (full article — train.py reads record["text"])
        output → gold_cuis  (deduplicated list — train.py reads record["gold_cuis"])
    """
    out = []
    n_skipped = n_missing = n_total = 0

    for rec in raw_records:
        gold = rec["output"]        # already deduplicated by GET
        n_total += len(gold)

        filtered = [e for e in gold if e in entity_set]
        n_missing += len(gold) - len(filtered)

        if not filtered:
            n_skipped += 1
            continue

        out.append({
            "doc_id":    rec["id"],
            "text":      rec["input"],
            "gold_cuis": filtered,
            "type_map":  {},
            "split":     split,
        })

    kept = n_total - n_missing
    print(
        f"    {len(out):>5} records  |  "
        f"{n_skipped} skipped (no valid gold)  |  "
        f"{n_missing}/{n_total} gold not in KB  |  "
        f"avg gold/doc = {kept / max(len(out), 1):.1f}"
    )
    return out


# ─── Sentence records ─────────────────────────────────────────────────────────

def build_sentence_records(
    raw_records: List[Dict],
    split: str,
    entity_set: Set[str],
) -> List[Dict]:
    """
    One record per sentence that contains at least one annotated entity.

    Sentence boundaries are detected from standalone "." / "!" / "?"
    tokens — reliable because AIDA text is CoNLL whitespace-tokenised.

    Mention spans in meta.mentions are word-level indices into the full
    article word list, so we map each mention to the sentence whose
    (start, end) word range contains the mention start word.

    sentence_id format: "{doc_id}__sent{idx}"
    This lets eval.py group sentences back to doc level by splitting on __sent.

    gold_cuis for each sentence = unique entities whose mentions fall in
    that sentence, filtered to those in the KB.
    """
    out = []
    n_sent_total = n_sent_kept = n_missing = 0

    for rec in raw_records:
        # WNED evaluation sets (ace2004, aquaint, msnbc, wned_wiki) have no
        # meta.mentions — they only carry document-level gold via "output".
        # Skip them here; they are covered at abstract level.
        if "meta" not in rec or "mentions" not in rec.get("meta", {}):
            continue

        words      = rec["input"].split()
        mentions   = rec["meta"]["mentions"]    # [[start, end], ...]
        men_ents   = rec["meta"]["entities"]    # [entity_title, ...]
        doc_id     = rec["id"]

        sent_spans = split_into_sentences(words)

        for sent_idx, (s_start, s_end) in enumerate(sent_spans):
            n_sent_total += 1
            sent_text = " ".join(words[s_start : s_end + 1])

            # Collect unique entities whose mention span starts in this sentence
            gold: List[str] = []
            for (m_start, m_end), entity in zip(mentions, men_ents):
                if s_start <= m_start <= s_end:          # mention starts in sentence
                    if entity in entity_set and entity not in gold:
                        gold.append(entity)
                    elif entity not in entity_set:
                        n_missing += 1

            if not gold:
                continue    # sentence has no annotated entities → skip

            n_sent_kept += 1
            out.append({
                "doc_id":      doc_id,
                "sentence_id": f"{doc_id}__sent{sent_idx}",
                "text":        sent_text,
                "gold_cuis":   gold,
                "type_map":    {},
                "split":       split,
            })

    print(
        f"    {len(out):>6} records  |  "
        f"{n_sent_total - n_sent_kept} sentences skipped (no gold)  |  "
        f"{n_missing} entity mentions not in KB  |  "
        f"avg gold/sent = {sum(len(r['gold_cuis']) for r in out) / max(len(out), 1):.1f}"
    )
    return out


# ─── Mention records ──────────────────────────────────────────────────────────

def build_mention_records(
    raw_records: List[Dict],
    split: str,
    entity_set: Set[str],
) -> List[Dict]:
    """
    One record per annotated mention.

    Query = the sentence containing the mention, with [START] … [END] markers
    inserted around the mention span (same format as MedMentions mention level).

    sentence_id is kept so eval.py can aggregate mentions → sentence level,
    then sentences → document level for comparison with GET Table 2.

    gold_cui = single entity title for this mention.
    """
    out = []
    n_skipped = 0

    for rec in raw_records:
        # WNED evaluation sets have no meta.mentions — skip at mention level.
        if "meta" not in rec or "mentions" not in rec.get("meta", {}):
            continue

        words    = rec["input"].split()
        mentions = rec["meta"]["mentions"]
        men_ents = rec["meta"]["entities"]
        doc_id   = rec["id"]

        sent_spans = split_into_sentences(words)

        # Build a word-index → (sent_idx, sent_start, sent_end) lookup
        word_to_sent: Dict[int, Tuple[int, int, int]] = {}
        for sent_idx, (s_start, s_end) in enumerate(sent_spans):
            for w in range(s_start, s_end + 1):
                word_to_sent[w] = (sent_idx, s_start, s_end)

        for (m_start, m_end), entity in zip(mentions, men_ents):
            if entity not in entity_set:
                n_skipped += 1
                continue

            if m_start not in word_to_sent:
                n_skipped += 1
                continue

            sent_idx, s_start, s_end = word_to_sent[m_start]
            sent_words = words[s_start : s_end + 1]

            # Mention indices relative to sentence start
            rel_start = m_start - s_start
            rel_end   = m_end   - s_start

            # Insert [START] / [END] markers around the mention
            marked = (
                sent_words[:rel_start]
                + ["[START]"]
                + sent_words[rel_start : rel_end + 1]
                + ["[END]"]
                + sent_words[rel_end + 1:]
            )

            out.append({
                "doc_id":      doc_id,
                "sentence_id": f"{doc_id}__sent{sent_idx}",
                "marked_text": " ".join(marked),
                "gold_cui":    entity,
                "type_map":    {},
                "split":       split,
            })

    print(
        f"    {len(out):>6} records  |  "
        f"{n_skipped} mentions skipped (not in KB or no sentence)  |  "
        f"avg gold/mention = 1.0 (by definition)"
    )
    return out


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare GET/AIDA data at abstract, sentence, and mention level "
            "for Hypencoder training and evaluation."
        )
    )
    parser.add_argument(
        "--raw_dir", default=str(DEFAULT_RAW_DIR),
        help=f"Path to raw GET data directory (default: {DEFAULT_RAW_DIR})"
    )
    parser.add_argument(
        "--out_dir", default=str(DEFAULT_OUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUT_DIR})"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    print(f"\nRaw data : {raw_dir}")
    print(f"Output   : {out_dir}")

    # ── [1/4] Entity knowledge base ───────────────────────────────────────
    print("\n[1/4] Building entity records...")
    entity_records, entity_set = build_entity_records(raw_dir / "entities.json")
    entity_out = out_dir / "entities" / "canonical.jsonl"
    write_jsonl(entity_records, entity_out)
    print(f"  Wrote {len(entity_records):,} entity records → {entity_out}")

    # Splits: AIDA in-domain + WNED out-of-domain
    aida_splits = {
        "train": raw_dir / "AIDA" / "aida_train_dataset.jsonl",
        "dev":   raw_dir / "AIDA" / "aida_val_dataset.jsonl",
        "test":  raw_dir / "AIDA" / "aida_test_dataset.jsonl",
    }
    wned_splits = {
        "ace2004":   raw_dir / "wned" / "ace2004.jsonl",
        "aquaint":   raw_dir / "wned" / "aquaint.jsonl",
        "msnbc":     raw_dir / "wned" / "msnbc.jsonl",
        "wned_wiki": raw_dir / "wned" / "wikipedia.jsonl",
    }
    all_splits = {**aida_splits, **wned_splits}

    # ── [2/4] Abstract level ──────────────────────────────────────────────
    print("\n[2/4] Building abstract records...")
    for name, path in all_splits.items():
        print(f"  [{name}]")
        raw = load_jsonl(path)
        records = build_abstract_records(raw, name, entity_set)
        write_jsonl(records, out_dir / "abstract" / f"{name}.jsonl")

    # ── [3/4] Sentence level ──────────────────────────────────────────────
    print("\n[3/4] Building sentence records...")
    for name, path in all_splits.items():
        print(f"  [{name}]")
        raw = load_jsonl(path)
        records = build_sentence_records(raw, name, entity_set)
        write_jsonl(records, out_dir / "sentence" / f"{name}.jsonl")

    # ── [4/4] Mention level ───────────────────────────────────────────────
    print("\n[4/4] Building mention records...")
    for name, path in all_splits.items():
        print(f"  [{name}]")
        raw = load_jsonl(path)
        records = build_mention_records(raw, name, entity_set)
        write_jsonl(records, out_dir / "mention" / f"{name}.jsonl")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n✓ Done. Output:")
    for p in sorted(out_dir.rglob("*.jsonl")):
        n = sum(1 for _ in open(p))
        rel = p.relative_to(out_dir)
        print(f"  {str(rel):<50}  {n:>7,} records")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
prepare_data_aida.py

Converts GET/AIDA data into all three granularity levels expected by train.py
and eval.py, mirroring exactly what prepare_data.py does for MedMentions.

Reads from:  data/raw/get/data/
Writes to:   data/processed/get/

Output levels
─────────────
  abstract  — one record per document
              query = full article text
              gold_cuis = all unique entities in the document

  sentence  — one record per sentence (only sentences with ≥1 annotation)
              query = sentence text
              gold_cuis = entities annotated in that sentence
              sentence_id kept for doc-level aggregation at eval time

  mention   — one record per mention
              query = sentence with [START] mention [END] markers
              gold_cui = entity for that specific mention
              sentence_id kept for sentence-level aggregation at eval time

Aggregation at eval time (mirrors MedMentions):
  mention  →  sentence-level  (element-wise max across mentions in sentence)
  sentence →  document-level  (element-wise max across sentences in doc)
  → final doc-level F1 is directly comparable to GET paper Table 2

Output format (field names)
───────────────────────────
  Entity records : {cui, text, types}
  Abstract/Sentence records : {doc_id, sentence_id*, text, gold_cuis, type_map, split}
  Mention records : {doc_id, sentence_id, marked_text, gold_cui, type_map, split}
  (* sentence_id absent in abstract records)

FIELD NAME NOTE — "cui" and "gold_cuis" are MedMentions-era names carried over
into train.py and eval.py. For AIDA these fields hold Wikipedia page titles
(strings), not UMLS CUIs. We deliberately keep the same names so that train.py
and eval.py work unchanged for both datasets. Think of "cui" as a generic entity
ID field: for MedMentions it is a UMLS CUI (e.g. "C0006826"), for AIDA it is a
Wikipedia title (e.g. "European Commission"). Nothing in the training or eval
logic cares about the format of these strings — they are only ever used as
lookup keys and set-membership checks.

type_map = {} and types = [] throughout — AIDA entities have no semantic types.

Run from repo root:
    python3 src/prepare_data_aida.py
Or with custom paths:
    python3 src/prepare_data_aida.py \\
        --raw_dir /path/to/get/data \\
        --out_dir data/processed/get
"""

import json
import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple


# ─── Defaults ─────────────────────────────────────────────────────────────────

DEFAULT_RAW_DIR = Path("data/raw/get/data")
DEFAULT_OUT_DIR = Path("data/processed/get")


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


def split_into_sentences(words: List[str]) -> List[Tuple[int, int]]:
    """
    Split a whitespace-tokenised word list into sentence spans.

    AIDA/CoNLL-style text already has punctuation as separate tokens,
    so "." "!" "?" as standalone tokens are reliable sentence boundaries.

    Returns list of (start_word_idx, end_word_idx_inclusive).
    Empty spans are filtered out.
    """
    sentences: List[Tuple[int, int]] = []
    start = 0
    for i, word in enumerate(words):
        if word in {".", "!", "?"}:
            if start <= i:
                sentences.append((start, i))
            start = i + 1
    # Trailing words after the last punctuation (e.g. headlines with no ".")
    if start < len(words):
        sentences.append((start, len(words) - 1))
    return sentences


# ─── Entity records ───────────────────────────────────────────────────────────

def build_entity_records(entities_path: Path) -> Tuple[List[Dict], Set[str]]:
    """
    Load entities.json (a JSON list of 470k Wikipedia page titles).

    Returns:
        entity_records : list of {cui, text, types} dicts
        entity_set     : set of all titles for fast membership checks
    """
    with open(entities_path) as f:
        titles = json.load(f)   # plain list of strings

    print(f"  Loaded {len(titles):,} Wikipedia entity titles")
    entity_set = set(titles)
    records = [{"cui": title, "text": title, "types": []} for title in titles]
    return records, entity_set


# ─── Abstract records ─────────────────────────────────────────────────────────

def build_abstract_records(
    raw_records: List[Dict],
    split: str,
    entity_set: Set[str],
) -> List[Dict]:
    """
    One record per document.

    Raw fields used:
        id     → doc_id
        input  → text       (full article — train.py reads record["text"])
        output → gold_cuis  (deduplicated list — train.py reads record["gold_cuis"])
    """
    out = []
    n_skipped = n_missing = n_total = 0

    for rec in raw_records:
        gold = rec["output"]        # already deduplicated by GET
        n_total += len(gold)

        filtered = [e for e in gold if e in entity_set]
        n_missing += len(gold) - len(filtered)

        if not filtered:
            n_skipped += 1
            continue

        out.append({
            "doc_id":    rec["id"],
            "text":      rec["input"],
            "gold_cuis": filtered,
            "type_map":  {},
            "split":     split,
        })

    kept = n_total - n_missing
    print(
        f"    {len(out):>5} records  |  "
        f"{n_skipped} skipped (no valid gold)  |  "
        f"{n_missing}/{n_total} gold not in KB  |  "
        f"avg gold/doc = {kept / max(len(out), 1):.1f}"
    )
    return out


# ─── Sentence records ─────────────────────────────────────────────────────────

def build_sentence_records(
    raw_records: List[Dict],
    split: str,
    entity_set: Set[str],
) -> List[Dict]:
    """
    One record per sentence that contains at least one annotated entity.

    Sentence boundaries are detected from standalone "." / "!" / "?"
    tokens — reliable because AIDA text is CoNLL whitespace-tokenised.

    Mention spans in meta.mentions are word-level indices into the full
    article word list, so we map each mention to the sentence whose
    (start, end) word range contains the mention start word.

    sentence_id format: "{doc_id}__sent{idx}"
    This lets eval.py group sentences back to doc level by splitting on __sent.

    gold_cuis for each sentence = unique entities whose mentions fall in
    that sentence, filtered to those in the KB.
    """
    out = []
    n_sent_total = n_sent_kept = n_missing = 0

    for rec in raw_records:
        # WNED evaluation sets (ace2004, aquaint, msnbc, wned_wiki) have no
        # meta.mentions — they only carry document-level gold via "output".
        # Skip them here; they are covered at abstract level.
        if "meta" not in rec or "mentions" not in rec.get("meta", {}):
            continue

        words      = rec["input"].split()
        mentions   = rec["meta"]["mentions"]    # [[start, end], ...]
        men_ents   = rec["meta"]["entities"]    # [entity_title, ...]
        doc_id     = rec["id"]

        sent_spans = split_into_sentences(words)

        for sent_idx, (s_start, s_end) in enumerate(sent_spans):
            n_sent_total += 1
            sent_text = " ".join(words[s_start : s_end + 1])

            # Collect unique entities whose mention span starts in this sentence
            gold: List[str] = []
            for (m_start, m_end), entity in zip(mentions, men_ents):
                if s_start <= m_start <= s_end:          # mention starts in sentence
                    if entity in entity_set and entity not in gold:
                        gold.append(entity)
                    elif entity not in entity_set:
                        n_missing += 1

            if not gold:
                continue    # sentence has no annotated entities → skip

            n_sent_kept += 1
            out.append({
                "doc_id":      doc_id,
                "sentence_id": f"{doc_id}__sent{sent_idx}",
                "text":        sent_text,
                "gold_cuis":   gold,
                "type_map":    {},
                "split":       split,
            })

    print(
        f"    {len(out):>6} records  |  "
        f"{n_sent_total - n_sent_kept} sentences skipped (no gold)  |  "
        f"{n_missing} entity mentions not in KB  |  "
        f"avg gold/sent = {sum(len(r['gold_cuis']) for r in out) / max(len(out), 1):.1f}"
    )
    return out


# ─── Mention records ──────────────────────────────────────────────────────────

def build_mention_records(
    raw_records: List[Dict],
    split: str,
    entity_set: Set[str],
) -> List[Dict]:
    """
    One record per annotated mention.

    Query = the sentence containing the mention, with [START] … [END] markers
    inserted around the mention span (same format as MedMentions mention level).

    sentence_id is kept so eval.py can aggregate mentions → sentence level,
    then sentences → document level for comparison with GET Table 2.

    gold_cui = single entity title for this mention.
    """
    out = []
    n_skipped = 0

    for rec in raw_records:
        # WNED evaluation sets have no meta.mentions — skip at mention level.
        if "meta" not in rec or "mentions" not in rec.get("meta", {}):
            continue

        words    = rec["input"].split()
        mentions = rec["meta"]["mentions"]
        men_ents = rec["meta"]["entities"]
        doc_id   = rec["id"]

        sent_spans = split_into_sentences(words)

        # Build a word-index → (sent_idx, sent_start, sent_end) lookup
        word_to_sent: Dict[int, Tuple[int, int, int]] = {}
        for sent_idx, (s_start, s_end) in enumerate(sent_spans):
            for w in range(s_start, s_end + 1):
                word_to_sent[w] = (sent_idx, s_start, s_end)

        for (m_start, m_end), entity in zip(mentions, men_ents):
            if entity not in entity_set:
                n_skipped += 1
                continue

            if m_start not in word_to_sent:
                n_skipped += 1
                continue

            sent_idx, s_start, s_end = word_to_sent[m_start]
            sent_words = words[s_start : s_end + 1]

            # Mention indices relative to sentence start
            rel_start = m_start - s_start
            rel_end   = m_end   - s_start

            # Insert [START] / [END] markers around the mention
            marked = (
                sent_words[:rel_start]
                + ["[START]"]
                + sent_words[rel_start : rel_end + 1]
                + ["[END]"]
                + sent_words[rel_end + 1:]
            )

            out.append({
                "doc_id":      doc_id,
                "sentence_id": f"{doc_id}__sent{sent_idx}",
                "marked_text": " ".join(marked),
                "gold_cui":    entity,
                "type_map":    {},
                "split":       split,
            })

    print(
        f"    {len(out):>6} records  |  "
        f"{n_skipped} mentions skipped (not in KB or no sentence)  |  "
        f"avg gold/mention = 1.0 (by definition)"
    )
    return out


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare GET/AIDA data at abstract, sentence, and mention level "
            "for Hypencoder training and evaluation."
        )
    )
    parser.add_argument(
        "--raw_dir", default=str(DEFAULT_RAW_DIR),
        help=f"Path to raw GET data directory (default: {DEFAULT_RAW_DIR})"
    )
    parser.add_argument(
        "--out_dir", default=str(DEFAULT_OUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUT_DIR})"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    print(f"\nRaw data : {raw_dir}")
    print(f"Output   : {out_dir}")

    # ── [1/4] Entity knowledge base ───────────────────────────────────────
    print("\n[1/4] Building entity records...")
    entity_records, entity_set = build_entity_records(raw_dir / "entities.json")
    entity_out = out_dir / "entities" / "canonical.jsonl"
    write_jsonl(entity_records, entity_out)
    print(f"  Wrote {len(entity_records):,} entity records → {entity_out}")

    # Splits: AIDA in-domain + WNED out-of-domain
    aida_splits = {
        "train": raw_dir / "AIDA" / "aida_train_dataset.jsonl",
        "dev":   raw_dir / "AIDA" / "aida_val_dataset.jsonl",
        "test":  raw_dir / "AIDA" / "aida_test_dataset.jsonl",
    }
    wned_splits = {
        "ace2004":   raw_dir / "wned" / "ace2004.jsonl",
        "aquaint":   raw_dir / "wned" / "aquaint.jsonl",
        "msnbc":     raw_dir / "wned" / "msnbc.jsonl",
        "wned_wiki": raw_dir / "wned" / "wikipedia.jsonl",
    }
    all_splits = {**aida_splits, **wned_splits}

    # ── [2/4] Abstract level ──────────────────────────────────────────────
    print("\n[2/4] Building abstract records...")
    for name, path in all_splits.items():
        print(f"  [{name}]")
        raw = load_jsonl(path)
        records = build_abstract_records(raw, name, entity_set)
        write_jsonl(records, out_dir / "abstract" / f"{name}.jsonl")

    # ── [3/4] Sentence level ──────────────────────────────────────────────
    print("\n[3/4] Building sentence records...")
    for name, path in all_splits.items():
        print(f"  [{name}]")
        raw = load_jsonl(path)
        records = build_sentence_records(raw, name, entity_set)
        write_jsonl(records, out_dir / "sentence" / f"{name}.jsonl")

    # ── [4/4] Mention level ───────────────────────────────────────────────
    print("\n[4/4] Building mention records...")
    for name, path in all_splits.items():
        print(f"  [{name}]")
        raw = load_jsonl(path)
        records = build_mention_records(raw, name, entity_set)
        write_jsonl(records, out_dir / "mention" / f"{name}.jsonl")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n✓ Done. Output:")
    for p in sorted(out_dir.rglob("*.jsonl")):
        n = sum(1 for _ in open(p))
        rel = p.relative_to(out_dir)
        print(f"  {str(rel):<50}  {n:>7,} records")


if __name__ == "__main__":
    main()
