#!/usr/bin/env python3
"""
prepare_data.py — Generate all processed data files for the MedMentions EL project.

Reads raw data from the raw MedMentions/UMLS sources, writes clean consistent files
into the new phd_workspace directory structure.

Output files
------------
data/processed/
    abstract/   train.jsonl  dev.jsonl  test.jsonl
    sentence/   train.jsonl  dev.jsonl  test.jsonl
    mention/    train.jsonl  dev.jsonl  test.jsonl
    entities/   canonical.jsonl
                canonical_synonyms.jsonl
                canonical_enriched.jsonl   ← synonyms + semantic types + UMLS definition

Record formats
--------------
Abstract:
    {
        "doc_id":    "26797704",
        "text":      "full title + abstract",
        "gold_cuis": ["C0027051", "C0020538"],
        "type_map":  {"C0027051": ["T047"], "C0020538": ["T047"]}
    }
    type_map is built from the actual annotations in this document only.

Sentence:
    {
        "doc_id":      "26797704",
        "sentence_id": "26797704_s0",
        "text":        "plain sentence text",
        "gold_cuis":   ["C0027051"],
        "type_map":    {"C0027051": ["T047"]}
    }
    type_map is built from the actual annotations in this sentence only.

Mention:
    {
        "doc_id":        "26797704",
        "sentence_id":   "26797704_s0",
        "mention_id":    "26797704_s0_m0",
        "text":          "plain sentence text",
        "marked_text":   "[START] myocardial infarction [END] and hypertension",
        "mention_text":  "myocardial infarction",
        "gold_cui":      "C0027051",
        "semantic_type": "T047"
    }

Entity (canonical):
    {"cui": "C0027051", "text": "Myocardial Infarction",
     "semantic_types": ["Disease or Syndrome"]}

Entity (canonical_synonyms) — text field is pre-concatenated for the passage encoder:
    {"cui": "C0027051", "text": "Myocardial Infarction | Heart Attack | MI",
     "canonical_name": "Myocardial Infarction",
     "synonyms": ["Heart Attack", "MI"],
     "semantic_types": ["Disease or Syndrome"]}

Entity (canonical_enriched) — synonyms + semantic types + UMLS definition:
    {"cui": "C0027051",
     "text": "Myocardial Infarction | Heart Attack | MI | Disease or Syndrome | <NCI def>",
     "canonical_name": "Myocardial Infarction",
     "synonyms": ["Heart Attack", "MI"],
     "semantic_types": ["Disease or Syndrome"],
     "definition": "<NCI def>"}           ← absent when no definition available

    semantic_types in entity files come from UMLS MRSTY.RRF (authoritative),
    not from corpus annotations.

Run
---
python prepare_data.py \
    --raw_medmentions data/raw/medmentions \
    --raw_umls        data/raw/umls \
    --output_dir      data/processed
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# ── optional nltk sentence tokeniser ─────────────────────────────────────────
try:
    import nltk
    nltk.data.find("tokenizers/punkt")
    _NLTK_AVAILABLE = True
except Exception:
    _NLTK_AVAILABLE = False

# ============================================================
# CLI
# ============================================================
parser = argparse.ArgumentParser(description="Prepare MedMentions data.")
parser.add_argument(
    "--raw_medmentions",
    default="data/raw/medmentions",
    help="Directory containing corpus_pubtator.txt.gz and PMID split files",
)
parser.add_argument(
    "--raw_umls",
    default="data/raw/umls",
    help="Directory containing MRCONSO.RRF and MRSTY.RRF",
)
parser.add_argument(
    "--output_dir",
    default="data/processed",
    help="Root output directory — subdirs will be created automatically",
)
parser.add_argument(
    "--syn_separator",
    default=" | ",
    help="Separator used when concatenating synonyms into entity text field",
)
parser.add_argument(
    "--max_synonyms",
    type=int,
    default=10,
    help="Maximum number of synonyms to include per entity (0 = all)",
)
args = parser.parse_args()

RAW_MM   = Path(args.raw_medmentions)
RAW_UMLS = Path(args.raw_umls)
OUT_DIR  = Path(args.output_dir)
SYN_SEP  = args.syn_separator
MAX_SYN  = args.max_synonyms


# ============================================================
# Step 1 — Parse PubTator
# ============================================================
def parse_pubtator(gz_path: Path) -> List[Dict]:
    """
    Parse MedMentions PubTator .gz file.

    Returns list of documents:
    {
        "pmid":     str,
        "title":    str,
        "abstract": str,
        "mentions": [{"start": int, "end": int, "text": str,
                      "semantic_type": str, "cui": str}, ...]
    }
    """
    documents = []
    current   = None

    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")

            if not line.strip():
                if current is not None:
                    documents.append(current)
                    current = None
                continue

            if "|t|" in line or "|a|" in line:
                pmid, marker, text = line.split("|", 2)
                if current is None:
                    current = {"pmid": pmid, "title": "", "abstract": "", "mentions": []}
                if marker == "t":
                    current["title"] = text
                else:
                    current["abstract"] = text
            else:
                parts = line.split("\t")
                if len(parts) < 6:
                    continue
                pmid, start, end, mention_text, semantic_type, cui = parts[:6]
                if current is None:
                    current = {"pmid": pmid, "title": "", "abstract": "", "mentions": []}
                current["mentions"].append({
                    "start":         int(start),
                    "end":           int(end),
                    "text":          mention_text,
                    "semantic_type": semantic_type,
                    "cui":           cui,
                })

    if current is not None:
        documents.append(current)

    return documents


def load_pmids(path: Path) -> Set[str]:
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


# ============================================================
# Step 2 — Build CUI -> entity info from UMLS MRCONSO
# ============================================================
def build_entity_info(
    mrconso_path: Path,
    target_cuis: Set[str],
) -> Dict[str, Dict]:
    """
    For each CUI in target_cuis, extract:
        canonical_name : str       -- preferred English name
        synonyms       : List[str] -- additional English names (ordered by first seen)

    Priority for canonical name:
        1. TS="P" + STT="PF"  (preferred term, preferred form)
        2. ISPREF="Y"
        3. First English string seen
        4. CUI string itself (fallback if not in MRCONSO)
    """
    print(f"  Reading MRCONSO from {mrconso_path} ...")

    from collections import OrderedDict

    pref_pf    : Dict[str, str]         = {}
    pref_ispref: Dict[str, str]         = {}
    all_eng    : Dict[str, OrderedDict] = defaultdict(OrderedDict)

    with open(mrconso_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) < 18:
                continue

            cui    = parts[0]
            lat    = parts[1]
            ts     = parts[2]
            stt    = parts[4]
            ispref = parts[6]
            string = parts[14]

            if lat != "ENG":
                continue
            if cui not in target_cuis:
                continue
            if not string.strip():
                continue

            all_eng[cui][string] = None

            if ts == "P" and stt == "PF" and cui not in pref_pf:
                pref_pf[cui] = string
            elif ispref == "Y" and cui not in pref_ispref:
                pref_ispref[cui] = string

    result: Dict[str, Dict] = {}
    for cui in target_cuis:
        if cui not in all_eng:
            result[cui] = {"canonical_name": cui, "synonyms": []}
            continue

        strings_ordered = list(all_eng[cui].keys())

        if cui in pref_pf:
            canonical = pref_pf[cui]
        elif cui in pref_ispref:
            canonical = pref_ispref[cui]
        else:
            canonical = strings_ordered[0]

        synonyms = [s for s in strings_ordered if s != canonical]
        if MAX_SYN > 0:
            synonyms = synonyms[:MAX_SYN]

        result[cui] = {"canonical_name": canonical, "synonyms": synonyms}

    print(f"  Entity info built for {len(result):,} CUIs")
    return result


# ============================================================
# Step 3 — Build CUI -> semantic type list from UMLS MRSTY.RRF
#           (authoritative source -- NOT derived from corpus annotations)
# ============================================================
def build_cui_sem_types_from_umls(
    mrsty_path: Path,
    target_cuis: Set[str],
) -> Dict[str, List[str]]:
    """
    Read MRSTY.RRF for authoritative CUI -> semantic type assignments.

    MRSTY.RRF columns (pipe-separated, no header):
        0: CUI   1: TUI   2: STN   3: STY   4: ATUI   5: CVF

    Returns {cui: [STY, ...]} where STY is the full semantic type name,
    e.g. "Disease or Syndrome", "Pharmacologic Substance".
    Types are ordered by first appearance in the file.

    Why MRSTY and not corpus annotations?
    - Corpus annotations record the type a human assigned to a specific mention
      in context -- not the intrinsic type of the CUI itself.
    - The same CUI can appear under different annotator-assigned types across docs.
    - MRSTY is the UMLS ground-truth assignment. It is used ONLY for the entity
      index (semantic type breakdown analysis). Per-record type_map fields are
      built separately from the actual annotations in each record.
    """
    print(f"  Reading MRSTY from {mrsty_path} ...")
    cui_types: Dict[str, List[str]] = defaultdict(list)

    with open(mrsty_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) < 4:
                continue
            cui = parts[0]
            sty = parts[3]   # e.g. "Disease or Syndrome"
            if cui not in target_cuis:
                continue
            if sty and sty not in cui_types[cui]:
                cui_types[cui].append(sty)

    result  = dict(cui_types)
    missing = target_cuis - result.keys()
    print(f"  UMLS semantic types loaded for {len(result):,} CUIs "
          f"({len(missing):,} not found in MRSTY -> will use 'UNKNOWN')")
    return result


# ============================================================
# Step 4 — Build CUI -> definition from UMLS MRDEF.RRF
# ============================================================
# Priority: NCI > MSH > SNOMEDCT_US > GO > HPO > CSP > MEDLINEPLUS > PDQ
# Non-English sources (MSHPOR, MSHSPA, MSHCZE, MSHSWE, MSHNOR, SCTSPA…)
# are skipped entirely.  Only the highest-priority definition is kept per CUI.
# CUIs with no definition in any English source are silently left out of the
# returned dict — callers treat absence as "no definition available".

DEFINITION_SOURCE_PRIORITY = [
    "NCI", "MSH", "SNOMEDCT_US", "GO", "HPO",
    "CSP", "MEDLINEPLUS", "PDQ", "HL7V3.0",
]

def build_cui_definitions_from_umls(
    mrdef_path: Path,
    target_cuis: Set[str],
    source_priority: Optional[List[str]] = None,
) -> Dict[str, str]:
    """
    Read MRDEF.RRF and select the single best English definition per CUI.

    MRDEF.RRF columns (pipe-separated, no header):
        0: CUI  1: AUI  2: ATUI  3: SATUI  4: SAB  5: DEF  6: SUPPRESS  7: CVF

    Returns {cui: definition_string}.
    CUIs with no matching English definition are absent from the result.
    """
    if source_priority is None:
        source_priority = DEFINITION_SOURCE_PRIORITY

    priority_index = {src: i for i, src in enumerate(source_priority)}

    # {cui: (priority_rank, def_text)}  — lower rank = better
    best: Dict[str, Tuple[int, str]] = {}

    print(f"  Reading MRDEF from {mrdef_path} ...")
    with open(mrdef_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) < 6:
                continue
            cui      = parts[0]
            sab      = parts[4]
            def_text = parts[5].strip()

            if cui not in target_cuis:
                continue
            if sab not in priority_index:
                continue          # non-English or low-priority source
            if not def_text:
                continue

            rank = priority_index[sab]
            if cui not in best or rank < best[cui][0]:
                best[cui] = (rank, def_text)

    result = {cui: def_text for cui, (_, def_text) in best.items()}

    covered = len(result)
    missing = len(target_cuis) - covered
    print(f"  Definitions found for {covered:,}/{len(target_cuis):,} CUIs "
          f"({missing:,} will keep names-only text)")

    # Source breakdown
    source_used: Dict[str, int] = defaultdict(int)
    for cui, (rank, _) in best.items():
        source_used[source_priority[rank]] += 1
    print(f"  Source breakdown (winning source per CUI):")
    for src in source_priority:
        if src in source_used:
            print(f"    {src:<20} {source_used[src]:>6,} CUIs")

    return result


# ============================================================
# Step 5 — Full text reconstruction + offset verification
# ============================================================
def reconstruct_full_text(doc: Dict) -> Tuple[str, str]:
    """
    Reconstruct the full document text used for character offset calculations.

    MedMentions PubTator offsets reference title + separator + abstract.
    We detect whether the separator is ' ' or newline by testing against the
    first mention.

    Returns (full_text, separator_used).
    """
    title    = doc["title"]
    abstract = doc["abstract"]

    if not title:
        return abstract, ""
    if not abstract:
        return title, ""

    for sep in [" ", "\n"]:
        text = title + sep + abstract
        for m in doc["mentions"]:
            extracted = text[m["start"]:m["end"]]
            if extracted == m["text"]:
                return text, sep
            else:
                break

    return title + " " + abstract, " "


# ============================================================
# Step 5 — Sentence splitting + mention assignment
# ============================================================
def _get_sentence_spans(full_text: str) -> List[Tuple[int, int]]:
    """
    Split full_text into sentences and return (start, end) char spans.
    Uses nltk.sent_tokenize if available, otherwise a simple regex fallback.
    """
    if _NLTK_AVAILABLE:
        from nltk.tokenize import sent_tokenize
        sentences = sent_tokenize(full_text)
    else:
        import re
        sentences = re.split(r'(?<=[.!?])\s+', full_text)

    spans: List[Tuple[int, int]] = []
    pos = 0
    for sent in sentences:
        start = full_text.find(sent, pos)
        if start == -1:
            start = pos
        end = start + len(sent)
        spans.append((start, end))
        pos = end
    return spans


def assign_mentions_to_sentences(
    full_text: str,
    mentions: List[Dict],
) -> List[Dict]:
    """
    Split full_text into sentences and group mentions by sentence.

    Returns list of sentence dicts (only sentences with >=1 mention):
    {
        "sent_idx": int,
        "text":     str,   plain sentence text
        "start":    int,   sentence start offset in full_text
        "end":      int,
        "mentions": [mention dicts with start/end relative to full_text]
    }
    """
    spans = _get_sentence_spans(full_text)
    sent_to_mentions: Dict[int, List[Dict]] = defaultdict(list)

    for m in mentions:
        assigned = False
        for i, (s_start, s_end) in enumerate(spans):
            if s_start <= m["start"] < s_end:
                sent_to_mentions[i].append(m)
                assigned = True
                break
        if not assigned:
            closest = min(range(len(spans)), key=lambda i: abs(spans[i][1] - m["start"]))
            sent_to_mentions[closest].append(m)

    result = []
    for i, (s_start, s_end) in enumerate(spans):
        if i not in sent_to_mentions:
            continue
        result.append({
            "sent_idx": i,
            "text":     full_text[s_start:s_end].strip(),
            "start":    s_start,
            "end":      s_end,
            "mentions": sent_to_mentions[i],
        })
    return result


def make_marked_text(sent_text: str, sent_start: int, mention: Dict) -> str:
    """
    Insert [START] ... [END] around the mention span within the sentence.
    Offsets are absolute (relative to full document text), so we subtract sent_start.
    """
    rel_start = mention["start"] - sent_start
    rel_end   = mention["end"]   - sent_start

    rel_start = max(0, min(rel_start, len(sent_text)))
    rel_end   = max(rel_start, min(rel_end, len(sent_text)))

    return (
        sent_text[:rel_start]
        + "[START] "
        + sent_text[rel_start:rel_end]
        + " [END]"
        + sent_text[rel_end:]
    )


# ============================================================
# Step 6 — Build records for each level
# ============================================================

def build_abstract_records(documents: List[Dict]) -> List[Dict]:
    """
    One record per document.
    type_map is built from the actual annotations in THIS document only --
    not from a global corpus map. If C123 was tagged T047 here but T033
    elsewhere in the corpus, only T047 appears in this record's type_map.
    """
    records = []
    for doc in documents:
        full_text, _ = reconstruct_full_text(doc)
        gold_cuis = list(dict.fromkeys(m["cui"] for m in doc["mentions"]))
        if not gold_cuis:
            continue
        type_map: Dict[str, List[str]] = {}
        for m in doc["mentions"]:
            if m["cui"] not in type_map:
                type_map[m["cui"]] = []
            if m["semantic_type"] not in type_map[m["cui"]]:
                type_map[m["cui"]].append(m["semantic_type"])
        records.append({
            "doc_id":    doc["pmid"],
            "text":      full_text,
            "gold_cuis": gold_cuis,
            "type_map":  type_map,
        })
    return records


def build_sentence_records(documents: List[Dict]) -> List[Dict]:
    """
    One record per sentence that contains at least one mention.
    type_map is built from the actual annotations in THIS sentence only.
    """
    records = []
    for doc in documents:
        full_text, _ = reconstruct_full_text(doc)
        sentences = assign_mentions_to_sentences(full_text, doc["mentions"])

        for sent in sentences:
            gold_cuis = list(dict.fromkeys(m["cui"] for m in sent["mentions"]))
            if not gold_cuis:
                continue
            sentence_id = f"{doc['pmid']}_s{sent['sent_idx']}"
            type_map: Dict[str, List[str]] = {}
            for m in sent["mentions"]:
                if m["cui"] not in type_map:
                    type_map[m["cui"]] = []
                if m["semantic_type"] not in type_map[m["cui"]]:
                    type_map[m["cui"]].append(m["semantic_type"])
            records.append({
                "doc_id":      doc["pmid"],
                "sentence_id": sentence_id,
                "text":        sent["text"],
                "gold_cuis":   gold_cuis,
                "type_map":    type_map,
            })
    return records


def build_mention_records(documents: List[Dict]) -> List[Dict]:
    """
    One record per annotated mention.
    semantic_type comes directly from the PubTator annotation for that mention.
    """
    records = []
    for doc in documents:
        full_text, _ = reconstruct_full_text(doc)
        sentences = assign_mentions_to_sentences(full_text, doc["mentions"])

        for sent in sentences:
            sentence_id = f"{doc['pmid']}_s{sent['sent_idx']}"
            for m_idx, m in enumerate(sent["mentions"]):
                mention_id  = f"{sentence_id}_m{m_idx}"
                marked_text = make_marked_text(sent["text"], sent["start"], m)
                records.append({
                    "doc_id":        doc["pmid"],
                    "sentence_id":   sentence_id,
                    "mention_id":    mention_id,
                    "text":          sent["text"],
                    "marked_text":   marked_text,
                    "mention_text":  m["text"],
                    "gold_cui":      m["cui"],
                    "semantic_type": m["semantic_type"],
                })
    return records


# ============================================================
# Step 7 — Build entity files
# ============================================================

def build_entity_records(
    target_cuis: Set[str],
    entity_info: Dict[str, Dict],
    umls_sem_types: Dict[str, List[str]],
    include_synonyms: bool,
    definitions: Optional[Dict[str, str]] = None,
) -> List[Dict]:
    """
    Build entity records for the retrieval index.

    canonical.jsonl          : text = canonical name only
    canonical_synonyms.jsonl : text = "canonical | syn1 | syn2 | ..."
    canonical_enriched.jsonl : text = "canonical | syn1 | syn2 | Sem Type | definition"
                               (pass definitions={cui: def_str} to enable)

    When definitions is provided (enriched mode):
      - Semantic type names are appended after synonyms (one segment per type)
      - The UMLS definition is appended last (if available for this CUI)
      - The raw definition string is also stored in record["definition"]

    semantic_types comes from UMLS MRSTY.RRF (authoritative CUI-level assignment),
    NOT from corpus annotations. Full names e.g. "Disease or Syndrome".
    """
    records = []
    for cui in sorted(target_cuis):
        info      = entity_info.get(cui, {"canonical_name": cui, "synonyms": []})
        canonical = info["canonical_name"]
        synonyms  = info["synonyms"]
        sem_types = umls_sem_types.get(cui, ["UNKNOWN"])

        if include_synonyms and synonyms:
            text = canonical + SYN_SEP + SYN_SEP.join(synonyms)
        else:
            text = canonical

        record: Dict = {
            "cui":            cui,
            "text":           text,
            "semantic_types": sem_types,
        }
        if include_synonyms:
            record["canonical_name"] = canonical
            record["synonyms"]       = synonyms

        # Enriched mode: append semantic types and definition to text field
        if definitions is not None:
            # Append each semantic type name as a separate segment
            if sem_types and sem_types != ["UNKNOWN"]:
                text = text + SYN_SEP + SYN_SEP.join(sem_types)

            # Append definition if available
            def_text = definitions.get(cui)
            if def_text:
                text = text + SYN_SEP + def_text
                record["definition"] = def_text

            record["text"] = text

        records.append(record)
    return records


# ============================================================
# Helpers
# ============================================================

def write_jsonl(records: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(records):>8,} records -> {path}")


def print_split_stats(
    split_name: str,
    abstract: List[Dict],
    sentence: List[Dict],
    mention: List[Dict],
) -> None:
    print(f"\n  {split_name.upper()}")
    print(f"    Abstract records:  {len(abstract):>8,}")
    print(f"    Sentence records:  {len(sentence):>8,}")
    print(f"    Mention  records:  {len(mention):>8,}")
    if abstract:
        avg_gold = sum(len(r["gold_cuis"]) for r in abstract) / len(abstract)
        print(f"    Avg gold / doc:    {avg_gold:>8.2f}")
    if sentence:
        avg_gold = sum(len(r["gold_cuis"]) for r in sentence) / len(sentence)
        print(f"    Avg gold / sent:   {avg_gold:>8.2f}")


# ============================================================
# Main
# ============================================================

def main() -> None:
    print("=" * 80)
    print("MEDMENTIONS DATA PREPARATION")
    print("=" * 80)
    print(f"  Raw MedMentions : {RAW_MM}")
    print(f"  Raw UMLS        : {RAW_UMLS}")
    print(f"  Output dir      : {OUT_DIR}")
    print(f"  Synonym sep     : '{SYN_SEP}'")
    print(f"  Max synonyms    : {MAX_SYN if MAX_SYN > 0 else 'all'}")

    if not _NLTK_AVAILABLE:
        print("\n  [WARNING] nltk punkt tokeniser not found -- using simple sentence splitter.")
        print("  Run: pip install nltk && python -c \"import nltk; nltk.download('punkt')\"")

    # ── 1. Parse raw MedMentions ──────────────────────────────────────────────
    pubtator_path = RAW_MM / "corpus_pubtator.txt.gz"
    if not pubtator_path.exists():
        raise FileNotFoundError(pubtator_path)

    print(f"\n[1/7] Parsing PubTator file...")
    documents = parse_pubtator(pubtator_path)
    print(f"  Parsed {len(documents):,} documents")

    # ── 2. Load split PMIDs ───────────────────────────────────────────────────
    print(f"\n[2/7] Loading split PMIDs...")
    train_pmids = load_pmids(RAW_MM / "corpus_pubtator_pmids_trng.txt")
    dev_pmids   = load_pmids(RAW_MM / "corpus_pubtator_pmids_dev.txt")
    test_pmids  = load_pmids(RAW_MM / "corpus_pubtator_pmids_test.txt")
    print(f"  Train: {len(train_pmids):,}  Dev: {len(dev_pmids):,}  Test: {len(test_pmids):,}")

    train_docs = [d for d in documents if d["pmid"] in train_pmids]
    dev_docs   = [d for d in documents if d["pmid"] in dev_pmids]
    test_docs  = [d for d in documents if d["pmid"] in test_pmids]
    print(f"  Matched -- Train: {len(train_docs):,}  Dev: {len(dev_docs):,}  Test: {len(test_docs):,}")

    # ── 3. Collect all target CUIs from corpus annotations ───────────────────
    print(f"\n[3/7] Collecting CUIs from corpus annotations...")
    target_cuis: Set[str] = set()
    for doc in documents:
        for m in doc["mentions"]:
            target_cuis.add(m["cui"])
    print(f"  Unique CUIs: {len(target_cuis):,}")

    # ── 4. Build entity names from UMLS MRCONSO ───────────────────────────────
    mrconso_path = RAW_UMLS / "MRCONSO.RRF"
    if not mrconso_path.exists():
        raise FileNotFoundError(mrconso_path)

    print(f"\n[4/7] Building entity names from UMLS MRCONSO...")
    entity_info = build_entity_info(mrconso_path, target_cuis)

    # ── 5. Build semantic types from UMLS MRSTY (authoritative) ─────────────
    mrsty_path = RAW_UMLS / "MRSTY.RRF"
    if not mrsty_path.exists():
        raise FileNotFoundError(mrsty_path)

    print(f"\n[5/7] Building semantic types from UMLS MRSTY...")
    umls_sem_types = build_cui_sem_types_from_umls(mrsty_path, target_cuis)

    type_counts: Dict[str, int] = defaultdict(int)
    for types in umls_sem_types.values():
        for t in types:
            type_counts[t] += 1
    print(f"  Unique UMLS semantic types: {len(type_counts)}")
    print(f"  Top 15 by CUI count:")
    for t, c in sorted(type_counts.items(), key=lambda x: -x[1])[:15]:
        print(f"    {t:<40} {c:>6,} CUIs")
    multi_type = sum(1 for v in umls_sem_types.values() if len(v) > 1)
    print(f"  CUIs with >1 semantic type: {multi_type:,} "
          f"({100 * multi_type / max(len(umls_sem_types), 1):.1f}%)")

    # ── 6. Build definitions from UMLS MRDEF ─────────────────────────────────
    mrdef_path = RAW_UMLS / "MRDEF.RRF"
    if not mrdef_path.exists():
        print(f"\n[6/7] MRDEF.RRF not found at {mrdef_path} -- skipping definitions.")
        cui_definitions: Dict[str, str] = {}
    else:
        print(f"\n[6/7] Building definitions from UMLS MRDEF...")
        cui_definitions = build_cui_definitions_from_umls(mrdef_path, target_cuis)

    # ── 7. Build and write all records ───────────────────────────────────────
    print(f"\n[7/7] Building and writing records...")

    for split_name, docs in [("train", train_docs), ("dev", dev_docs), ("test", test_docs)]:
        print(f"\n  Processing {split_name} split ({len(docs):,} docs)...")

        abstract_recs = build_abstract_records(docs)
        sentence_recs = build_sentence_records(docs)
        mention_recs  = build_mention_records(docs)

        print_split_stats(split_name, abstract_recs, sentence_recs, mention_recs)

        write_jsonl(abstract_recs, OUT_DIR / "abstract" / f"{split_name}.jsonl")
        write_jsonl(sentence_recs, OUT_DIR / "sentence" / f"{split_name}.jsonl")
        write_jsonl(mention_recs,  OUT_DIR / "mention"  / f"{split_name}.jsonl")

    print(f"\n  Building entity files...")

    # canonical.jsonl — names only (unchanged)
    canonical_recs = build_entity_records(
        target_cuis, entity_info, umls_sem_types, include_synonyms=False
    )
    write_jsonl(canonical_recs, OUT_DIR / "entities" / "canonical.jsonl")

    # canonical_synonyms.jsonl — names + synonyms (unchanged)
    synonym_recs = build_entity_records(
        target_cuis, entity_info, umls_sem_types, include_synonyms=True
    )
    write_jsonl(synonym_recs, OUT_DIR / "entities" / "canonical_synonyms.jsonl")

    # canonical_enriched.jsonl — names + synonyms + semantic types + UMLS definition
    enriched_recs = build_entity_records(
        target_cuis, entity_info, umls_sem_types,
        include_synonyms=True,
        definitions=cui_definitions,
    )
    write_jsonl(enriched_recs, OUT_DIR / "entities" / "canonical_enriched.jsonl")

    # Quick coverage stats for enriched file
    n_with_def = sum(1 for r in enriched_recs if "definition" in r)
    print(f"\n  Enriched entity stats:")
    print(f"    Total entities         : {len(enriched_recs):>8,}")
    print(f"    With UMLS definition   : {n_with_def:>8,} "
          f"({100 * n_with_def / max(len(enriched_recs), 1):.1f}%)")
    print(f"    Names-only (no def.)   : {len(enriched_recs) - n_with_def:>8,}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print("DONE")
    print(f"{'=' * 80}")
    print(f"  Output directory: {OUT_DIR}")
    print(f"\n  Quick verification -- check a few records:")
    print(f"    head -1 {OUT_DIR}/abstract/dev.jsonl | python -m json.tool")
    print(f"    head -1 {OUT_DIR}/mention/dev.jsonl  | python -m json.tool")
    print(f"    head -1 {OUT_DIR}/entities/canonical_synonyms.jsonl | python -m json.tool")
    print(f"    head -1 {OUT_DIR}/entities/canonical_enriched.jsonl | python -m json.tool")


if __name__ == "__main__":
    if not _NLTK_AVAILABLE:
        try:
            import nltk
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            _NLTK_AVAILABLE = True
        except Exception:
            pass

    main()
