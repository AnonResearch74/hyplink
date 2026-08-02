#!/usr/bin/env python3
"""
evaluate_get_sentence.py

Evaluates GET's output on sentence-level MedMentions using the SAME metrics
as Hypencoder so both models can be compared in a single table.

Key design choice — CUI-level evaluation:
    GET generates entity NAMES (strings). Hypencoder retrieves by EMBEDDING
    similarity to enriched passages. Both are scored by whether they recovered
    the correct CONCEPT (CUI), not whether the string matches exactly.

    Pipeline:
        GET output name  →  name_to_cui.json  →  predicted CUI
        predicted CUI ∈ gold_cuis?  →  hit

Metrics computed (identical to Hypencoder):
    Hit@k       : ≥1 gold CUI found in top-k predictions
    Recall@k    : |gold CUIs found in top-k| / |gold CUIs|
    R-Precision : Recall@|gold| (primary metric)
    MRR         : Mean Reciprocal Rank of first correct CUI
    NDCG@k      : Normalised Discounted Cumulative Gain

Input — GET output format (one JSON per line):
    {"id": "doc_id", "output": [["EntityName1"], ["EntityName2"], ...]}
    OR
    {"id": "doc_id", "output": ["EntityName1", "EntityName2", ...]}
    (handles both list-of-lists and flat list formats)

Run:
    python3 evaluate_get_sentence.py \\
        --get_output      /path/to/get_predictions.jsonl \\
        --gold_path       data/processed/sentence/test.jsonl \\
        --name_to_cui     data/raw/get/data/medmentions_sentence/name_to_cui.json \\
        --out_path        get_sentence_eval_results.json \\
        --ks              1 5 10 20 50

Alternatively, evaluate directly from a GET checkpoint using beam search
(if --checkpoint is provided, runs inference then evaluates):
    python3 evaluate_get_sentence.py \\
        --checkpoint      /path/to/get/checkpoint \\
        --test_file       /path/to/test.jsonl \\
        --label_set_file  /path/to/entities_synonyms.json \\
        --name_to_cui     /path/to/name_to_cui.json \\
        --gold_path       /path/to/test.jsonl \\
        --beam_size       20
"""

import json
import math
import argparse
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict


DEFAULT_KS = [1, 5, 10, 20, 50]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> List[Dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def parse_get_output(output_field) -> List[str]:
    """
    GET predictions come in two formats depending on the decoding script:
      flat list : ["EntityName1", "EntityName2"]
      nested    : [["EntityName1"], ["EntityName2"]]
    Normalise to a flat list of strings.
    """
    names = []
    for item in output_field:
        if isinstance(item, list):
            if item:
                names.append(item[0])   # take first element of inner list
        elif isinstance(item, str):
            names.append(item)
    return names


# ─── Metrics (same formulae as Hypencoder eval) ───────────────────────────────

def compute_metrics(
    predicted_cuis_ranked: List[str],   # ranked list of predicted CUIs (may have dupes)
    gold_cuis: Set[str],                # set of correct CUIs
    ks: List[int],
) -> Dict:
    """
    Compute retrieval metrics for a single query.

    predicted_cuis_ranked : CUIs in beam order (position 0 = rank 1)
    gold_cuis             : set of gold CUIs for this sentence
    """
    R = len(gold_cuis)
    if R == 0:
        return {}

    # Deduplicate predicted CUIs while preserving rank order
    seen: Set[str] = set()
    deduped: List[str] = []
    for cui in predicted_cuis_ranked:
        if cui not in seen:
            seen.add(cui)
            deduped.append(cui)

    n_pred = len(deduped)
    metrics = {}

    # ── Hit@k ─────────────────────────────────────────────────────────────────
    for k in ks:
        top_k = set(deduped[:k])
        metrics[f"hit@{k}"] = 1.0 if top_k & gold_cuis else 0.0

    # ── Recall@k ──────────────────────────────────────────────────────────────
    for k in ks:
        top_k = set(deduped[:k])
        metrics[f"recall@{k}"] = len(top_k & gold_cuis) / R

    # ── R-Precision (Recall@R) ────────────────────────────────────────────────
    top_r = set(deduped[:R])
    metrics["r_precision"] = len(top_r & gold_cuis) / R

    # ── MRR ───────────────────────────────────────────────────────────────────
    mrr = 0.0
    for rank, cui in enumerate(deduped, start=1):
        if cui in gold_cuis:
            mrr = 1.0 / rank
            break
    metrics["mrr"] = mrr

    # ── NDCG@k ────────────────────────────────────────────────────────────────
    for k in ks:
        top_k = deduped[:k]
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, cui in enumerate(top_k, start=1)
            if cui in gold_cuis
        )
        ideal_hits = min(R, k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        metrics[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 0.0

    return metrics


# ─── Main evaluation ──────────────────────────────────────────────────────────

def evaluate(
    get_output: List[Dict],
    gold_by_id: Dict[str, Set[str]],
    name_to_cui: Dict[str, str],
    ks: List[int],
) -> Tuple[Dict, List[Dict]]:
    """
    Evaluate all GET predictions against gold CUIs.

    Returns:
        overall  : aggregated metric averages
        per_rec  : per-record details (for error analysis)
    """
    all_metrics: Dict[str, List[float]] = defaultdict(list)
    per_rec = []

    n_skipped_no_gold = 0
    n_skipped_no_pred = 0
    n_unmapped_names  = 0
    n_total_pred_names = 0

    for rec in get_output:
        doc_id = rec["id"]
        gold_cuis = gold_by_id.get(doc_id)

        if not gold_cuis:
            n_skipped_no_gold += 1
            continue

        # Parse and normalise GET output
        pred_names = parse_get_output(rec.get("output", []))

        if not pred_names:
            n_skipped_no_pred += 1
            # Count as all-miss for this record
            for k in ks:
                all_metrics[f"hit@{k}"].append(0.0)
                all_metrics[f"recall@{k}"].append(0.0)
                all_metrics[f"ndcg@{k}"].append(0.0)
            all_metrics["r_precision"].append(0.0)
            all_metrics["mrr"].append(0.0)
            continue

        # Map names → CUIs (unknown names → keep as string, will be a miss)
        n_total_pred_names += len(pred_names)
        pred_cuis: List[str] = []
        for name in pred_names:
            cui = name_to_cui.get(name)
            if cui is None:
                n_unmapped_names += 1
                pred_cuis.append(f"__UNKNOWN__{name}")  # guaranteed miss
            else:
                pred_cuis.append(cui)

        m = compute_metrics(pred_cuis, gold_cuis, ks)

        for key, val in m.items():
            all_metrics[key].append(val)

        per_rec.append({
            "id":           doc_id,
            "pred_names":   pred_names,
            "pred_cuis":    pred_cuis,
            "gold_cuis":    list(gold_cuis),
            "r_precision":  m.get("r_precision", 0.0),
            "mrr":          m.get("mrr", 0.0),
            "hit@1":        m.get("hit@1", 0.0),
        })

    # Aggregate
    n_evaluated = len([r for r in per_rec])
    overall = {
        key: sum(vals) / len(vals)
        for key, vals in all_metrics.items()
        if vals
    }
    overall["n_evaluated"]        = n_evaluated
    overall["n_skipped_no_gold"]  = n_skipped_no_gold
    overall["n_skipped_no_pred"]  = n_skipped_no_pred
    overall["n_unmapped_names"]   = n_unmapped_names
    overall["n_total_pred_names"] = n_total_pred_names

    return overall, per_rec


# ─── Formatting ───────────────────────────────────────────────────────────────

def print_results(overall: Dict, ks: List[int]) -> None:
    print(f"\n{'─'*55}")
    print(f"  GET Sentence-Level Evaluation (CUI-level scoring)")
    print(f"{'─'*55}")
    print(f"  Records evaluated : {overall.get('n_evaluated', 0):,}")
    print(f"  Skipped (no gold) : {overall.get('n_skipped_no_gold', 0):,}")
    print(f"  Skipped (no pred) : {overall.get('n_skipped_no_pred', 0):,}")
    n_unmapped = overall.get('n_unmapped_names', 0)
    n_total    = overall.get('n_total_pred_names', 1)
    print(f"  Unmapped names    : {n_unmapped:,} / {n_total:,} "
          f"({100*n_unmapped/max(n_total,1):.1f}%)")
    print(f"{'─'*55}")
    print(f"  R-Precision       : {overall.get('r_precision', 0):.4f}")
    print(f"  MRR               : {overall.get('mrr', 0):.4f}")
    print()
    for k in ks:
        h = overall.get(f'hit@{k}', 0)
        r = overall.get(f'recall@{k}', 0)
        n = overall.get(f'ndcg@{k}', 0)
        print(f"  @{k:<4}  Hit={h:.4f}  Recall={r:.4f}  NDCG={n:.4f}")
    print(f"{'─'*55}")


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate GET sentence-level predictions with Hypencoder-compatible metrics."
    )
    parser.add_argument(
        "--get_output", required=True,
        help="Path to GET prediction file (jsonl, one record per line)"
    )
    parser.add_argument(
        "--gold_path", required=True,
        help="Path to sentence-level test.jsonl with gold_cuis field"
    )
    parser.add_argument(
        "--name_to_cui", required=True,
        help="Path to name_to_cui.json (built by build_get_synonym_entities.py)"
    )
    parser.add_argument(
        "--out_path", default="get_sentence_eval_results.json",
        help="Where to save results JSON (default: get_sentence_eval_results.json)"
    )
    parser.add_argument(
        "--ks", nargs="+", type=int, default=DEFAULT_KS,
        help=f"k values for @k metrics (default: {DEFAULT_KS})"
    )
    parser.add_argument(
        "--qualitative_n", type=int, default=10,
        help="Number of worst R-precision records to print (default: 10)"
    )
    args = parser.parse_args()

    get_output_path = Path(args.get_output)
    gold_path       = Path(args.gold_path)
    name_to_cui_path = Path(args.name_to_cui)
    out_path        = Path(args.out_path)
    ks              = sorted(set(args.ks))

    print(f"\nGET output   : {get_output_path}")
    print(f"Gold data    : {gold_path}")
    print(f"name→CUI map : {name_to_cui_path}")
    print(f"Output       : {out_path}")
    print(f"k values     : {ks}")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n[1/3] Loading files...")
    get_output   = load_jsonl(get_output_path)
    gold_records = load_jsonl(gold_path)
    name_to_cui  = load_json(name_to_cui_path)

    print(f"  GET predictions  : {len(get_output):,} records")
    print(f"  Gold records     : {len(gold_records):,} records")
    print(f"  name_to_cui      : {len(name_to_cui):,} entries")

    # Build gold lookup: doc_id → set of gold CUIs
    gold_by_id: Dict[str, Set[str]] = {
        rec["doc_id"]: set(rec["gold_cuis"])
        for rec in gold_records
        if rec.get("gold_cuis")
    }

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\n[2/3] Evaluating...")
    overall, per_rec = evaluate(get_output, gold_by_id, name_to_cui, ks)

    # ── Print results ─────────────────────────────────────────────────────────
    print_results(overall, ks)

    # ── Qualitative: worst records by R-precision ─────────────────────────────
    if args.qualitative_n > 0 and per_rec:
        worst = sorted(per_rec, key=lambda x: x["r_precision"])[:args.qualitative_n]
        print(f"\nWorst {args.qualitative_n} records by R-Precision:")
        for rec in worst:
            print(f"\n  id={rec['id']}  R-Prec={rec['r_precision']:.3f}  "
                  f"MRR={rec['mrr']:.3f}  Hit@1={rec['hit@1']:.0f}")
            print(f"  Predicted: {rec['pred_names'][:5]}")
            print(f"  Gold CUIs: {rec['gold_cuis'][:5]}")

    # ── Save ──────────────────────────────────────────────────────────────────
    print(f"\n[3/3] Saving results → {out_path}")
    results = {
        "overall": overall,
        "per_record_sample": sorted(per_rec, key=lambda x: x["r_precision"])[:20],
    }
    write_json(results, out_path)
    print(f"✓ Done.")


if __name__ == "__main__":
    main()
