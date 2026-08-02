"""
metrics.py — shared evaluation metrics for the MedMentions entity linking project.

Import this in train.py and eval.py. Never copy-paste these functions again.

Usage
-----
from metrics import (
    update_sums, make_sums, finalise,
    print_metric_block, print_definitions,
    breakdown_by_type,
)

# inside an eval loop:
sums = make_sums(TOP_KS)
for predicted_cuis, gold_cuis in examples:
    update_sums(sums, predicted_cuis, gold_cuis, TOP_KS)
metrics = finalise(sums)
print_metric_block(metrics, TOP_KS)

Core function signature (all metric functions):
    func(predicted: List[str], gold: Set[str], ...) -> float

    predicted : ranked list of CUIs, index 0 = rank 1 (highest score)
    gold      : set of correct CUIs for this example

Notes on multi-gold vs single-gold
-----------------------------------
- Abstract level : |gold| ≈ 35   (all entities in the document)
- Sentence level : |gold| ≈ 3-4  (all entities in the sentence)
- Mention level  : |gold| = 1    (single annotated mention)

When |gold| = 1:
    Recall@k    = Hit@k           (same number)
    R-Precision = Hit@1 = Accuracy
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Set


# ============================================================
# Metric definitions string  (print once at start of training)
# ============================================================
DEFINITIONS = """
================================================================================
METRIC DEFINITIONS
================================================================================
  Hit@k        1 if ANY gold CUI appears in top-k predictions, else 0.
               Lenient — one hit anywhere in the list is enough.

  Recall@k     (# gold CUIs found in top-k) / |gold|
               Strict — measures coverage of the FULL gold set.
               When |gold|=1 (mention level), equals Hit@k.

  Precision@k  (# gold CUIs found in top-k) / k
  F1@k         Harmonic mean of Precision@k and Recall@k.

  NDCG@k       Normalised Discounted Cumulative Gain.
               Like Recall@k but penalises gold CUIs ranked lower —
               finding a gold at rank 1 is worth more than rank 9.

  MRR          Mean Reciprocal Rank = 1 / rank of the FIRST gold CUI.
               Measures how quickly the model surfaces at least one answer.

  R-Precision  Recall@|gold| — precision at exactly the gold set size cutoff.
               The single best summary metric for multi-gold retrieval.
               When |gold|=1, equals Hit@1 = Accuracy.

  MacroPrec@k  Average of Precision@k over all examples (per-example average).
  MicroPrec@k  Total hits across ALL examples / (k × n_examples).
               Micro gives more weight to examples with many golds.
================================================================================
"""


def print_definitions() -> None:
    """Print metric definitions once at the start of a training/eval run."""
    print(DEFINITIONS)


# ============================================================
# Core metric functions
# ============================================================

def hit_at_k(predicted: List[str], gold: Set[str], k: int) -> float:
    """1 if any gold CUI is in the top-k predictions, else 0."""
    return 1.0 if any(c in gold for c in predicted[:k]) else 0.0


def recall_at_k(predicted: List[str], gold: Set[str], k: int) -> float:
    """Fraction of gold CUIs found in the top-k predictions."""
    if not gold:
        return 0.0
    hits = sum(1 for c in predicted[:k] if c in gold)
    return hits / len(gold)


def precision_at_k(predicted: List[str], gold: Set[str], k: int) -> float:
    """Fraction of top-k predictions that are gold CUIs."""
    if k == 0:
        return 0.0
    hits = sum(1 for c in predicted[:k] if c in gold)
    return hits / k


def f1_at_k(predicted: List[str], gold: Set[str], k: int) -> float:
    """Harmonic mean of Precision@k and Recall@k."""
    p = precision_at_k(predicted, gold, k)
    r = recall_at_k(predicted, gold, k)
    return (2 * p * r) / (p + r) if (p + r) > 0 else 0.0


def ndcg_at_k(predicted: List[str], gold: Set[str], k: int) -> float:
    """
    Normalised Discounted Cumulative Gain at k.
    Gold CUIs are treated as equally relevant (binary relevance).
    """
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, c in enumerate(predicted[:k], start=1)
        if c in gold
    )
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def reciprocal_rank(predicted: List[str], gold: Set[str]) -> float:
    """1 / rank of the first gold CUI in the ranked list. 0 if none found."""
    for rank, c in enumerate(predicted, start=1):
        if c in gold:
            return 1.0 / rank
    return 0.0


def r_precision(predicted: List[str], gold: Set[str]) -> float:
    """
    Precision at rank |gold|.
    The single best summary metric for multi-gold retrieval:
    asks 'did the model put exactly the right number of correct answers
    in its top-|gold| predictions?'
    When |gold|=1, equals Hit@1 = Accuracy.
    """
    r = len(gold)
    if r == 0:
        return 0.0
    return sum(1 for c in predicted[:r] if c in gold) / r


# ============================================================
# Accumulator  (make → update in loop → finalise)
# ============================================================

def make_sums(top_ks: List[int]) -> Dict:
    """
    Initialise a fresh metric accumulator.
    Pass to update_sums() for each example, then finalise() at the end.
    """
    return {
        "hit":         {k: 0.0 for k in top_ks},
        "recall":      {k: 0.0 for k in top_ks},
        "macro_prec":  {k: 0.0 for k in top_ks},
        "macro_f1":    {k: 0.0 for k in top_ks},
        "ndcg":        {k: 0.0 for k in top_ks},
        "mrr":         0.0,
        "r_precision": 0.0,
        # micro metrics pool hits and golds across all examples
        "micro_hits":  {k: 0 for k in top_ks},
        "micro_gold":  0,
        # bookkeeping
        "n":           0,
        "_top_ks":     list(top_ks),
    }


def update_sums(
    sums: Dict,
    predicted: List[str],
    gold: Set[str],
    top_ks: Optional[List[int]] = None,
) -> None:
    """
    Update running sums with one example.
    Modifies sums in-place — no return value.

    top_ks is optional; if omitted, uses the value stored in sums["_top_ks"].
    """
    if top_ks is None:
        top_ks = sums["_top_ks"]

    for k in top_ks:
        hits_k = sum(1 for c in predicted[:k] if c in gold)
        sums["hit"][k]        += hit_at_k(predicted, gold, k)
        sums["recall"][k]     += recall_at_k(predicted, gold, k)
        sums["macro_prec"][k] += precision_at_k(predicted, gold, k)
        sums["macro_f1"][k]   += f1_at_k(predicted, gold, k)
        sums["ndcg"][k]       += ndcg_at_k(predicted, gold, k)
        sums["micro_hits"][k] += hits_k

    sums["mrr"]          += reciprocal_rank(predicted, gold)
    sums["r_precision"]  += r_precision(predicted, gold)
    sums["micro_gold"]   += len(gold)
    sums["n"]            += 1


def finalise(sums: Dict) -> Dict:
    """
    Compute final averages from accumulated sums.
    Returns a clean metrics dict ready for logging / printing.
    """
    n      = sums["n"]
    top_ks = sums["_top_ks"]

    if n == 0:
        raise ValueError("No examples accumulated — cannot finalise empty sums.")

    out: Dict = {
        "hit":        {f"Hit@{k}":       sums["hit"][k]        / n for k in top_ks},
        "recall":     {f"Recall@{k}":    sums["recall"][k]     / n for k in top_ks},
        "macro_prec": {f"MacroPrec@{k}": sums["macro_prec"][k] / n for k in top_ks},
        "macro_f1":   {f"MacroF1@{k}":   sums["macro_f1"][k]   / n for k in top_ks},
        "ndcg":       {f"NDCG@{k}":      sums["ndcg"][k]       / n for k in top_ks},
        "mrr":        sums["mrr"]        / n,
        "r_precision":sums["r_precision"]/ n,
        "n":          n,
    }

    # Micro metrics
    total_gold = sums["micro_gold"]
    out["micro_prec"]   = {}
    out["micro_recall"] = {}
    out["micro_f1"]     = {}
    for k in top_ks:
        h     = sums["micro_hits"][k]
        mp    = h / (k * n)
        mr    = h / total_gold if total_gold > 0 else 0.0
        denom = mp + mr
        mf1   = (2 * mp * mr) / denom if denom > 0 else 0.0
        out["micro_prec"][f"MicroPrec@{k}"]     = mp
        out["micro_recall"][f"MicroRecall@{k}"] = mr
        out["micro_f1"][f"MicroF1@{k}"]         = mf1

    return out


# ============================================================
# Semantic type breakdown
# ============================================================

def breakdown_by_type(
    examples: List[Dict],
    top_ks: List[int],
) -> Dict[str, Dict]:
    """
    Compute metrics broken down by semantic type.

    Parameters
    ----------
    examples : list of dicts, each with:
        {
            "predicted": List[str],           ranked CUI list
            "gold":      Set[str],            gold CUI set
            "type_map":  Dict[str, List[str]] CUI -> list of semantic types
                                              (index 0 = primary type)
        }
    top_ks : list of k values

    Returns
    -------
    {
        "DISO": <metrics dict from finalise()>,
        "CHEM": <metrics dict from finalise()>,
        ...
        "_all": <metrics dict across all examples>  (sanity check)
    }

    Notes
    -----
    - Each gold CUI contributes to ALL of its semantic type buckets.
      (A CUI with types ["CHEM", "BODM"] is counted in both.)
    - When evaluating a sentence/abstract with multiple gold CUIs,
      the same predicted list is evaluated against each per-type
      gold subset separately.
    """
    type_sums: Dict[str, Dict] = defaultdict(lambda: make_sums(top_ks))
    all_sums  = make_sums(top_ks)

    for ex in examples:
        predicted = ex["predicted"]
        gold      = ex["gold"]           # full gold set for this example
        type_map  = ex.get("type_map", {})

        # overall (all types pooled)
        update_sums(all_sums, predicted, gold, top_ks)

        # collect all types that appear in this example's gold set
        types_in_example: Dict[str, Set[str]] = defaultdict(set)
        for cui in gold:
            for sem_type in type_map.get(cui, ["UNKNOWN"]):
                types_in_example[sem_type].add(cui)

        # evaluate the same predicted list against each type's gold subset
        for sem_type, type_gold in types_in_example.items():
            update_sums(type_sums[sem_type], predicted, type_gold, top_ks)

    result = {t: finalise(s) for t, s in type_sums.items()}
    result["_all"] = finalise(all_sums)
    return result


# ============================================================
# Pretty printing
# ============================================================

def print_metric_block(
    metrics: Dict,
    top_ks: List[int],
    title: str = "",
    show_micro: bool = True,
) -> None:
    """Print a formatted metric block to stdout."""
    if title:
        print(f"\n{'=' * 80}")
        print(title)
        print(f"{'=' * 80}")

    print(f"\n  Hit@k  (≥1 gold in top-k)")
    for k in top_ks:
        print(f"    Hit@{k:<3}: {metrics['hit'][f'Hit@{k}']:.4f}")

    print(f"\n  Recall@k  (fraction of ALL golds found)")
    for k in top_ks:
        print(f"    Recall@{k:<3}: {metrics['recall'][f'Recall@{k}']:.4f}")

    print(f"\n  MacroPrecision@k")
    for k in top_ks:
        print(f"    MacroPrec@{k:<3}: {metrics['macro_prec'][f'MacroPrec@{k}']:.4f}")

    print(f"\n  MacroF1@k")
    for k in top_ks:
        print(f"    MacroF1@{k:<3}: {metrics['macro_f1'][f'MacroF1@{k}']:.4f}")

    if show_micro and "micro_prec" in metrics:
        print(f"\n  MicroPrecision@k  (pooled across all examples)")
        for k in top_ks:
            print(f"    MicroPrec@{k:<3}: {metrics['micro_prec'][f'MicroPrec@{k}']:.4f}")

        print(f"\n  MicroRecall@k")
        for k in top_ks:
            print(f"    MicroRecall@{k:<3}: {metrics['micro_recall'][f'MicroRecall@{k}']:.4f}")

        print(f"\n  MicroF1@k")
        for k in top_ks:
            print(f"    MicroF1@{k:<3}: {metrics['micro_f1'][f'MicroF1@{k}']:.4f}")

    print(f"\n  NDCG@k")
    for k in top_ks:
        print(f"    NDCG@{k:<3}: {metrics['ndcg'][f'NDCG@{k}']:.4f}")

    print(f"\n  MRR:          {metrics['mrr']:.4f}")
    print(f"  R-Precision:  {metrics['r_precision']:.4f}")
    print(f"  N examples:   {metrics['n']:,}")


def print_type_breakdown(
    type_metrics: Dict[str, Dict],
    top_ks: List[int],
    sort_by: str = "r_precision",
) -> None:
    """
    Print a compact per-semantic-type breakdown table.

    type_metrics : output of breakdown_by_type()
    sort_by      : metric key to sort rows by (descending)
    """
    # exclude the _all summary row for sorting, add it at the bottom
    rows = {t: m for t, m in type_metrics.items() if t != "_all"}

    print(f"\n{'=' * 80}")
    print(f"SEMANTIC TYPE BREAKDOWN  (sorted by {sort_by}, descending)")
    print(f"{'=' * 80}")

    k_report = top_ks[0] if top_ks else 1   # e.g. show Hit@1 and Recall@10 in table
    k_recall = 10 if 10 in top_ks else top_ks[-1]

    header = (
        f"  {'Type':<8}  {'N':>6}  "
        f"{'R-Prec':>7}  {'MRR':>7}  "
        f"{'Hit@'+str(k_report):>7}  "
        f"{'Rec@'+str(k_recall):>7}  "
        f"{'NDCG@'+str(k_recall):>8}"
    )
    print(header)
    print(f"  {'-'*76}")

    sorted_rows = sorted(rows.items(), key=lambda x: x[1].get(sort_by, 0), reverse=True)
    for sem_type, m in sorted_rows:
        print(
            f"  {sem_type:<8}  {m['n']:>6,}  "
            f"{m['r_precision']:>7.4f}  {m['mrr']:>7.4f}  "
            f"{m['hit'][f'Hit@{k_report}']:>7.4f}  "
            f"{m['recall'][f'Recall@{k_recall}']:>7.4f}  "
            f"{m['ndcg'][f'NDCG@{k_recall}']:>8.4f}"
        )

    # print _all at the bottom as a summary
    if "_all" in type_metrics:
        m = type_metrics["_all"]
        print(f"  {'-'*76}")
        print(
            f"  {'ALL':<8}  {m['n']:>6,}  "
            f"{m['r_precision']:>7.4f}  {m['mrr']:>7.4f}  "
            f"{m['hit'][f'Hit@{k_report}']:>7.4f}  "
            f"{m['recall'][f'Recall@{k_recall}']:>7.4f}  "
            f"{m['ndcg'][f'NDCG@{k_recall}']:>8.4f}"
        )


# ============================================================
# wandb logging helper
# ============================================================

def metrics_to_wandb_dict(
    metrics: Dict,
    top_ks: List[int],
    prefix: str = "eval",
) -> Dict[str, float]:
    """
    Flatten a metrics dict into a flat key→float dict for wandb.log().

    Example:
        wandb.log(metrics_to_wandb_dict(metrics, TOP_KS, prefix="eval"))

    prefix : e.g. "eval", "eval/type/DISO", "train"
    """
    out: Dict[str, float] = {}

    for k in top_ks:
        out[f"{prefix}/hit@{k}"]        = metrics["hit"][f"Hit@{k}"]
        out[f"{prefix}/recall@{k}"]     = metrics["recall"][f"Recall@{k}"]
        out[f"{prefix}/macro_prec@{k}"] = metrics["macro_prec"][f"MacroPrec@{k}"]
        out[f"{prefix}/macro_f1@{k}"]   = metrics["macro_f1"][f"MacroF1@{k}"]
        out[f"{prefix}/ndcg@{k}"]       = metrics["ndcg"][f"NDCG@{k}"]
        if "micro_prec" in metrics:
            out[f"{prefix}/micro_prec@{k}"]   = metrics["micro_prec"][f"MicroPrec@{k}"]
            out[f"{prefix}/micro_recall@{k}"]  = metrics["micro_recall"][f"MicroRecall@{k}"]
            out[f"{prefix}/micro_f1@{k}"]      = metrics["micro_f1"][f"MicroF1@{k}"]

    out[f"{prefix}/mrr"]         = metrics["mrr"]
    out[f"{prefix}/r_precision"] = metrics["r_precision"]

    return out
