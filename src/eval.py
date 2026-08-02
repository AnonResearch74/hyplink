#!/usr/bin/env python3
"""
eval.py — Standalone evaluation for trained Hypencoder checkpoints.

This script is intentionally READ-ONLY with respect to model directories.
It loads a checkpoint, runs evaluation, and writes results to outputs/results/.
It will NEVER modify or overwrite anything inside the model directory.

Handles all three granularity levels:

    abstract  Query = full document abstract  (~35 gold entities per doc)
    sentence  Query = sentence text           (~3 gold entities per sentence)
    mention   Query = [START] mention [END]   (always sentence-aggregated)

Run examples
------------
# Evaluate best abstract checkpoint on test set
python -u eval.py \\
  --level abstract \\
  --model_dir  outputs/models/hypencoder_abstract_syn_v1 \\
  --eval_path  data/processed/abstract/test.jsonl \\
  --entity_path data/processed/entities/canonical_synonyms.jsonl \\
  --output_dir outputs \\
  --experiment_name hypencoder_abstract_syn_v1_test

# Evaluate mention-level checkpoint (sentence-aggregated automatically)
python -u eval.py \\
  --level mention \\
  --model_dir  outputs/models/hypencoder_mention_syn_v1 \\
  --eval_path  data/processed/mention/test.jsonl \\
  --entity_path data/processed/entities/canonical_synonyms.jsonl \\
  --output_dir outputs \\
  --experiment_name hypencoder_mention_syn_v1_test

# Quick smoke-test on 200 examples
python -u eval.py \\
  --level sentence \\
  --model_dir  outputs/models/hypencoder_sentence_v1 \\
  --eval_path  data/processed/sentence/dev.jsonl \\
  --entity_path data/processed/entities/canonical.jsonl \\
  --output_dir outputs \\
  --experiment_name hypencoder_sentence_v1_smoke \\
  --max_eval 200
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from hypencoder_cb.modeling.hypencoder import HypencoderDualEncoder

from metrics import (
    make_sums, update_sums, finalise,
    breakdown_by_type, print_metric_block, print_type_breakdown,
    print_definitions, metrics_to_wandb_dict,
    r_precision, reciprocal_rank, hit_at_k, recall_at_k,
)

# ============================================================
# CLI
# ============================================================
parser = argparse.ArgumentParser(description="Evaluate a trained Hypencoder checkpoint.")

parser.add_argument("--level",            required=True, choices=["abstract", "sentence", "mention"])
parser.add_argument("--model_dir",        required=True,
                    help="Path to a saved checkpoint (the directory saved by model.save_pretrained).")
parser.add_argument("--eval_path",        required=True,
                    help="JSONL file to evaluate on (dev or test).")
parser.add_argument("--entity_path",      required=True,
                    help="Entity JSONL file (canonical.jsonl or canonical_synonyms.jsonl).")
parser.add_argument("--output_dir",       required=True,
                    help="Root output directory. Results go to <output_dir>/results/.")
parser.add_argument("--experiment_name",  required=True,
                    help="Unique name for this eval run. Results saved as <experiment_name>.json.")

parser.add_argument("--query_max_length",   type=int, default=None,
                    help="Defaults to 512 for abstract, 128 for sentence/mention.")
parser.add_argument("--passage_max_length", type=int, default=256)

parser.add_argument("--qual_n",           type=int, default=5,
                    help="Number of qualitative examples to include in results.")
parser.add_argument("--qual_top_n",       type=int, default=20,
                    help="Number of top predictions to show per qualitative example.")

parser.add_argument("--no_type_breakdown", action="store_true",
                    help="Skip the semantic type breakdown (faster).")
parser.add_argument("--split_label",      default=None,
                    help="Optional label for results (e.g. 'dev', 'test'). Stored in results JSON.")

parser.add_argument("--no_wandb",         action="store_true")
parser.add_argument("--wandb_project",    default="medmentions-el")
parser.add_argument("--wandb_entity",     default="YOUR_WANDB_ENTITY")
parser.add_argument("--wandb_run_name",   default=None,
                    help="Defaults to experiment_name.")

parser.add_argument("--max_eval", type=int, default=None,
                    help="Evaluate only the first N records (smoke-test).")
parser.add_argument("--encode_batch_size", type=int, default=128,
                    help="Batch size for encoding entities. Reduce if OOM.")

args = parser.parse_args()

# ============================================================
# Derived config
# ============================================================
LEVEL      = args.level
MODEL_DIR  = Path(args.model_dir)
EVAL_PATH  = Path(args.eval_path)
ENTITY_PATH = Path(args.entity_path)
EXP_NAME   = args.experiment_name

QUERY_MAX_LENGTH   = args.query_max_length or (512 if LEVEL == "abstract" else 128)
PASSAGE_MAX_LENGTH = args.passage_max_length

TOP_KS   = [1, 5, 10, 20, 50, 100]
QUAL_N   = args.qual_n
QUAL_TOP_N = args.qual_top_n
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
USE_TQDM = True

OUT_BASE     = Path(args.output_dir)
RESULTS_PATH = OUT_BASE / "results" / f"{EXP_NAME}.json"
LOG_DIR      = OUT_BASE / "logs"    / EXP_NAME
LOG_TXT      = LOG_DIR  / "eval.txt"

# Guard: refuse to write into the model directory
assert not str(RESULTS_PATH).startswith(str(MODEL_DIR)), \
    f"[SAFETY] Results path {RESULTS_PATH} would be inside model dir {MODEL_DIR}. Aborting."


# ============================================================
# Utilities
# ============================================================
def load_jsonl(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ============================================================
# Tee (stdout → terminal + log file)
# ============================================================
class Tee:
    def __init__(self, *files): self.files = files
    def write(self, d):
        for f in self.files: f.write(d); f.flush()
    def flush(self):
        for f in self.files: f.flush()


# ============================================================
# Sentence grouping  (mention level only)
# ============================================================
def group_mentions_by_sentence(mention_records: List[Dict]) -> List[Dict]:
    groups: Dict[str, Dict] = {}
    for rec in mention_records:
        sid = rec["sentence_id"]
        if sid not in groups:
            groups[sid] = {
                "doc_id": rec["doc_id"], "sentence_id": sid,
                "text": rec["text"],
                "gold_cuis": [], "type_map": {}, "mentions": [],
                "_seen": set(),
            }
        g = groups[sid]
        if rec["gold_cui"] not in g["_seen"]:
            g["gold_cuis"].append(rec["gold_cui"])
            g["_seen"].add(rec["gold_cui"])
        g["type_map"][rec["gold_cui"]] = [rec["semantic_type"]]
        g["mentions"].append(rec)

    result = []
    for g in groups.values():
        del g["_seen"]
        result.append(g)
    return result


# ============================================================
# Encoding
# ============================================================
def encode_entities(
    passage_encoder,
    tokenizer,
    entity_texts: List[str],
    batch_size: int = 128,
) -> torch.Tensor:
    all_embs = []
    for start in tqdm(range(0, len(entity_texts), batch_size),
                      desc="  Encoding entities", disable=not USE_TQDM,
                      dynamic_ncols=True, file=sys.stderr):
        batch  = entity_texts[start: start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=PASSAGE_MAX_LENGTH)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            emb = passage_encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            ).representation
        all_embs.append(emb.cpu())
    return torch.cat(all_embs, dim=0)


def score_query(model, tokenizer, query_text: str, entity_embeddings: torch.Tensor) -> torch.Tensor:
    """Score one query against all entities. Returns CPU tensor [n_entities]."""
    inputs = tokenizer([query_text], return_tensors="pt", padding=True,
                       truncation=True, max_length=QUERY_MAX_LENGTH)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        q_net  = model.query_encoder(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        ).representation
        outs=[]
        for st in range(0, entity_embeddings.shape[0], 50000):
            ch = entity_embeddings[st:st+50000].to(DEVICE)
            outs.append(q_net(ch.unsqueeze(1)).squeeze(-1).squeeze(-1).cpu())
        scores = torch.cat(outs)
    return scores


# ============================================================
# Evaluation — abstract / sentence
# ============================================================
def evaluate_standard(
    model, tokenizer,
    records: List[Dict],
    entity_cuis: List[str],
    entity_texts: List[str],
    entity_embs: torch.Tensor,
) -> Tuple[Dict, List[Dict], List[float], List[float]]:
    model.eval()
    sums = make_sums(TOP_KS)
    qual_examples = []
    gold_scores: List[float] = []
    top1_scores: List[float] = []

    for record in tqdm(records, desc=f"  Evaluating [{LEVEL}]",
                       disable=not USE_TQDM, dynamic_ncols=True, file=sys.stderr):
        gold_cuis  = set(record["gold_cuis"])
        scores     = score_query(model, tokenizer, record["text"], entity_embs)
        ranked_idx = torch.argsort(scores, descending=True).tolist()
        ranked_cuis = [entity_cuis[i] for i in ranked_idx]
        update_sums(sums, ranked_cuis, gold_cuis, TOP_KS)

        for i, c in enumerate(entity_cuis):
            if c in gold_cuis: gold_scores.append(scores[i].item())
        top1_scores.append(scores[ranked_idx[0]].item())

        if len(qual_examples) < QUAL_N:
            qual_examples.append(_qual_standard(
                record, ranked_idx, scores, entity_cuis, entity_texts, gold_cuis))

    return finalise(sums), qual_examples, gold_scores, top1_scores


# ============================================================
# Evaluation — mention (sentence-aggregated)
# ============================================================
def evaluate_mention_aggregated(
    model, tokenizer,
    sentence_groups: List[Dict],
    entity_cuis: List[str],
    entity_texts: List[str],
    entity_embs: torch.Tensor,
) -> Tuple[Dict, List[Dict], float]:
    model.eval()
    sums = make_sums(TOP_KS)
    qual_examples = []
    mention_hits = mention_total = 0

    for sent_idx, sent in tqdm(
        enumerate(sentence_groups), total=len(sentence_groups),
        desc="  Evaluating [mention → sentence-aggregated]",
        disable=not USE_TQDM, dynamic_ncols=True, file=sys.stderr,
    ):
        gold_cuis = set(sent["gold_cuis"])
        agg       = torch.full((len(entity_cuis),), float("-inf"))
        m_scores  = []

        for mention in sent["mentions"]:
            s_m = score_query(model, tokenizer, mention["marked_text"], entity_embs)
            agg = torch.maximum(agg, s_m)
            m_scores.append(s_m)
            if entity_cuis[int(s_m.argmax())] == mention["gold_cui"]:
                mention_hits += 1
            mention_total += 1

        ranked_idx  = torch.argsort(agg, descending=True).tolist()
        ranked_cuis = [entity_cuis[i] for i in ranked_idx]
        update_sums(sums, ranked_cuis, gold_cuis, TOP_KS)

        if len(qual_examples) < QUAL_N:
            qual_examples.append(_qual_mention(
                sent, sent_idx, ranked_idx, agg, m_scores,
                entity_cuis, entity_texts, gold_cuis))

    mention_acc = mention_hits / mention_total if mention_total > 0 else 0.0
    print(f"\n  Per-mention accuracy: {mention_acc:.4f}  ({mention_hits:,}/{mention_total:,})  [reference]")
    return finalise(sums), qual_examples, mention_acc


# ============================================================
# Qualitative helpers
# ============================================================
def _qual_standard(record, ranked_idx, scores, entity_cuis, entity_texts, gold_cuis):
    rc = [entity_cuis[i] for i in ranked_idx]
    return {
        "id":    record.get("sentence_id", record.get("doc_id", "")),
        "query": record["text"][:300],
        "gold_cuis": sorted(gold_cuis),
        "top_predictions": [
            {
                "rank":    rk,
                "cui":     entity_cuis[i],
                "text":    entity_texts[i],
                "score":   round(float(scores[i].item()), 4),
                "is_gold": entity_cuis[i] in gold_cuis,
            }
            for rk, i in enumerate(ranked_idx[:QUAL_TOP_N], 1)
        ],
        "r_precision":   r_precision(rc, gold_cuis),
        "mrr":           reciprocal_rank(rc, gold_cuis),
        "hit_at_1":      hit_at_k(rc, gold_cuis, 1),
        "recall_at_10":  recall_at_k(rc, gold_cuis, 10),
    }


def _qual_mention(sent, sent_idx, ranked_idx, agg, m_scores, entity_cuis, entity_texts, gold_cuis):
    rc = [entity_cuis[i] for i in ranked_idx]
    top_preds = []
    for rk, idx in enumerate(ranked_idx[:QUAL_TOP_N], 1):
        best = float(agg[idx].item())
        via  = next(
            (sent["mentions"][mi]["mention_text"]
             for mi, sc in enumerate(m_scores) if abs(sc[idx].item() - best) < 1e-4),
            "—",
        )
        top_preds.append({
            "rank":    rk,
            "cui":     entity_cuis[idx],
            "text":    entity_texts[idx],
            "score":   round(best, 4),
            "is_gold": entity_cuis[idx] in gold_cuis,
            "via":     via,
        })
    return {
        "sentence_id":  sent["sentence_id"],
        "sentence_idx": sent_idx,
        "text":         sent["text"][:300],
        "mentions":     [{"text": m["mention_text"], "gold": m["gold_cui"]}
                         for m in sent["mentions"]],
        "gold_cuis":    sorted(gold_cuis),
        "top_predictions": top_preds,
        "r_precision":  r_precision(rc, gold_cuis),
        "mrr":          reciprocal_rank(rc, gold_cuis),
        "hit_at_1":     hit_at_k(rc, gold_cuis, 1),
        "recall_at_10": recall_at_k(rc, gold_cuis, 10),
    }


def print_qualitative(examples: List[Dict]) -> None:
    print(f"\n{'='*80}\nQUALITATIVE EXAMPLES  (top-{QUAL_TOP_N})\n{'='*80}")
    for ex in examples:
        if "mentions" in ex:
            print(f"\n  sentence_id: {ex['sentence_id']}  (idx {ex['sentence_idx']})")
            print(f"  text:        {ex['text'][:200]}")
            print(f"  mentions:    "
                  + ", ".join(f"[{m['text']}]→{m['gold']}" for m in ex["mentions"]))
        else:
            print(f"\n  id:    {ex['id']}\n  query: {ex['query'][:200]}")
        print(f"  gold:  {ex['gold_cuis']}")
        print(f"  Hit@1={ex['hit_at_1']:.3f}  Recall@10={ex['recall_at_10']:.3f}  "
              f"R-Prec={ex['r_precision']:.3f}  MRR={ex['mrr']:.3f}")
        print(f"  Top-{QUAL_TOP_N}:")
        for p in ex["top_predictions"]:
            via  = f"  [via: {p['via']:<20}]" if "via" in p else ""
            mark = " <-- GOLD" if p["is_gold"] else ""
            print(f"    {p['rank']:>3}.{via}  score={p['score']:>7.3f}  {p['text'][:55]}{mark}")
        print("-" * 80)


def _print_diagnostics(gold_scores: List[float], top1_scores: List[float]) -> None:
    if not gold_scores or not top1_scores: return
    print(f"\n  Score diagnostics:")
    print(f"    Mean gold:  {statistics.mean(gold_scores):.4f}")
    print(f"    Mean top-1: {statistics.mean(top1_scores):.4f}")
    gap = statistics.mean(top1_scores) - statistics.mean(gold_scores)
    print(f"    Gap:        {gap:.4f}  (smaller = golds ranked higher)")


# ============================================================
# Type breakdown
# ============================================================
def run_type_breakdown(
    model, tokenizer,
    eval_target,
    entity_cuis: List[str],
    entity_texts: List[str],
    entity_embs: torch.Tensor,
) -> Dict:
    model.eval()
    egs = []
    if LEVEL == "mention":
        for sent in tqdm(eval_target, desc="  Type breakdown [mention]",
                         disable=not USE_TQDM, dynamic_ncols=True, file=sys.stderr):
            agg = torch.full((len(entity_cuis),), float("-inf"))
            for m in sent["mentions"]:
                s = score_query(model, tokenizer, m["marked_text"], entity_embs)
                agg = torch.maximum(agg, s)
            rc = [entity_cuis[i] for i in torch.argsort(agg, descending=True).tolist()]
            egs.append({"predicted": rc, "gold": set(sent["gold_cuis"]),
                        "type_map": sent["type_map"]})
    else:
        for rec in tqdm(eval_target, desc=f"  Type breakdown [{LEVEL}]",
                        disable=not USE_TQDM, dynamic_ncols=True, file=sys.stderr):
            scores = score_query(model, tokenizer, rec["text"], entity_embs)
            rc     = [entity_cuis[i] for i in torch.argsort(scores, descending=True).tolist()]
            egs.append({"predicted": rc, "gold": set(rec["gold_cuis"]),
                        "type_map": rec.get("type_map", {})})

    type_metrics = breakdown_by_type(egs, TOP_KS)
    print_type_breakdown(type_metrics, TOP_KS)
    return type_metrics


# ============================================================
# Main
# ============================================================
def main() -> None:
    # Create output dirs — never touch MODEL_DIR
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_file = open(LOG_TXT, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    # wandb
    USE_WANDB = not args.no_wandb
    if USE_WANDB:
        try:
            import wandb
            run_name = args.wandb_run_name or EXP_NAME
            wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=run_name, config={
                "level": LEVEL, "model_dir": str(MODEL_DIR),
                "eval_path": str(EVAL_PATH), "entity_path": str(ENTITY_PATH),
                "split_label": args.split_label or "?",
                "query_max_length": QUERY_MAX_LENGTH,
                "passage_max_length": PASSAGE_MAX_LENGTH,
            })
        except Exception as e:
            print(f"[WARNING] wandb init failed: {e}. Continuing without wandb.")
            USE_WANDB = False

    # Metric definitions — printed once at very top
    print_definitions()
    print("=" * 80)
    split_tag = f"  [{args.split_label.upper()}]" if args.split_label else ""
    print(f"HYPENCODER EVALUATION{split_tag}  |  level={LEVEL.upper()}  |  {EXP_NAME}")
    print("=" * 80)
    print(f"  Device:              {DEVICE}")
    print(f"  Level:               {LEVEL}")
    eval_mode = "sentence-aggregated (max score)" if LEVEL == "mention" else "standard multi-gold"
    print(f"  Eval mode:           {eval_mode}")
    print(f"  Model dir:           {MODEL_DIR}")
    print(f"  Eval file:           {EVAL_PATH.name}")
    print(f"  Entity file:         {ENTITY_PATH.name}")
    print(f"  Query / passage len: {QUERY_MAX_LENGTH} / {PASSAGE_MAX_LENGTH}")
    print(f"  Results → :          {RESULTS_PATH}")
    print(f"  Log → :              {LOG_TXT}")
    print(f"  wandb:               {'on (' + args.wandb_project + ')' if USE_WANDB else 'off'}")
    print(f"  [SAFETY] Model dir is READ-ONLY — nothing inside it will be modified.")

    # ---- Load data ----
    print("\nLoading data...")
    eval_records   = load_jsonl(EVAL_PATH)
    entity_records = load_jsonl(ENTITY_PATH)

    if args.max_eval:
        eval_records = eval_records[:args.max_eval]
        print(f"  [smoke-test] Capped to {len(eval_records):,} records.")

    entity_text_by_cui = {r["cui"]: r["text"] for r in entity_records}
    entity_cuis  = [r["cui"]  for r in entity_records]
    entity_texts = [r["text"] for r in entity_records]
    print(f"  Eval records: {len(eval_records):,}   Entities: {len(entity_records):,}")

    if LEVEL == "mention":
        print("\nGrouping mentions into sentences...")
        sentence_groups = group_mentions_by_sentence(eval_records)
        mpg = [len(g["mentions"])  for g in sentence_groups]
        gpg = [len(g["gold_cuis"]) for g in sentence_groups]
        print(f"  Sentences: {len(sentence_groups):,}   "
              f"Avg mentions/sent: {sum(mpg)/len(mpg):.2f}   "
              f"Avg gold/sent: {sum(gpg)/len(gpg):.2f}")
        eval_target = sentence_groups
    else:
        eval_target = eval_records
        avg_gold = sum(len(r["gold_cuis"]) for r in eval_records) / len(eval_records)
        print(f"  Avg gold CUIs/record: {avg_gold:.2f}")

    # ---- Load model (read-only; from_pretrained never writes) ----
    print(f"\nLoading checkpoint from {MODEL_DIR} ...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model     = HypencoderDualEncoder.from_pretrained(str(MODEL_DIR))
    model.to(DEVICE)
    model.eval()
    print(f"  Loaded.  shared_encoder={model.config.shared_encoder}")

    # ---- Encode entities ----
    print("\nEncoding entity index...")
    entity_embs = encode_entities(model.passage_encoder, tokenizer, entity_texts,
                                   batch_size=args.encode_batch_size)

    # ---- Evaluate ----
    print("\nRunning evaluation...")
    mention_acc     = None
    gold_scores_ref = []
    top1_scores_ref = []

    if LEVEL == "mention":
        metrics, qual_examples, mention_acc = evaluate_mention_aggregated(
            model, tokenizer, eval_target, entity_cuis, entity_texts, entity_embs)
    else:
        metrics, qual_examples, gold_scores_ref, top1_scores_ref = evaluate_standard(
            model, tokenizer, eval_target, entity_cuis, entity_texts, entity_embs)
        _print_diagnostics(gold_scores_ref, top1_scores_ref)

    # ---- Print metrics ----
    title = (f"EVALUATION RESULTS — {LEVEL.upper()}"
             + (f" [{args.split_label.upper()}]" if args.split_label else "")
             + (" → sentence-aggregated" if LEVEL == "mention" else ""))
    print_metric_block(metrics, TOP_KS, title=title)
    if mention_acc is not None:
        print(f"\n  Per-mention accuracy: {mention_acc:.4f}  [reference only, not sentence-level]")

    # ---- Qualitative examples ----
    print_qualitative(qual_examples)

    # ---- Type breakdown ----
    type_metrics = {}
    if not args.no_type_breakdown:
        print("\nRunning semantic type breakdown...")
        type_metrics = run_type_breakdown(
            model, tokenizer, eval_target, entity_cuis, entity_texts, entity_embs)

    # ---- wandb ----
    if USE_WANDB:
        import wandb
        prefix = f"eval/{args.split_label}" if args.split_label else "eval"
        log_dict = {
            **metrics_to_wandb_dict(metrics, TOP_KS, prefix=prefix),
        }
        if mention_acc is not None:
            log_dict[f"{prefix}/mention_accuracy"] = mention_acc
        wandb.log(log_dict)

        if type_metrics:
            k1   = TOP_KS[0]
            k10  = 10 if 10 in TOP_KS else TOP_KS[-1]
            cols = ["sem_type", "n", "r_precision", "mrr",
                    f"hit@{k1}", f"recall@{k10}", f"ndcg@{k10}"]
            table = wandb.Table(columns=cols)
            for t, m in type_metrics.items():
                table.add_data(t, m["n"], m["r_precision"], m["mrr"],
                               m["hit"].get(f"Hit@{k1}", 0),
                               m["recall"].get(f"Recall@{k10}", 0),
                               m["ndcg"].get(f"NDCG@{k10}", 0))
            wandb.log({f"{prefix}/type_breakdown": table})

        wandb.run.summary.update({
            "r_precision":   metrics["r_precision"],
            "mrr":           metrics["mrr"],
            "hit@1":         metrics["hit"].get("Hit@1", 0),
            "recall@10":     metrics["recall"].get("Recall@10", 0),
        })
        wandb.finish()

    # ---- Save results JSON ----
    output = {
        "experiment_name":    EXP_NAME,
        "level":              LEVEL,
        "split_label":        args.split_label,
        "model_dir":          str(MODEL_DIR),
        "eval_path":          str(EVAL_PATH),
        "entity_path":        str(ENTITY_PATH),
        "n_eval_records":     len(eval_records),
        "n_entities":         len(entity_records),
        "query_max_length":   QUERY_MAX_LENGTH,
        "passage_max_length": PASSAGE_MAX_LENGTH,
        "metrics":            metrics,
        "mention_accuracy":   mention_acc,
        "type_breakdown":     type_metrics,
        "qual_examples":      qual_examples,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults → {RESULTS_PATH}")
    print(f"Log     → {LOG_TXT}")
    log_file.close()


if __name__ == "__main__":
    main()
