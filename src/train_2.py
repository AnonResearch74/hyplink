#!/usr/bin/env python3
"""
train.py — Unified Hypencoder fine-tuning for MedMentions entity linking.

Handles all three granularity levels with a single --level flag:

    abstract  Query = full document abstract  (~35 gold entities per doc)
    sentence  Query = sentence text           (~3 gold entities per sentence)
    mention   Query = [START] mention [END]   (1 gold CUI, evaluated sentence-aggregated)

For mention level, evaluation always uses sentence-level aggregation:
  - Mentions in the same sentence are grouped
  - One inference pass per mention, scores max-aggregated per entity
  - Evaluated against the union of gold CUIs for the sentence
  This ensures checkpoint selection is based on the actual task (sentence coverage),
  not per-mention accuracy.

Run examples
------------
# Abstract level with synonyms
python -u train.py \\
  --level abstract \\
  --train_path  data/processed/abstract/train.jsonl \\
  --dev_path    data/processed/abstract/dev.jsonl \\
  --entity_path data/processed/entities/canonical_synonyms.jsonl \\
  --output_dir  outputs \\
  --experiment_name hypencoder_abstract_syn_v1

# Sentence level
python -u train.py \\
  --level sentence \\
  --train_path  data/processed/sentence/train.jsonl \\
  --dev_path    data/processed/sentence/dev.jsonl \\
  --entity_path data/processed/entities/canonical.jsonl \\
  --output_dir  outputs \\
  --experiment_name hypencoder_sentence_v1

# Mention level (always sentence-aggregated eval)
python -u train.py \\
  --level mention \\
  --train_path  data/processed/mention/train.jsonl \\
  --dev_path    data/processed/mention/dev.jsonl \\
  --entity_path data/processed/entities/canonical_synonyms.jsonl \\
  --output_dir  outputs \\
  --experiment_name hypencoder_mention_syn_v1
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from hypencoder_cb.modeling.hypencoder import (
    HypencoderDualEncoder,
    HypencoderDualEncoderConfig,
)

from metrics import (
    make_sums, update_sums, finalise,
    breakdown_by_type, print_metric_block, print_type_breakdown,
    print_definitions, metrics_to_wandb_dict,
    r_precision, reciprocal_rank, hit_at_k, recall_at_k,
)

# ============================================================
# CLI
# ============================================================
parser = argparse.ArgumentParser(description="Train Hypencoder on MedMentions EL.")

parser.add_argument("--level",           required=True, choices=["abstract", "sentence", "mention"])
parser.add_argument("--train_path",      required=True)
parser.add_argument("--dev_path",        required=True)
parser.add_argument("--entity_path",     required=True)
parser.add_argument("--output_dir",      required=True)
parser.add_argument("--experiment_name", required=True)

parser.add_argument("--epochs",             type=int,   default=25)
parser.add_argument("--batch_size",         type=int,   default=8)
parser.add_argument("--accumulation_steps", type=int,   default=4)
parser.add_argument("--lr",                 type=float, default=8e-6)
parser.add_argument("--warmup_ratio",       type=float, default=0.1)
parser.add_argument("--max_grad_norm",      type=float, default=1.0)
parser.add_argument("--num_negatives",      type=int,   default=15)
parser.add_argument("--seed",               type=int,   default=42)

parser.add_argument("--model_name",         default="jfkback/hypencoder.6_layer")
parser.add_argument("--query_max_length",   type=int, default=None,
                    help="Defaults to 512 for abstract, 128 for sentence/mention.")
parser.add_argument("--passage_max_length", type=int, default=256)

parser.add_argument("--selection_metric", default="r_precision",
                    choices=["r_precision", "mrr", "recall@10", "hit@1"])
parser.add_argument("--qual_n",     type=int, default=3)
parser.add_argument("--qual_top_n", type=int, default=20)
parser.add_argument("--type_breakdown_interval", type=int, default=1,
                    help="Run type breakdown every N epochs (default=1=every epoch, 0=final only).")

parser.add_argument("--no_bf16",       action="store_true",
                    help="Disable BF16 mixed precision (default: BF16 enabled).")

parser.add_argument("--no_wandb",      action="store_true")
parser.add_argument("--wandb_project", default="medmentions-el")
parser.add_argument("--wandb_entity",  default="YOUR_WANDB_ENTITY")

parser.add_argument("--max_train", type=int, default=None)
parser.add_argument("--max_dev",   type=int, default=None)

args = parser.parse_args()

# ============================================================
# Derived config
# ============================================================
LEVEL      = args.level
MODEL_NAME = args.model_name

QUERY_MAX_LENGTH   = args.query_max_length or (512 if LEVEL == "abstract" else 128)
PASSAGE_MAX_LENGTH = args.passage_max_length

BATCH_SIZE         = args.batch_size
ACCUMULATION_STEPS = args.accumulation_steps
EPOCHS             = args.epochs
LR                 = args.lr
WARMUP_RATIO       = args.warmup_ratio
MAX_GRAD_NORM      = args.max_grad_norm
NUM_NEGATIVES      = args.num_negatives
SEED               = args.seed
TOP_KS             = [1, 5, 10, 20, 50, 100]
SELECTION_METRIC        = args.selection_metric
QUAL_N                  = args.qual_n
QUAL_TOP_N              = args.qual_top_n
TYPE_BREAKDOWN_INTERVAL = args.type_breakdown_interval

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = (not args.no_bf16) and (DEVICE == "cuda") and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else None
USE_TQDM = True

OUT_BASE     = Path(args.output_dir)
MODEL_DIR    = OUT_BASE / "models"  / args.experiment_name
LOG_DIR      = OUT_BASE / "logs"    / args.experiment_name
RESULTS_PATH = OUT_BASE / "results" / f"{args.experiment_name}.json"

TRAIN_PATH  = Path(args.train_path)
DEV_PATH    = Path(args.dev_path)
ENTITY_PATH = Path(args.entity_path)
EXP_NAME    = args.experiment_name


# ============================================================
# Utilities
# ============================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def get_selection_score(metrics: Dict) -> float:
    if SELECTION_METRIC == "r_precision": return metrics["r_precision"]
    if SELECTION_METRIC == "mrr":         return metrics["mrr"]
    if SELECTION_METRIC == "recall@10":   return metrics["recall"].get("Recall@10", 0.0)
    if SELECTION_METRIC == "hit@1":       return metrics["hit"].get("Hit@1", 0.0)
    return metrics["r_precision"]


# ============================================================
# Dataset
# ============================================================
class ELTrainDataset(Dataset):
    """
    Unified pairwise training dataset for all three levels.

    Abstract / sentence : one example per (record, gold_cui) pair.
                          Query = record["text"].
    Mention             : one example per mention record.
                          Query = record["marked_text"].
    Negatives exclude the full gold set of the record.
    """
    def __init__(self, records, entity_text_by_cui, all_entity_cuis, level, num_negatives):
        self.entity_text_by_cui = entity_text_by_cui
        self.all_entity_cuis    = all_entity_cuis
        self.num_negatives      = num_negatives
        self.examples: List[Dict] = []
        skipped = 0

        for record in records:
            if level == "mention":
                pos = record["gold_cui"]
                if pos not in entity_text_by_cui:
                    skipped += 1; continue
                self.examples.append({
                    "query": record["marked_text"], "positive_cui": pos, "gold_set": {pos},
                })
            else:
                gold_set = set(record["gold_cuis"])
                for pos in record["gold_cuis"]:
                    if pos not in entity_text_by_cui:
                        skipped += 1; continue
                    self.examples.append({
                        "query": record["text"], "positive_cui": pos, "gold_set": gold_set,
                    })

        if not self.examples:
            raise ValueError(f"No training examples for level='{level}'.")
        print(f"  Training examples: {len(self.examples):,}  (skipped {skipped:,} missing CUIs)")

    def __len__(self): return len(self.examples)

    def __getitem__(self, idx):
        ex  = self.examples[idx]
        pos = ex["positive_cui"]
        neg_pool   = [c for c in self.all_entity_cuis if c not in ex["gold_set"]]
        neg_cuis   = random.sample(neg_pool, k=self.num_negatives)
        return {
            "query_text":     ex["query"],
            "positive_text":  self.entity_text_by_cui[pos],
            "negative_texts": [self.entity_text_by_cui[c] for c in neg_cuis],
        }


class ELCollator:
    def __init__(self, tokenizer): self.tokenizer = tokenizer

    def __call__(self, batch):
        q_texts = [x["query_text"] for x in batch]
        p_texts = []
        for x in batch:
            p_texts.append(x["positive_text"])
            p_texts.extend(x["negative_texts"])
        q = self.tokenizer(q_texts, return_tensors="pt", padding=True,
                           truncation=True, max_length=QUERY_MAX_LENGTH)
        p = self.tokenizer(p_texts, return_tensors="pt", padding=True,
                           truncation=True, max_length=PASSAGE_MAX_LENGTH)
        return {
            "query_input_ids":        q["input_ids"],
            "query_attention_mask":   q["attention_mask"],
            "passage_input_ids":      p["input_ids"],
            "passage_attention_mask": p["attention_mask"],
        }


# ============================================================
# Model helpers
# ============================================================
def build_model():
    config = HypencoderDualEncoderConfig.from_pretrained(MODEL_NAME)
    config.loss_type   = ["cross_entropy"]
    config.loss_kwargs = [{"use_in_batch_negatives": False, "only_use_first_item": False}]
    model = HypencoderDualEncoder.from_pretrained(MODEL_NAME, config=config, low_cpu_mem_usage=False)
    model.to(DEVICE)
    print(f"  shared_encoder: {model.config.shared_encoder}")
    return model


# def encode_entities(passage_encoder, tokenizer, entity_texts, batch_size=128):
#     all_embs = []
#     for start in tqdm(range(0, len(entity_texts), batch_size),
#                       desc="  Encoding entities", disable=not USE_TQDM,
#                       dynamic_ncols=True, file=sys.stderr):
#         batch  = entity_texts[start: start + batch_size]
#         inputs = tokenizer(batch, return_tensors="pt", padding=True,
#                            truncation=True, max_length=PASSAGE_MAX_LENGTH)
#         inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
#         with torch.no_grad():
#             emb = passage_encoder(input_ids=inputs["input_ids"],
#                                   attention_mask=inputs["attention_mask"]).representation
#         all_embs.append(emb)
#     return torch.cat(all_embs, dim=0)
def encode_entities(passage_encoder, tokenizer, entity_texts, batch_size=64):
    torch.cuda.empty_cache()
    all_embs = []
    for start in tqdm(range(0, len(entity_texts), batch_size),
                      desc="  Encoding entities", disable=not USE_TQDM,
                      dynamic_ncols=True, file=sys.stderr):
        batch  = entity_texts[start: start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=PASSAGE_MAX_LENGTH)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None):
                emb = passage_encoder(input_ids=inputs["input_ids"],
                                      attention_mask=inputs["attention_mask"]).representation
        all_embs.append(emb.cpu())   # ← move to CPU immediately, don't accumulate on GPU
    return torch.cat(all_embs, dim=0)

# def score_query(model, tokenizer, query_text, entity_embeddings):
#     """Score one query against all entities. Returns CPU tensor [n_entities]."""
#     inputs = tokenizer([query_text], return_tensors="pt", padding=True,
#                        truncation=True, max_length=QUERY_MAX_LENGTH)
#     inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
#     with torch.no_grad():
#         q_net  = model.query_encoder(input_ids=inputs["input_ids"],
#                                      attention_mask=inputs["attention_mask"]).representation
#         scores = q_net(entity_embeddings.unsqueeze(1)).squeeze(-1).squeeze(-1)
#     return scores.cpu()
def score_query(model, tokenizer, query_text, entity_embeddings, chunk_size=50000):
    """Score one query against all entities. Returns CPU tensor [n_entities]."""
    inputs = tokenizer([query_text], return_tensors="pt", padding=True,
                       truncation=True, max_length=QUERY_MAX_LENGTH)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None):
            q_net  = model.query_encoder(input_ids=inputs["input_ids"],
                                         attention_mask=inputs["attention_mask"]).representation
            all_scores = []
            for start in range(0, entity_embeddings.shape[0], chunk_size):
                chunk = entity_embeddings[start : start + chunk_size].to(DEVICE)
                chunk_scores = q_net(chunk.unsqueeze(1)).squeeze(-1).squeeze(-1)
                all_scores.append(chunk_scores.cpu())
            scores = torch.cat(all_scores, dim=0)
    return scores

# ============================================================
# Sentence grouping (mention level only)
# ============================================================
def group_mentions_by_sentence(mention_records):
    groups: Dict[str, Dict] = {}
    for rec in mention_records:
        sid = rec["sentence_id"]
        if sid not in groups:
            groups[sid] = {
                "doc_id": rec["doc_id"], "sentence_id": sid, "text": rec["text"],
                "gold_cuis": [], "type_map": {}, "mentions": [], "_seen": set(),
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
# Training
# ============================================================
def train_one_epoch(model, loader, optimizer, scheduler, epoch_num, total_epochs):
    model.train()
    total_loss = total_gn = num_updates = 0
    optimizer.zero_grad()
    print(f"  LR this epoch: {scheduler.get_last_lr()[0]:.2e}")

    progress = tqdm(loader, desc=f"  Epoch {epoch_num}/{total_epochs} [train]",
                    disable=not USE_TQDM, dynamic_ncols=True, file=sys.stderr)

    for step, batch in enumerate(progress):
        batch   = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None):
            q_out   = model.query_encoder(input_ids=batch["query_input_ids"],
                                          attention_mask=batch["query_attention_mask"])
            p_out   = model.passage_encoder(input_ids=batch["passage_input_ids"],
                                            attention_mask=batch["passage_attention_mask"])
            sim_out = model.similarity_losses[0](query_output=q_out, passage_output=p_out, labels=None)
        (sim_out.loss / ACCUMULATION_STEPS).backward()
        total_loss += sim_out.loss.item()

        if (step + 1) % ACCUMULATION_STEPS == 0 or (step + 1) == len(loader):
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            total_gn += gn.item(); num_updates += 1
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            progress.set_postfix(loss=f"{sim_out.loss.item():.4f}",
                                  avg=f"{total_loss/(step+1):.4f}", grad=f"{gn.item():.3f}")

    avg_loss = total_loss / len(loader)
    print(f"\n  Avg train loss: {avg_loss:.4f}   Avg grad norm: {total_gn/max(num_updates,1):.4f}")
    return avg_loss


# ============================================================
# Evaluation — abstract / sentence
# ============================================================
def evaluate_standard(model, tokenizer, records, entity_cuis, entity_texts, entity_embs):
    model.eval()
    sums = make_sums(TOP_KS)
    qual_examples = []
    gold_scores, top1_scores = [], []

    for record in tqdm(records, desc=f"  Dev eval [{LEVEL}]",
                       disable=not USE_TQDM, dynamic_ncols=True, file=sys.stderr):
        gold_cuis = set(record["gold_cuis"])
        scores    = score_query(model, tokenizer, record["text"], entity_embs)
        ranked_idx  = torch.argsort(scores, descending=True).tolist()
        ranked_cuis = [entity_cuis[i] for i in ranked_idx]
        update_sums(sums, ranked_cuis, gold_cuis, TOP_KS)

        for i, c in enumerate(entity_cuis):
            if c in gold_cuis: gold_scores.append(scores[i].item())
        top1_scores.append(scores[ranked_idx[0]].item())

        if len(qual_examples) < QUAL_N:
            qual_examples.append(_qual_standard(
                record, ranked_idx, scores, entity_cuis, entity_texts, gold_cuis))

    metrics = finalise(sums)
    _print_diagnostics(gold_scores, top1_scores)
    return metrics, qual_examples


# ============================================================
# Evaluation — mention (sentence-aggregated)
# ============================================================
def evaluate_mention_aggregated(model, tokenizer, sentence_groups, entity_cuis, entity_texts, entity_embs):
    model.eval()
    sums = make_sums(TOP_KS)
    qual_examples = []
    mention_hits = mention_total = 0

    for sent_idx, sent in tqdm(enumerate(sentence_groups),
                                total=len(sentence_groups),
                                desc="  Dev eval [mention → sentence-aggregated]",
                                disable=not USE_TQDM, dynamic_ncols=True, file=sys.stderr):
        gold_cuis  = set(sent["gold_cuis"])
        agg        = torch.full((len(entity_cuis),), float("-inf"))
        m_scores   = []

        for mention in sent["mentions"]:
            s_m = score_query(model, tokenizer, mention["marked_text"], entity_embs)
            agg = torch.maximum(agg, s_m)
            m_scores.append(s_m)
            if entity_cuis[int(s_m.argmax())] == mention["gold_cui"]: mention_hits += 1
            mention_total += 1

        ranked_idx  = torch.argsort(agg, descending=True).tolist()
        ranked_cuis = [entity_cuis[i] for i in ranked_idx]
        update_sums(sums, ranked_cuis, gold_cuis, TOP_KS)

        if len(qual_examples) < QUAL_N:
            qual_examples.append(_qual_mention(
                sent, sent_idx, ranked_idx, agg, m_scores, entity_cuis, entity_texts, gold_cuis))

    metrics     = finalise(sums)
    mention_acc = mention_hits / mention_total if mention_total > 0 else 0.0
    print(f"\n  Per-mention accuracy: {mention_acc:.4f}  ({mention_hits:,}/{mention_total:,})  [reference]")
    return metrics, qual_examples, mention_acc


# ============================================================
# Qualitative helpers
# ============================================================
def _qual_standard(record, ranked_idx, scores, entity_cuis, entity_texts, gold_cuis):
    rc = [entity_cuis[i] for i in ranked_idx]
    return {
        "id": record.get("sentence_id", record.get("doc_id", "")),
        "query": record["text"][:300], "gold_cuis": sorted(gold_cuis),
        "top_predictions": [{"rank": rk, "cui": entity_cuis[i], "text": entity_texts[i],
                              "score": round(float(scores[i].item()), 4),
                              "is_gold": entity_cuis[i] in gold_cuis}
                             for rk, i in enumerate(ranked_idx[:QUAL_TOP_N], 1)],
        "r_precision": r_precision(rc, gold_cuis), "mrr": reciprocal_rank(rc, gold_cuis),
        "hit_at_1": hit_at_k(rc, gold_cuis, 1), "recall_at_10": recall_at_k(rc, gold_cuis, 10),
    }


def _qual_mention(sent, sent_idx, ranked_idx, agg, m_scores, entity_cuis, entity_texts, gold_cuis):
    rc = [entity_cuis[i] for i in ranked_idx]
    top_preds = []
    for rk, idx in enumerate(ranked_idx[:QUAL_TOP_N], 1):
        best = float(agg[idx].item())
        via  = next((sent["mentions"][mi]["mention_text"]
                     for mi, sc in enumerate(m_scores) if abs(sc[idx].item() - best) < 1e-4), "—")
        top_preds.append({"rank": rk, "cui": entity_cuis[idx], "text": entity_texts[idx],
                           "score": round(best, 4), "is_gold": entity_cuis[idx] in gold_cuis,
                           "via": via})
    return {
        "sentence_id": sent["sentence_id"], "sentence_idx": sent_idx,
        "text": sent["text"][:300],
        "mentions": [{"text": m["mention_text"], "gold": m["gold_cui"]} for m in sent["mentions"]],
        "gold_cuis": sorted(gold_cuis), "top_predictions": top_preds,
        "r_precision": r_precision(rc, gold_cuis), "mrr": reciprocal_rank(rc, gold_cuis),
        "hit_at_1": hit_at_k(rc, gold_cuis, 1), "recall_at_10": recall_at_k(rc, gold_cuis, 10),
    }


def print_qualitative(examples):
    print(f"\n{'='*80}\nQUALITATIVE EXAMPLES  (top-{QUAL_TOP_N})\n{'='*80}")
    for ex in examples:
        if "mentions" in ex:
            print(f"\n  sentence_id: {ex['sentence_id']}  (idx {ex['sentence_idx']})")
            print(f"  text:        {ex['text'][:200]}")
            print(f"  mentions:    " + ", ".join(f"[{m['text']}]→{m['gold']}" for m in ex["mentions"]))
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


def _print_diagnostics(gold_scores, top1_scores):
    if not gold_scores or not top1_scores: return
    print(f"\n  Score diagnostics:")
    print(f"    Mean gold:  {statistics.mean(gold_scores):.4f}")
    print(f"    Mean top-1: {statistics.mean(top1_scores):.4f}")
    print(f"    Gap:        {statistics.mean(top1_scores)-statistics.mean(gold_scores):.4f}"
          f"  (smaller = golds ranked higher)")


# ============================================================
# Type breakdown
# ============================================================
def run_type_breakdown(model, tokenizer, eval_target, entity_cuis, entity_texts, entity_embs):
    model.eval()
    egs = []
    if LEVEL == "mention":
        for sent in eval_target:
            agg = torch.full((len(entity_cuis),), float("-inf"))
            for m in sent["mentions"]:
                s = score_query(model, tokenizer, m["marked_text"], entity_embs)
                agg = torch.maximum(agg, s)
            rc = [entity_cuis[i] for i in torch.argsort(agg, descending=True).tolist()]
            egs.append({"predicted": rc, "gold": set(sent["gold_cuis"]), "type_map": sent["type_map"]})
    else:
        for rec in eval_target:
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
def main():
    set_seed(SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Tee stdout → terminal + log file
    log_txt  = LOG_DIR / "train.txt"
    log_file = open(log_txt, "w", encoding="utf-8")

    class Tee:
        def __init__(self, *files): self.files = files
        def write(self, d):
            for f in self.files: f.write(d); f.flush()
        def flush(self):
            for f in self.files: f.flush()

    sys.stdout = Tee(sys.__stdout__, log_file)

    # wandb
    USE_WANDB = not args.no_wandb
    if USE_WANDB:
        try:
            import wandb
            wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=EXP_NAME, config={
                "level": LEVEL, "model": MODEL_NAME, "epochs": EPOCHS,
                "batch_size": BATCH_SIZE, "accumulation_steps": ACCUMULATION_STEPS,
                "effective_batch": BATCH_SIZE * ACCUMULATION_STEPS,
                "lr": LR, "warmup_ratio": WARMUP_RATIO, "num_negatives": NUM_NEGATIVES,
                "query_max_length": QUERY_MAX_LENGTH, "passage_max_length": PASSAGE_MAX_LENGTH,
                "selection_metric": SELECTION_METRIC, "entity_path": str(ENTITY_PATH),
            })
        except Exception as e:
            print(f"[WARNING] wandb init failed: {e}. Continuing without wandb.")
            USE_WANDB = False

    # Header — definitions printed ONCE here
    print_definitions()
    print("=" * 80)
    print(f"HYPENCODER FINE-TUNING  |  level={LEVEL.upper()}  |  {EXP_NAME}")
    print("=" * 80)
    print(f"  Device:              {DEVICE}")
    print(f"  Level:               {LEVEL}")
    print(f"  Eval mode:           {'sentence-aggregated (max score)' if LEVEL == 'mention' else 'standard multi-gold'}")
    print(f"  Model:               {MODEL_NAME}")
    print(f"  Entity path:         {ENTITY_PATH.name}")
    print(f"  Selection metric:    {SELECTION_METRIC}")
    print(f"  Epochs:              {EPOCHS}")
    print(f"  Batch/accum/eff:     {BATCH_SIZE} × {ACCUMULATION_STEPS} = {BATCH_SIZE*ACCUMULATION_STEPS}")
    print(f"  LR / warmup:         {LR}  /  {WARMUP_RATIO}")
    print(f"  Num negatives:       {NUM_NEGATIVES}")
    print(f"  Query / passage len: {QUERY_MAX_LENGTH} / {PASSAGE_MAX_LENGTH}")
    print(f"  Model dir:           {MODEL_DIR}")
    print(f"  Log dir:             {LOG_DIR}")
    print(f"  Results:             {RESULTS_PATH}")
    print(f"  BF16 mixed prec.:    {'on' if USE_BF16 else 'off'}")
    print(f"  wandb:               {'on (' + args.wandb_project + ')' if USE_WANDB else 'off'}")

    # Load data
    print("\nLoading data...")
    train_records  = load_jsonl(TRAIN_PATH)
    dev_records    = load_jsonl(DEV_PATH)
    entity_records = load_jsonl(ENTITY_PATH)

    if args.max_train: train_records = train_records[:args.max_train]
    if args.max_dev:   dev_records   = dev_records[:args.max_dev]

    entity_text_by_cui = {r["cui"]: r["text"] for r in entity_records}
    all_entity_cuis    = [r["cui"]  for r in entity_records]
    entity_texts       = [r["text"] for r in entity_records]
    print(f"  Train: {len(train_records):,}   Dev: {len(dev_records):,}   Entities: {len(entity_records):,}")

    if LEVEL == "mention":
        print("\nGrouping dev mentions into sentences...")
        sentence_groups = group_mentions_by_sentence(dev_records)
        mpg = [len(g["mentions"])  for g in sentence_groups]
        gpg = [len(g["gold_cuis"]) for g in sentence_groups]
        print(f"  Sentences: {len(sentence_groups):,}   "
              f"Avg mentions/sent: {sum(mpg)/len(mpg):.2f}   "
              f"Avg gold/sent: {sum(gpg)/len(gpg):.2f}")
        eval_target = sentence_groups
    else:
        eval_target = dev_records
        avg_gold = sum(len(r["gold_cuis"]) for r in dev_records) / len(dev_records)
        print(f"  Avg gold CUIs/record: {avg_gold:.2f}")

    # Build model
    print("\nBuilding tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = build_model()

    # Dataset + DataLoader
    print("\nBuilding training dataset...")
    train_dataset = ELTrainDataset(train_records, entity_text_by_cui, all_entity_cuis,
                                   LEVEL, NUM_NEGATIVES)
    train_loader  = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=ELCollator(tokenizer), drop_last=True,
        num_workers=4, pin_memory=(DEVICE == "cuda"), persistent_workers=True,
    )

    # Optimiser + scheduler
    optimizer    = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps  = math.ceil(len(train_loader) / ACCUMULATION_STEPS) * EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    print(f"\n  Total steps: {total_steps:,}   Warmup: {warmup_steps:,}   Per epoch: {len(train_loader):,}")

    best_score = float("-inf"); best_epoch = -1
    best_metrics = best_examples = best_mention_acc = None
    epoch_history = []

    epoch_bar = tqdm(range(EPOCHS), desc="Epochs",
                     disable=not USE_TQDM, dynamic_ncols=True, file=sys.stderr)
    print("\nStarting training...\n")

    for epoch in epoch_bar:
        print("=" * 80)
        print(f"EPOCH {epoch+1}/{EPOCHS}")
        print("=" * 80)

        avg_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                                   epoch+1, EPOCHS)

        print(f"\nEncoding entities...")
        entity_embs = encode_entities(model.passage_encoder, tokenizer, entity_texts)

        print(f"\nDev evaluation...")
        mention_acc = None
        if LEVEL == "mention":
            metrics, qual_examples, mention_acc = evaluate_mention_aggregated(
                model, tokenizer, eval_target, all_entity_cuis, entity_texts, entity_embs)
        else:
            metrics, qual_examples = evaluate_standard(
                model, tokenizer, eval_target, all_entity_cuis, entity_texts, entity_embs)

        title = (f"DEV — Epoch {epoch+1}/{EPOCHS}  [{LEVEL}"
                 + (" → sentence-aggregated]" if LEVEL == "mention" else "]"))
        print_metric_block(metrics, TOP_KS, title=title)

        run_interval = TYPE_BREAKDOWN_INTERVAL if TYPE_BREAKDOWN_INTERVAL > 0 else EPOCHS
        if (epoch + 1) % run_interval == 0:
            run_type_breakdown(model, tokenizer, eval_target,
                               all_entity_cuis, entity_texts, entity_embs)

        print_qualitative(qual_examples)

        sel = get_selection_score(metrics)
        print(f"\n  Selection score ({SELECTION_METRIC}): {sel:.4f}")
        if mention_acc is not None:
            print(f"  Per-mention accuracy:               {mention_acc:.4f}  [reference]")

        if USE_WANDB:
            import wandb
            log_dict = {"epoch": epoch+1, "train/loss": avg_loss,
                        "train/lr": scheduler.get_last_lr()[0],
                        **metrics_to_wandb_dict(metrics, TOP_KS, prefix="eval"),
                        "eval/selection_score": sel}
            if mention_acc is not None: log_dict["eval/mention_accuracy"] = mention_acc
            wandb.log(log_dict, step=epoch+1)

        epoch_rec = {"epoch": epoch+1, "avg_train_loss": avg_loss,
                     "selection_score": sel, "metrics": metrics}
        if mention_acc is not None: epoch_rec["mention_accuracy"] = mention_acc
        epoch_history.append(epoch_rec)

        if sel > best_score:
            best_score = sel; best_epoch = epoch+1
            best_metrics = copy.deepcopy(metrics)
            best_examples = copy.deepcopy(qual_examples)
            best_mention_acc = mention_acc
            model.save_pretrained(str(MODEL_DIR), safe_serialization=False)
            tokenizer.save_pretrained(str(MODEL_DIR))
            print(f"\n  *** NEW BEST  epoch={best_epoch}  {SELECTION_METRIC}={best_score:.4f} ***")
            print(f"  Saved → {MODEL_DIR}")
            if USE_WANDB:
                import wandb
                wandb.run.summary.update({"best_epoch": best_epoch, "best_score": best_score,
                                          "best_r_precision": best_metrics["r_precision"],
                                          "best_mrr": best_metrics["mrr"]})
        else:
            print(f"\n  Best {SELECTION_METRIC} remains {best_score:.4f} (epoch {best_epoch}).")

        epoch_bar.set_postfix(best=f"{best_score:.4f}", ep=best_epoch)

    # Final summary
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE — BEST RESULTS")
    print("=" * 80)
    print(f"  Best epoch: {best_epoch}   {SELECTION_METRIC}={best_score:.4f}")
    if best_mention_acc is not None: print(f"  Mention acc: {best_mention_acc:.4f}  [reference]")
    print_metric_block(best_metrics, TOP_KS, title="BEST MODEL METRICS")
    print_qualitative(best_examples)

    # Type breakdown on best checkpoint (always at end)
    print("\nReloading best checkpoint for final type breakdown...")
    best_model = HypencoderDualEncoder.from_pretrained(str(MODEL_DIR))
    best_model.to(DEVICE)
    best_embs = encode_entities(best_model.passage_encoder, tokenizer, entity_texts)
    final_type_metrics = run_type_breakdown(best_model, tokenizer, eval_target,
                                            all_entity_cuis, entity_texts, best_embs)

    if USE_WANDB:
        import wandb
        k1  = TOP_KS[0]; k10 = 10 if 10 in TOP_KS else TOP_KS[-1]
        cols  = ["sem_type", "n", "r_precision", "mrr", f"hit@{k1}", f"recall@{k10}", f"ndcg@{k10}"]
        table = wandb.Table(columns=cols)
        for t, m in final_type_metrics.items():
            table.add_data(t, m["n"], m["r_precision"], m["mrr"],
                           m["hit"].get(f"Hit@{k1}", 0), m["recall"].get(f"Recall@{k10}", 0),
                           m["ndcg"].get(f"NDCG@{k10}", 0))
        wandb.log({"eval/type_breakdown": table})
        wandb.finish()

    # Save results JSON
    output = {
        "experiment_name": EXP_NAME, "level": LEVEL, "model_name": MODEL_NAME,
        "entity_path": str(ENTITY_PATH), "train_path": str(TRAIN_PATH), "dev_path": str(DEV_PATH),
        "selection_metric": SELECTION_METRIC, "epochs_requested": EPOCHS,
        "batch_size": BATCH_SIZE, "accumulation_steps": ACCUMULATION_STEPS,
        "effective_batch": BATCH_SIZE * ACCUMULATION_STEPS,
        "lr": LR, "warmup_ratio": WARMUP_RATIO, "max_grad_norm": MAX_GRAD_NORM,
        "num_negatives": NUM_NEGATIVES, "query_max_length": QUERY_MAX_LENGTH,
        "passage_max_length": PASSAGE_MAX_LENGTH, "best_epoch": best_epoch,
        "best_score": best_score, "best_metrics": best_metrics,
        "best_mention_acc": best_mention_acc, "best_examples": best_examples,
        "type_breakdown": final_type_metrics, "epoch_history": epoch_history,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults → {RESULTS_PATH}")
    print(f"Model   → {MODEL_DIR}")
    print(f"Log     → {log_txt}")
    log_file.close()


if __name__ == "__main__":
    main()
