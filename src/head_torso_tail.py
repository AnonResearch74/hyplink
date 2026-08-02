#!/usr/bin/env python3
"""
head_torso_tail.py

Independently measures model performance on Head / Torso / Tail entities
by counting entity frequency directly from the training file and evaluating
on the dev file from scratch.

Head  : entities seen 50+ times in training
Torso : entities seen 3–49 times in training
Tail  : entities seen 0–2 times in training (unseen + rare)

Run:
    python3 head_torso_tail.py \
        --checkpoint  /path/to/model \
        --eval_path   /path/to/sentence/dev.jsonl \
        --entity_path /path/to/entities/canonical_enriched.jsonl \
        --train_path  /path/to/sentence/train.jsonl \
        --gold_field  gold_cuis \
        --query_field text \
        --passage_max_length 384
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import torch
from tqdm import tqdm

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint",          required=True)
parser.add_argument("--eval_path",           required=True)
parser.add_argument("--entity_path",         required=True)
parser.add_argument("--train_path",          required=True)
parser.add_argument("--gold_field",          default="gold_cuis")
parser.add_argument("--query_field",         default="text")
parser.add_argument("--passage_max_length",  type=int, default=384)
parser.add_argument("--query_max_length",    type=int, default=128)
parser.add_argument("--batch_size",          type=int, default=64)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDevice: {device}")

# ── Helpers ───────────────────────────────────────────────────────────────────
def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def freq_bucket(n):
    if n == 0:        return "tail"
    if n <= 2:        return "tail"
    if n <= 49:       return "torso"
    return "head"


def bucket_label(n):
    if n == 0:        return "tail  (unseen)"
    if n <= 2:        return "tail  (rare 1-2)"
    if n <= 10:       return "torso (uncommon 3-10)"
    if n <= 49:       return "torso (common 11-49)"
    return "head  (50+)"


KS = [1, 5, 10, 20, 50, 100]


def r_precision(ranked, gold):
    r = len(gold)
    if r == 0: return 0.0
    return min(sum(1 for c in ranked[:r] if c in gold) / r, 1.0)


def recall_at_k(ranked, gold, k):
    if not gold: return 0.0
    return min(sum(1 for c in ranked[:k] if c in gold) / len(gold), 1.0)


def hit_at_k(ranked, gold, k):
    return float(any(c in gold for c in ranked[:k]))


def mrr(ranked, gold):
    for i, c in enumerate(ranked):
        if c in gold: return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked, gold, k):
    dcg  = sum(1.0 / math.log2(i + 2) for i, c in enumerate(ranked[:k]) if c in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal > 0 else 0.0


def compute_metrics(ranked, gold):
    m = {
        "r_precision": r_precision(ranked, gold),
        "mrr":         mrr(ranked, gold),
    }
    for k in KS:
        m[f"recall@{k}"] = recall_at_k(ranked, gold, k)
        m[f"hit@{k}"]    = hit_at_k(ranked, gold, k)
        m[f"ndcg@{k}"]   = ndcg_at_k(ranked, gold, k)
    return m

# ── Step 1: Count entity frequencies in training ──────────────────────────────
print("\n[1/4] Counting entity frequencies in training data...")
train_records = load_jsonl(args.train_path)
train_freq: Dict[str, int] = defaultdict(int)
for rec in train_records:
    gold = rec.get(args.gold_field, [])
    if isinstance(gold, str):
        if gold: train_freq[gold] += 1
    else:
        for cui in gold:
            train_freq[cui] += 1

print(f"  Train records : {len(train_records):,}")
print(f"  Unique CUIs   : {len(train_freq):,}")

# Summarise frequency distribution
bucket_counts = defaultdict(int)
for cui, n in train_freq.items():
    bucket_counts[freq_bucket(n)] += 1
print(f"  Head  (50+)   : {bucket_counts['head']:,} unique CUIs")
print(f"  Torso (3-49)  : {bucket_counts['torso']:,} unique CUIs")
print(f"  Tail  (0-2)   : {bucket_counts['tail']:,} unique CUIs (including unseen)")

# ── Step 2: Load entities ─────────────────────────────────────────────────────
print("\n[2/4] Loading entities...")
entity_records = load_jsonl(args.entity_path)
entity_cuis  = [r["cui"]  for r in entity_records]
entity_texts = [r["text"] for r in entity_records]
print(f"  {len(entity_cuis):,} entities loaded")

# ── Step 3: Load model + encode entities ──────────────────────────────────────
print("\n[3/4] Loading model and encoding entities...")
from transformers import AutoTokenizer
from hypencoder_cb.modeling.hypencoder import HypencoderDualEncoder

tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
model     = HypencoderDualEncoder.from_pretrained(args.checkpoint)
model.to(device).eval()

all_embs = []
torch.cuda.empty_cache()
for start in tqdm(range(0, len(entity_texts), args.batch_size), desc="  Encoding entities"):
    batch  = entity_texts[start: start + args.batch_size]
    inputs = tokenizer(batch, return_tensors="pt", padding=True,
                       truncation=True, max_length=args.passage_max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        emb = model.passage_encoder(input_ids=inputs["input_ids"],
                                    attention_mask=inputs["attention_mask"]).representation
    all_embs.append(emb.cpu())
entity_embs = torch.cat(all_embs, dim=0)
print(f"  Entity embeddings: {entity_embs.shape}")

# ── Step 4: Evaluate + bucket ─────────────────────────────────────────────────
print("\n[4/4] Evaluating on dev set...")
eval_records = load_jsonl(args.eval_path)

# Per-entity tracking: for each gold CUI, did it appear in top-R?
# key = (bucket_label, cui), value = list of 0/1
entity_hits: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))

# Per-bucket sentence-level metrics
bucket_metrics: Dict[str, List[Dict]] = defaultdict(list)

# Fine-grained bucket metrics
fine_bucket_metrics: Dict[str, List[Dict]] = defaultdict(list)

skipped = 0
for rec in tqdm(eval_records, desc="  Scoring"):
    gold = rec.get(args.gold_field, [])
    gold_set = set(gold) if isinstance(gold, list) else {gold}
    if not gold_set:
        skipped += 1
        continue

    query = rec.get(args.query_field, rec.get("text", ""))
    inputs = tokenizer([query], return_tensors="pt", padding=True,
                       truncation=True, max_length=args.query_max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        q_net = model.query_encoder(input_ids=inputs["input_ids"],
                                    attention_mask=inputs["attention_mask"]).representation
        all_scores = []
        for start in range(0, entity_embs.shape[0], 50000):
            chunk  = entity_embs[start: start + 50000].to(device)
            scores = q_net(chunk.unsqueeze(1)).squeeze(-1).squeeze(-1)
            all_scores.append(scores.cpu())
    scores     = torch.cat(all_scores)
    order      = scores.argsort(descending=True).tolist()
    ranked     = [entity_cuis[i] for i in order]

    r = len(gold_set)

    # Per-gold-entity tracking
    for cui in gold_set:
        n      = train_freq.get(cui, 0)
        bucket = freq_bucket(n)
        fine   = bucket_label(n)
        hit    = int(cui in ranked[:r])
        entity_hits[bucket][cui].append(hit)
        entity_hits[fine][cui].append(hit)

    # Sentence-level metrics per bucket
    # A sentence belongs to a bucket if ANY of its gold entities is in that bucket
    # But cleaner: attribute the sentence to the bucket of each of its gold entities
    buckets_in_sent = set(freq_bucket(train_freq.get(cui, 0)) for cui in gold_set)
    fine_buckets_in_sent = set(bucket_label(train_freq.get(cui, 0)) for cui in gold_set)

    metrics = compute_metrics(ranked, gold_set)
    for b in buckets_in_sent:
        bucket_metrics[b].append(metrics)
    for b in fine_buckets_in_sent:
        fine_bucket_metrics[b].append(metrics)

if skipped:
    print(f"  Skipped {skipped} records with no gold")

# ── Print results ─────────────────────────────────────────────────────────────
sep = "=" * 65

def mean(vals): return sum(vals) / len(vals) if vals else 0.0
def mean_metric(recs, key): return mean([r[key] for r in recs])

def print_bucket_block(label, recs):
    if not recs: return
    n = len(recs)
    print(f"\n  {'Bucket':<28} {label}  (N={n:,})")
    print(f"  {'-'*60}")
    print(f"  {'r_precision':<22} {mean_metric(recs, 'r_precision'):.4f}")
    print(f"  {'mrr':<22} {mean_metric(recs, 'mrr'):.4f}")
    for k in KS:
        print(f"  {'recall@'+str(k):<22} {mean_metric(recs, f'recall@{k}'):.4f}"
              f"    hit@{k:<6} {mean_metric(recs, f'hit@{k}'):.4f}"
              f"    ndcg@{k:<6} {mean_metric(recs, f'ndcg@{k}'):.4f}")


print(f"\n{sep}")
print("HEAD / TORSO / TAIL  —  Full metrics")
print(sep)

for b in ["head", "torso", "tail"]:
    print_bucket_block(b.upper(), bucket_metrics.get(b, []))

print(f"\n{sep}")
print("FINE-GRAINED BREAKDOWN  —  Full metrics")
print(sep)

order = ["tail  (unseen)", "tail  (rare 1-2)",
         "torso (uncommon 3-10)", "torso (common 11-49)", "head  (50+)"]
for b in order:
    print_bucket_block(b, fine_bucket_metrics.get(b, []))

print(f"\n{sep}")
print("PER-ENTITY HIT RATE IN TOP-R  (how often each entity was retrieved)")
print(sep)
print(f"  {'Bucket':<12}  {'Unique CUIs':>12}  {'Total mentions':>15}  {'Times retrieved':>16}  {'Retrieval rate':>15}  {'Per-CUI avg':>12}")
print(f"  {'-'*12}  {'-'*12}  {'-'*15}  {'-'*16}  {'-'*15}  {'-'*12}")
for b in ["head", "torso", "tail"]:
    cuis = entity_hits.get(b, {})
    if not cuis: continue
    total_mentions  = sum(len(hits) for hits in cuis.values())
    total_retrieved = sum(sum(hits) for hits in cuis.values())
    micro_rate      = total_retrieved / total_mentions if total_mentions else 0.0
    macro_rate      = mean([mean(hits) for hits in cuis.values()])
    print(f"  {b:<12}  {len(cuis):>12,}  {total_mentions:>15,}  {total_retrieved:>16,}  {micro_rate:>15.4f}  {macro_rate:>12.4f}")

print()

# Fine-grained retrieval counts
print(f"\n{sep}")
print("FINE-GRAINED RETRIEVAL COUNTS  (per mention — micro average)")
print(sep)
print(f"  {'Bucket':<28}  {'Unique CUIs':>12}  {'Total mentions':>15}  {'Retrieved':>10}  {'Rate':>8}")
print(f"  {'-'*28}  {'-'*12}  {'-'*15}  {'-'*10}  {'-'*8}")
fine_order = ["tail  (unseen)", "tail  (rare 1-2)",
              "torso (uncommon 3-10)", "torso (common 11-49)", "head  (50+)"]
for b in fine_order:
    cuis = entity_hits.get(b, {})
    if not cuis: continue
    total_mentions  = sum(len(hits) for hits in cuis.values())
    total_retrieved = sum(sum(hits) for hits in cuis.values())
    micro_rate      = total_retrieved / total_mentions if total_mentions else 0.0
    print(f"  {b:<28}  {len(cuis):>12,}  {total_mentions:>15,}  {total_retrieved:>10,}  {micro_rate:>8.4f}")

print()
