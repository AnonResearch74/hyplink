#!/usr/bin/env python3
"""
sapbert_zeroshot.py

Zero-shot evaluation of SapBERT on MedMentions sentence-level entity retrieval.
No fine-tuning — uses the pre-trained SapBERT weights directly.

Model:        cambridgeltl/SapBERT-from-PubMedBERT-fulltext
Architecture: shared encoder, [CLS] pooling, dot-product similarity
Evaluation:   sentence-level, multi-gold (identical setup to Hypencoder v1)
Metrics:      R-Precision, MRR, Hit@k, Recall@k, NDCG@k (k=1,5,10,20,50,100)
              + semgroup breakdown + frequency breakdown

Run:
    python3 sapbert_zeroshot.py \
        --eval_path   data/processed/sentence/dev.jsonl \
        --entity_path data/processed/entities/canonical_enriched.jsonl \
        --train_path  data/processed/sentence/train.jsonl \
        --experiment_name sapbert_zeroshot \
        --gold_field  gold_cuis \
        --query_field text
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--eval_path",          required=True)
parser.add_argument("--entity_path",        required=True)
parser.add_argument("--train_path",         required=True)
parser.add_argument("--experiment_name",    default="sapbert_zeroshot")
parser.add_argument("--gold_field",         default="gold_cuis")
parser.add_argument("--query_field",        default="text")
parser.add_argument("--query_max_length",   type=int, default=128)
parser.add_argument("--entity_max_length",  type=int, default=256)
parser.add_argument("--batch_size",         type=int, default=256)
parser.add_argument("--model_name",         default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
args = parser.parse_args()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KS     = [1, 5, 10, 20, 50, 100]

print(f"\nDevice    : {DEVICE}")
print(f"Model     : {args.model_name}")
print(f"Eval      : {args.eval_path}")
print(f"Entities  : {args.entity_path}")
print(f"Gold field: {args.gold_field}")
print(f"Query field: {args.query_field}\n")

# ── Helpers ───────────────────────────────────────────────────────────────────
def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def freq_bucket(n):
    if n == 0:   return "unseen (0)"
    if n <= 2:   return "rare (1-2)"
    if n <= 10:  return "uncommon (3-10)"
    if n <= 50:  return "common (11-50)"
    return "very common (50+)"


SEMTYPE_TO_GROUP = {
    "Disease or Syndrome": "Disease", "Neoplastic Process": "Disease",
    "Mental or Behavioral Dysfunction": "Disease", "Injury or Poisoning": "Disease",
    "Pathologic Function": "Disease", "Sign or Symptom": "Disease",
    "Finding": "Disease", "Congenital Abnormality": "Disease",
    "Acquired Abnormality": "Disease", "Anatomical Abnormality": "Disease",
    "Pharmacologic Substance": "Drug/Chemical", "Organic Chemical": "Drug/Chemical",
    "Inorganic Chemical": "Drug/Chemical", "Antibiotic": "Drug/Chemical",
    "Hormone": "Drug/Chemical", "Immunologic Factor": "Drug/Chemical",
    "Biologically Active Substance": "Drug/Chemical",
    "Hazardous or Poisonous Substance": "Drug/Chemical",
    "Vitamin": "Drug/Chemical", "Element, Ion, or Isotope": "Drug/Chemical",
    "Nucleic Acid, Nucleoside, or Nucleotide": "Drug/Chemical",
    "Lipid": "Drug/Chemical", "Steroid": "Drug/Chemical",
    "Indicator, Reagent, or Diagnostic Aid": "Drug/Chemical",
    "Gene or Genome": "Gene/Protein", "Amino Acid, Peptide, or Protein": "Gene/Protein",
    "Receptor": "Gene/Protein", "Enzyme": "Gene/Protein",
    "Genetic Function": "Gene/Protein",
    "Body Part, Organ, or Organ Component": "Anatomy", "Cell": "Anatomy",
    "Cell Component": "Anatomy", "Tissue": "Anatomy",
    "Body Location or Region": "Anatomy", "Body Space or Junction": "Anatomy",
    "Body System": "Anatomy",
    "Therapeutic or Preventive Procedure": "Procedure",
    "Diagnostic Procedure": "Procedure", "Laboratory Procedure": "Procedure",
    "Research Activity": "Procedure",
    "Molecular Biology Research Technique": "Procedure",
    "Health Care Activity": "Procedure",
    "Patient or Disabled Group": "Person/Population",
    "Population Group": "Person/Population", "Age Group": "Person/Population",
    "Professional or Occupational Group": "Person/Population",
    "Family Group": "Person/Population",
    "Quantitative Concept": "Concept/Attribute",
    "Qualitative Concept": "Concept/Attribute",
    "Functional Concept": "Concept/Attribute",
    "Temporal Concept": "Concept/Attribute",
    "Spatial Concept": "Concept/Attribute",
    "Intellectual Product": "Concept/Attribute",
    "Idea or Concept": "Concept/Attribute", "Activity": "Concept/Attribute",
    "Behavior": "Concept/Attribute", "Daily or Recreational Activity": "Concept/Attribute",
    "Organization": "Org/Device", "Health Care Related Organization": "Org/Device",
    "Professional Society": "Org/Device", "Medical Device": "Org/Device",
    "Drug Delivery Device": "Org/Device", "Research Device": "Org/Device",
}


def get_semgroup(semantic_types):
    for st in semantic_types:
        if st in SEMTYPE_TO_GROUP:
            return SEMTYPE_TO_GROUP[st]
    return "Other"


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
    m = {"r_precision": r_precision(ranked, gold), "mrr": mrr(ranked, gold)}
    for k in KS:
        m[f"recall@{k}"] = recall_at_k(ranked, gold, k)
        m[f"hit@{k}"]    = hit_at_k(ranked, gold, k)
        m[f"ndcg@{k}"]   = ndcg_at_k(ranked, gold, k)
    return m


def mean_metrics(metric_list):
    keys = metric_list[0].keys()
    return {k: sum(m[k] for m in metric_list) / len(metric_list) for k in keys}

# ── Step 1: Load data ─────────────────────────────────────────────────────────
print("[1/4] Loading data...")
eval_records   = load_jsonl(args.eval_path)
entity_records = load_jsonl(args.entity_path)
train_records  = load_jsonl(args.train_path)

entity_cuis      = [r["cui"]  for r in entity_records]
entity_texts     = [r["text"] for r in entity_records]
cui_to_semtypes  = {r["cui"]: r.get("semantic_types", r.get("types", [])) for r in entity_records}

# Training frequencies
train_freq: Dict[str, int] = defaultdict(int)
for rec in train_records:
    gold = rec.get(args.gold_field, [])
    for cui in (gold if isinstance(gold, list) else [gold]):
        train_freq[cui] += 1

print(f"  Eval records  : {len(eval_records):,}")
print(f"  Entities      : {len(entity_cuis):,}")
print(f"  Train records : {len(train_records):,}  ({len(train_freq):,} unique CUIs)")

# ── Step 2: Load SapBERT ──────────────────────────────────────────────────────
print(f"\n[2/4] Loading {args.model_name}...")
tokenizer = AutoTokenizer.from_pretrained(args.model_name)
encoder   = AutoModel.from_pretrained(args.model_name)
encoder.to(DEVICE).eval()
print(f"  Params: {sum(p.numel() for p in encoder.parameters()):,}")

# ── Step 3: Encode entities ───────────────────────────────────────────────────
print("\n[3/4] Encoding entities...")
torch.cuda.empty_cache()
all_embs = []
for start in tqdm(range(0, len(entity_texts), args.batch_size), desc="  Entities"):
    batch  = entity_texts[start: start + args.batch_size]
    inputs = tokenizer(batch, return_tensors="pt", padding=True,
                       truncation=True, max_length=args.entity_max_length)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        out = encoder(**inputs)
        emb = out.last_hidden_state[:, 0, :]   # [CLS] pooling
    all_embs.append(emb.cpu())
entity_embs = torch.cat(all_embs, dim=0)
print(f"  Entity embeddings: {entity_embs.shape}")

# ── Step 4: Evaluate ──────────────────────────────────────────────────────────
print("\n[4/4] Evaluating...")
all_metrics     = []
semgroup_rprec  = defaultdict(list)
freq_rprec      = defaultdict(list)
skipped         = 0

for rec in tqdm(eval_records, desc="  Scoring"):
    gold = rec.get(args.gold_field, [])
    gold_set = set(gold) if isinstance(gold, list) else {gold}
    if not gold_set:
        skipped += 1
        continue

    query  = rec.get(args.query_field, rec.get("text", ""))
    inputs = tokenizer([query], return_tensors="pt", padding=True,
                       truncation=True, max_length=args.query_max_length)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        q_emb  = encoder(**inputs).last_hidden_state[:, 0, :]   # [1, D]
        scores = []
        for start in range(0, entity_embs.shape[0], 50000):
            chunk = entity_embs[start: start + 50000].to(DEVICE)
            scores.append((q_emb @ chunk.T).squeeze(0).cpu())
        scores = torch.cat(scores)

    order  = scores.argsort(descending=True).tolist()
    ranked = [entity_cuis[i] for i in order]

    metrics = compute_metrics(ranked, gold_set)
    all_metrics.append(metrics)

    r = len(gold_set)
    for cui in ranked[:r]:
        if cui in gold_set:
            grp    = get_semgroup(cui_to_semtypes.get(cui, []))
            bucket = freq_bucket(train_freq.get(cui, 0))
            semgroup_rprec[grp].append(1.0)
            freq_rprec[bucket].append(1.0)
    for cui in gold_set:
        if cui not in ranked[:r]:
            grp    = get_semgroup(cui_to_semtypes.get(cui, []))
            bucket = freq_bucket(train_freq.get(cui, 0))
            semgroup_rprec[grp].append(0.0)
            freq_rprec[bucket].append(0.0)

if skipped:
    print(f"  Skipped {skipped} records with no gold")

overall = mean_metrics(all_metrics)

# ── Print results ─────────────────────────────────────────────────────────────
sep = "=" * 70
print(f"\n{sep}")
print(f"ZERO-SHOT SAPBERT — {args.experiment_name}")
print(f"Model: {args.model_name}")
print(sep)
print(f"  Records evaluated : {len(all_metrics):,}")
print()
for k, v in overall.items():
    print(f"  {k:<22} {v:.4f}")

print(f"\n{sep}")
print("BREAKDOWN BY SEMANTIC TYPE GROUP")
print(sep)
print(f"  {'Group':<28} {'N':>8}  {'Recall@R':>10}")
print(f"  {'-'*28} {'-'*8}  {'-'*10}")
for grp, vals in sorted(semgroup_rprec.items()):
    print(f"  {grp:<28} {len(vals):>8,}  {sum(vals)/len(vals):>10.4f}")

print(f"\n{sep}")
print("BREAKDOWN BY TRAINING FREQUENCY")
print(sep)
print(f"  {'Bucket':<28} {'N':>8}  {'Recall@R':>10}")
print(f"  {'-'*28} {'-'*8}  {'-'*10}")
bucket_order = ["unseen (0)", "rare (1-2)", "uncommon (3-10)",
                "common (11-50)", "very common (50+)"]
for b in bucket_order:
    if b not in freq_rprec: continue
    vals = freq_rprec[b]
    print(f"  {b:<28} {len(vals):>8,}  {sum(vals)/len(vals):>10.4f}")

# ── Save JSON ─────────────────────────────────────────────────────────────────
out_path = Path(f"{args.experiment_name}_results.json")
semgroup_out = {grp: {"n_gold_mentions": len(v), "recall_at_r": sum(v)/len(v)}
                for grp, v in semgroup_rprec.items()}
freq_out     = {b: {"n_gold_mentions": len(freq_rprec[b]),
                    "recall_at_r": sum(freq_rprec[b])/len(freq_rprec[b])}
                for b in bucket_order if b in freq_rprec}

with open(out_path, "w") as f:
    json.dump({
        "experiment_name": args.experiment_name,
        "model_name":      args.model_name,
        "n_records":       len(all_metrics),
        "overall":         overall,
        "semgroup":        semgroup_out,
        "freq_breakdown":  freq_out,
    }, f, indent=2)
print(f"\n  Results saved → {out_path}")
