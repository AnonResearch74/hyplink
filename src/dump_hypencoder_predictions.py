#!/usr/bin/env python3
"""
dump_hypencoder_predictions.py — Run a Hypencoder checkpoint on a dev/test set
and save per-sentence top-K ranked CUI predictions to JSONL.

Output format (one line per sentence):
    {"id": "26797704_s0", "predictions": ["C0...", "C0...", ...], "gold_cuis": [...]}

This format is then consumed by comprehensive_comparison.py for cross-system
analysis. We save top-100 predictions per sentence — enough to compute Hit@100,
Recall@100, NDCG@100 without storing the full 34K-entity ranked list.

Run:
    python3 src/analysis/dump_hypencoder_predictions.py \\
        --model_dir   outputs/models/hypencoder_sentence_stage3_v1 \\
        --eval_path   data/processed/sentence/dev.jsonl \\
        --entity_path data/processed/entities/canonical_enriched.jsonl \\
        --output_path outputs/predictions/hypencoder_stage3_dev.jsonl \\
        --top_k       100
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from hypencoder_cb.modeling.hypencoder import HypencoderDualEncoder

parser = argparse.ArgumentParser()
parser.add_argument("--model_dir",   required=True)
parser.add_argument("--eval_path",   required=True)
parser.add_argument("--entity_path", required=True)
parser.add_argument("--output_path", required=True)
parser.add_argument("--top_k",        type=int, default=100,
                    help="Top-K predictions to save per sentence.")
parser.add_argument("--query_max_length",   type=int, default=128)
parser.add_argument("--passage_max_length", type=int, default=256)
parser.add_argument("--encode_batch_size",  type=int, default=32)
args = parser.parse_args()


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else None


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


print(f"Model dir : {args.model_dir}")
print(f"Eval path : {args.eval_path}")
print(f"Output    : {args.output_path}")
print(f"Top-K     : {args.top_k}")
print(f"Device    : {DEVICE}\n")

# ============================================================
# Load
# ============================================================
print("[1/3] Loading data + model...")
eval_records   = load_jsonl(args.eval_path)
entity_records = load_jsonl(args.entity_path)

entity_cuis  = [r["cui"]  for r in entity_records]
entity_texts = [r["text"] for r in entity_records]
print(f"  Eval: {len(eval_records):,}  Entities: {len(entity_cuis):,}")

tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
model     = HypencoderDualEncoder.from_pretrained(args.model_dir)
model.to(DEVICE).eval()

# ============================================================
# Encode entities once
# ============================================================
print("\n[2/3] Encoding entities...")
torch.cuda.empty_cache()
all_embs = []
for start in tqdm(range(0, len(entity_texts), args.encode_batch_size),
                  desc="  Entities", dynamic_ncols=True, file=sys.stderr):
    batch  = entity_texts[start: start + args.encode_batch_size]
    inputs = tokenizer(batch, return_tensors="pt", padding=True,
                       truncation=True, max_length=args.passage_max_length)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()
              if k in {"input_ids", "attention_mask"}}
    with torch.no_grad():
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None):
            emb = model.passage_encoder(input_ids=inputs["input_ids"],
                                        attention_mask=inputs["attention_mask"]).representation
    all_embs.append(emb.cpu())
entity_embs = torch.cat(all_embs, dim=0)
print(f"  Entity embeddings: {entity_embs.shape}")

# ============================================================
# Score + save predictions
# ============================================================
print(f"\n[3/3] Scoring queries and saving top-{args.top_k} predictions...")
Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)

with open(args.output_path, "w") as fout:
    for rec in tqdm(eval_records, desc="  Scoring",
                    dynamic_ncols=True, file=sys.stderr):
        sid = rec.get("sentence_id", rec.get("doc_id", str(id(rec))))
        gold = rec.get("gold_cuis", [])
        if isinstance(gold, str):
            gold = [gold]

        query = rec.get("text", "")
        q_in = tokenizer([query], return_tensors="pt", padding=True,
                          truncation=True, max_length=args.query_max_length)
        q_in = {k: v.to(DEVICE) for k, v in q_in.items()
                if k in {"input_ids", "attention_mask"}}

        with torch.no_grad():
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None):
                q_net = model.query_encoder(input_ids=q_in["input_ids"],
                                             attention_mask=q_in["attention_mask"]).representation
                all_scores = []
                for s in range(0, entity_embs.shape[0], 50000):
                    chunk = entity_embs[s: s + 50000].to(DEVICE)
                    all_scores.append(q_net(chunk.unsqueeze(1)).squeeze(-1).squeeze(-1).cpu())
        scores = torch.cat(all_scores)

        top_idx = scores.topk(args.top_k).indices.tolist()
        top_cuis = [entity_cuis[i] for i in top_idx]

        out = {"id": sid, "predictions": top_cuis, "gold_cuis": list(gold)}
        fout.write(json.dumps(out) + "\n")

print(f"\nSaved to {args.output_path}")
