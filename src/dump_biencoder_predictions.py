#!/usr/bin/env python3
"""
dump_biencoder_predictions.py — Run a trained SapBERT (or any BERT) bi-encoder
on a dev/test set and save per-sentence top-K ranked CUI predictions to JSONL,
in the SAME format as dump_hypencoder_predictions.py so the output can be fed
straight into comprehensive_comparison.py.

Output format (one line per sentence):
    {"id": "26797704_s0", "predictions": ["C0...", ...], "gold_cuis": [...]}

The bi-encoder was trained by train_sapbert_biencoder.py, which (for the default
shared-encoder setup) saves the underlying encoder to:
    <experiment>/query_encoder/

Scoring matches training: [CLS] pooling, cosine similarity (or dot product).

Run:
    python3 src/analysis/dump_biencoder_predictions.py \\
        --model_dir   outputs/models/sapbert_biencoder_abstract_v1 \\
        --eval_path   data/processed/abstract/dev.jsonl \\
        --entity_path data/processed/entities/canonical_enriched.jsonl \\
        --output_path outputs/predictions/sapbert_biencoder_abstract_dev_top100_v1.jsonl \\
        --similarity  cosine \\
        --query_max_length 512 \\
        --passage_max_length 192 \\
        --top_k 100
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--model_dir",   required=True,
                    help="Experiment dir (expects query_encoder/ inside) OR a "
                         "direct path to a saved encoder.")
parser.add_argument("--eval_path",   required=True)
parser.add_argument("--entity_path", required=True)
parser.add_argument("--output_path", required=True)
parser.add_argument("--similarity",  default="cosine", choices=["cosine", "dot"],
                    help="Must match how the model was trained.")
parser.add_argument("--top_k",       type=int, default=100)
parser.add_argument("--query_max_length",   type=int, default=128)
parser.add_argument("--passage_max_length", type=int, default=256)
parser.add_argument("--encode_batch_size",  type=int, default=64)
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else None


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


# ── Resolve the encoder directory ──────────────────────────────────────────────
model_dir = Path(args.model_dir)
if (model_dir / "query_encoder").exists():
    encoder_path = model_dir / "query_encoder"
elif (model_dir / "config.json").exists():
    encoder_path = model_dir
else:
    # Maybe it's nested like other experiments (models/<name>/query_encoder)
    cand = list(model_dir.glob("**/query_encoder"))
    if cand:
        encoder_path = cand[0]
    else:
        raise SystemExit(f"Could not find a saved encoder under {model_dir}")

print(f"Encoder   : {encoder_path}")
print(f"Eval path : {args.eval_path}")
print(f"Output    : {args.output_path}")
print(f"Similarity: {args.similarity}")
print(f"Top-K     : {args.top_k}")
print(f"Device    : {DEVICE}\n")

# ── Load ───────────────────────────────────────────────────────────────────────
print("[1/3] Loading data + encoder...")
eval_records   = load_jsonl(args.eval_path)
entity_records = load_jsonl(args.entity_path)
entity_cuis  = [r["cui"]  for r in entity_records]
entity_texts = [r["text"] for r in entity_records]
print(f"  Eval: {len(eval_records):,}  Entities: {len(entity_cuis):,}")

tokenizer = AutoTokenizer.from_pretrained(str(encoder_path))
encoder   = AutoModel.from_pretrained(str(encoder_path))
encoder.to(DEVICE).eval()


def encode(texts, max_len):
    """[CLS]-pooled embeddings for a list of texts."""
    inputs = tokenizer(texts, return_tensors="pt", padding=True,
                       truncation=True, max_length=max_len)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()
              if k in {"input_ids", "attention_mask"}}
    with torch.no_grad():
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None):
            out = encoder(**inputs)
    return out.last_hidden_state[:, 0]   # [CLS]


# ── Encode entities once ────────────────────────────────────────────────────────
print("\n[2/3] Encoding entities...")
torch.cuda.empty_cache()
all_embs = []
for start in tqdm(range(0, len(entity_texts), args.encode_batch_size),
                  desc="  Entities", dynamic_ncols=True, file=sys.stderr):
    batch = entity_texts[start: start + args.encode_batch_size]
    all_embs.append(encode(batch, args.passage_max_length).cpu())
entity_embs = torch.cat(all_embs, dim=0)
if args.similarity == "cosine":
    entity_embs = F.normalize(entity_embs, dim=-1)
print(f"  Entity embeddings: {entity_embs.shape}")

# ── Score + save ────────────────────────────────────────────────────────────────
print(f"\n[3/3] Scoring queries, saving top-{args.top_k} predictions...")
Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)

entity_embs_dev = entity_embs.to(DEVICE)

with open(args.output_path, "w") as fout:
    for rec in tqdm(eval_records, desc="  Scoring",
                    dynamic_ncols=True, file=sys.stderr):
        sid = rec.get("sentence_id", rec.get("doc_id", str(id(rec))))
        gold = rec.get("gold_cuis", [])
        if isinstance(gold, str):
            gold = [gold]

        q_vec = encode([rec.get("text", "")], args.query_max_length)
        if args.similarity == "cosine":
            q_vec = F.normalize(q_vec, dim=-1)
        scores = (q_vec @ entity_embs_dev.T).squeeze(0)

        top_idx = scores.topk(args.top_k).indices.tolist()
        top_cuis = [entity_cuis[i] for i in top_idx]

        out = {"id": sid, "predictions": top_cuis, "gold_cuis": list(gold)}
        fout.write(json.dumps(out) + "\n")

print(f"\nSaved to {args.output_path}")
