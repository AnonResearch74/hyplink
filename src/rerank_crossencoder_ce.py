#!/usr/bin/env python3
"""Rerank SapBERT candidate rankings with a trained cross-encoder.
Preserves the [cui, score] pair schema so aggregate_mentions_to_sentence.py works."""
import argparse, json, sys
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

p = argparse.ArgumentParser()
p.add_argument("--rankings", required=True)
p.add_argument("--sentence_path", required=True)
p.add_argument("--entity_path", required=True)
p.add_argument("--model_dir", required=True)
p.add_argument("--output_path", required=True)
p.add_argument("--topk", type=int, default=50)
p.add_argument("--max_length", type=int, default=256)
p.add_argument("--batch_size", type=int, default=128)
args = p.parse_args()

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
def load_jsonl(pth): return [json.loads(l) for l in open(pth, encoding="utf-8") if l.strip()]
CAND_KEYS=("ranked","candidates","ranking","predictions","cuis","pred")
def cand_key(rec):
    for k in CAND_KEYS:
        if isinstance(rec.get(k), list): return k
    return None
def to_cui(x):
    if isinstance(x,str): return x
    if isinstance(x,(list,tuple)) and x: return x[0]
    if isinstance(x,dict): return x.get("cui") or x.get("id")
    return None

sent={r.get("sentence_id") or r.get("id") or r.get("doc_id"): r["text"] for r in load_jsonl(args.sentence_path)}
ent={r["cui"]: r["text"] for r in load_jsonl(args.entity_path)}
tok=AutoTokenizer.from_pretrained(args.model_dir)
model=AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(DEVICE).eval()

def marked_sentence(rec):
    s=sent.get(rec.get("sentence_id"), ""); m=rec.get("mention_text","")
    i=s.find(m)
    if i<0 or not m: return s or m
    return s[:i] + "[START] " + m + " [END]" + s[i+len(m):]

@torch.no_grad()
def score(q, texts):
    out=[]
    for s in range(0,len(texts),args.batch_size):
        c=texts[s:s+args.batch_size]
        enc=tok([q]*len(c), c, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(DEVICE)
        out.append(model(**enc).logits.squeeze(-1).float().cpu())
    return torch.cat(out) if out else torch.tensor([])

recs=load_jsonl(args.rankings); n=0
with open(args.output_path,"w") as fout:
    for rec in tqdm(recs, file=sys.stderr):
        k=cand_key(rec)
        if not k: fout.write(json.dumps(rec)+"\n"); continue
        full=[c for c in (to_cui(x) for x in rec[k]) if c]
        head=[c for c in full[:args.topk] if c in ent]
        hset=set(head); tail=[c for c in full if c not in hset]
        pairs=[]
        if head:
            sc=score(marked_sentence(rec), [ent[c] for c in head])
            order=torch.argsort(sc, descending=True).tolist()
            pairs=[[head[j], float(sc[j])] for j in order]
        base=(pairs[-1][1] if pairs else 0.0) - 1.0
        pairs += [[c, float(base - i*0.001)] for i,c in enumerate(tail)]
        rec[k]=pairs
        fout.write(json.dumps(rec)+"\n"); n+=1
print(f"reranked {n:,} mentions -> {args.output_path}")
