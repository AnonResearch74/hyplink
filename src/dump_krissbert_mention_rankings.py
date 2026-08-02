#!/usr/bin/env python3
"""Dump per-mention KRISSBERT rankings in the same format as
dump_sapbert_mention_rankings.py, so the same aggregation + scoring
pipeline (aggregate_mentions_to_sentence.py + score_predictions.py)
works unchanged."""
import argparse, json, sys
import torch, torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

p = argparse.ArgumentParser()
p.add_argument("--mention_path", required=True, help="test mentions jsonl")
p.add_argument("--entity_path", required=True, help="entity inventory jsonl (canonical_enriched.jsonl or full_umls_2017AA.jsonl)")
p.add_argument("--train_mention_path", default="data/processed/mention/train.jsonl",
               help="training mentions for supervised prototypes")
p.add_argument("--output_path", required=True)
p.add_argument("--model", default="microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL")
p.add_argument("--top_k", type=int, default=100)
p.add_argument("--batch_size", type=int, default=128)
p.add_argument("--name_max_len", type=int, default=32)
p.add_argument("--mention_max_len", type=int, default=256)
args = p.parse_args()

DEV = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model).to(DEV).eval()

def load(path): return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

@torch.no_grad()
def enc_names(names, bs=None):
    bs = bs or 256
    out = []
    for i in tqdm(range(0, len(names), bs), file=sys.stderr, desc="entities"):
        b = tok(names[i:i+bs], return_tensors="pt", padding=True, truncation=True,
                max_length=args.name_max_len).to(DEV)
        h = model(**b).last_hidden_state
        mk = b["attention_mask"].unsqueeze(-1)
        out.append(F.normalize((h*mk).sum(1)/mk.sum(1).clamp(min=1), dim=-1).cpu())
    return torch.cat(out)

@torch.no_grad()
def enc_mentions(recs, bs=None):
    bs = bs or args.batch_size
    out = []
    for i in tqdm(range(0, len(recs), bs), file=sys.stderr, desc="mentions"):
        chunk = recs[i:i+bs]
        enc = tok([r["text"] for r in chunk], return_tensors="pt", padding=True, truncation=True,
                  max_length=args.mention_max_len, return_offsets_mapping=True)
        off = enc.pop("offset_mapping")
        enc = {k: v.to(DEV) for k, v in enc.items()}
        h = model(**enc).last_hidden_state
        vecs = []
        for j, r in enumerate(chunk):
            mt = r["marked_text"]
            si = mt.find("[START] ")
            s = si if si >= 0 else r["text"].find(r["mention_text"])
            s = max(s, 0)
            e = s + len(r["mention_text"])
            om = off[j]
            msk = ((om[:,0] < e) & (om[:,1] > s) & (om[:,1] > 0))
            if msk.sum() == 0:
                msk = enc["attention_mask"][j].bool().cpu()
            vecs.append(h[j][msk.to(DEV)].mean(0))
        out.append(F.normalize(torch.stack(vecs), dim=-1).cpu())
    return torch.cat(out)

ents = load(args.entity_path)
cuis = [e["cui"] for e in ents]
cui2i = {c: k for k, c in enumerate(cuis)}
print(f"entities: {len(cuis):,}", file=sys.stderr)

name_emb = enc_names([e["canonical_name"] for e in ents])
print(f"name emb: {name_emb.shape}", file=sys.stderr)

train = [r for r in load(args.train_mention_path) if r.get("gold_cui") in cui2i]
print(f"train mentions in inventory: {len(train):,}", file=sys.stderr)
Qtr = enc_mentions(train)
idxs = torch.tensor([cui2i[r["gold_cui"]] for r in train])
psum = torch.zeros(len(cuis), 768).index_add_(0, idxs, Qtr)
pcnt = torch.zeros(len(cuis)).index_add_(0, idxs, torch.ones(len(train)))
has = pcnt > 0
proto = name_emb.clone()
proto[has] = F.normalize(psum[has] / pcnt[has].unsqueeze(1), dim=-1)
print(f"entities with train prototype: {int(has.sum()):,} / {len(cuis):,}", file=sys.stderr)
E = proto.half().to(DEV)

recs = load(args.mention_path)
print(f"test mentions: {len(recs):,}", file=sys.stderr)
Q = enc_mentions(recs)

with open(args.output_path, "w", encoding="utf-8") as fout:
    for i in tqdm(range(0, len(recs), 512), file=sys.stderr, desc="scoring"):
        sims = Q[i:i+512].half().to(DEV) @ E.T
        vals, idx = torch.topk(sims, args.top_k, dim=1)
        vals = vals.cpu().tolist(); idx = idx.cpu().tolist()
        for j, rec in enumerate(recs[i:i+512]):
            ranked = [[cuis[idx[j][k]], float(vals[j][k])] for k in range(args.top_k)]
            fout.write(json.dumps({
                "mention_id": rec.get("mention_id"),
                "sentence_id": rec.get("sentence_id"),
                "mention_text": rec.get("mention_text"),
                "gold_cui": rec.get("gold_cui"),
                "ranked": ranked
            }) + "\n")

print(f"Saved {args.output_path}", file=sys.stderr)
