
#!/usr/bin/env python3

import argparse, json, sys

import torch, torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer

from tqdm import tqdm



p = argparse.ArgumentParser()

p.add_argument("--mention_path", required=True)

p.add_argument("--entity_path", required=True)

p.add_argument("--output_path", required=True)

p.add_argument("--model", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")

p.add_argument("--top_k", type=int, default=100)

p.add_argument("--name_topk", type=int, default=2000)

p.add_argument("--batch_size", type=int, default=256)

p.add_argument("--max_len", type=int, default=32)

args = p.parse_args()



DEV = "cuda" if torch.cuda.is_available() else "cpu"

def load(path): return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]



tok = AutoTokenizer.from_pretrained(args.model)

model = AutoModel.from_pretrained(args.model).to(DEV).eval()



def encode(texts):

    out = []

    for i in range(0, len(texts), args.batch_size):

        b = texts[i:i+args.batch_size]

        inp = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len)

        inp = {k: v.to(DEV) for k, v in inp.items()}

        with torch.no_grad():

            e = model(**inp).last_hidden_state[:, 0]

        out.append(F.normalize(e, dim=-1).cpu())

    return torch.cat(out, 0)



print("Building dictionary...", file=sys.stderr)

ents = load(args.entity_path)

names, name_cui = [], []

for r in ents:

    for n in [r.get("canonical_name", "")] + (r.get("synonyms") or []):

        n = (n or "").strip()

        if n:

            names.append(n); name_cui.append(r["cui"])

print(f"  {len(names):,} names / {len(ents):,} CUIs", file=sys.stderr)



print("Encoding dictionary...", file=sys.stderr)

name_embs = encode(names).to(DEV)



ments = load(args.mention_path)

print(f"Encoding {len(ments):,} mentions...", file=sys.stderr)

ment_embs = encode([m.get("mention_text", "").strip() for m in ments])



print("Scoring...", file=sys.stderr)

with open(args.output_path, "w") as fout:

    CH = 256

    for s in tqdm(range(0, len(ments), CH), file=sys.stderr):

        chunk = ment_embs[s:s+CH].to(DEV)

        sims = chunk @ name_embs.T

        k = min(args.name_topk, sims.shape[1])

        vals, idx = torch.topk(sims, k, dim=1)

        vals = vals.tolist(); idx = idx.tolist()

        for j, rec in enumerate(ments[s:s+CH]):

            seen, ranked = set(), []

            for v, i in zip(vals[j], idx[j]):

                c = name_cui[i]

                if c in seen: continue

                seen.add(c); ranked.append([c, float(v)])

                if len(ranked) >= args.top_k: break

            fout.write(json.dumps({"mention_id": rec.get("mention_id"),

                "sentence_id": rec.get("sentence_id"),

                "mention_text": rec.get("mention_text"),

                "gold_cui": rec.get("gold_cui"),

                "ranked": ranked}) + "\n")

print("Saved", args.output_path, file=sys.stderr)

