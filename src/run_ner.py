# src/run_ner.py — sentence JSONL -> predicted-mention JSONL
import argparse, json
from transformers import pipeline

p = argparse.ArgumentParser()
p.add_argument("--sentence_path", required=True)
p.add_argument("--output_path", required=True)
p.add_argument("--model", default="ANON/bioner-medmentions-st21pv")
p.add_argument("--batch_size", type=int, default=64)
args = p.parse_args()

ner = pipeline("token-classification", model=args.model,
               aggregation_strategy="max", device=0, batch_size=args.batch_size)

recs = [json.loads(l) for l in open(args.sentence_path, encoding="utf-8") if l.strip()]
texts = [r["text"] for r in recs]

n = 0
with open(args.output_path, "w") as fout:
    for rec, ents in zip(recs, ner(texts)):
        sid = rec.get("sentence_id") or rec.get("doc_id")
        for i, e in enumerate(ents):
            span = rec["text"][e["start"]:e["end"]].strip()
            if not span:
                continue
            fout.write(json.dumps({
                "mention_id":   f"{sid}_m{i}",
                "sentence_id":  sid,
                "doc_id":       rec.get("doc_id"),
                "mention_text": span,
                "ner_type":     e["entity_group"],
                "gold_cui":     None,
            }) + "\n")
            n += 1
print(f"wrote {n:,} predicted mentions from {len(recs):,} sentences -> {args.output_path}")

