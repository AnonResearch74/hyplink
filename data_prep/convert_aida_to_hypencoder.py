#!/usr/bin/env python3
"""Convert GET-format AIDA to Hypencoder format.

In:  {"id","input","output":[entity names],"meta":{...}}
     entities.json = flat list of Wikipedia titles (the candidate label set)

Out: train/dev/test.jsonl  -> {"doc_id","text","gold_cuis":[names]}
     entities.jsonl        -> {"cui": name, "text": name, "canonical_name": name}
The Wikipedia title string is used directly as the entity id ("cui").
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--in_dir", required=True)
ap.add_argument("--out_dir", required=True)
args = ap.parse_args()

os.makedirs(args.out_dir, exist_ok=True)

splits = [("aida_train_dataset.jsonl", "train.jsonl"),
          ("aida_val_dataset.jsonl",   "dev.jsonl"),
          ("aida_test_dataset.jsonl",  "test.jsonl")]

for src, dst in splits:
    sp = os.path.join(args.in_dir, src)
    if not os.path.exists(sp):
        print("skip (missing):", sp)
        continue
    n = 0
    kept_gold = 0
    with open(sp, encoding="utf-8") as f, open(os.path.join(args.out_dir, dst), "w") as out:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            gold = r.get("output", []) or []
            if not gold:
                continue
            rec = {"doc_id": r.get("id", str(n)),
                   "text": r.get("input", ""),
                   "gold_cuis": gold}
            out.write(json.dumps(rec) + "\n")
            n += 1
            kept_gold += len(gold)
    print(dst, "->", n, "docs,", kept_gold, "gold (avg %.1f)" % (kept_gold / max(n, 1)))

# entity file
ents = json.load(open(os.path.join(args.in_dir, "entities.json"), encoding="utf-8"))
ep = os.path.join(args.out_dir, "entities.jsonl")
with open(ep, "w") as out:
    for name in ents:
        out.write(json.dumps({"cui": name, "text": name, "canonical_name": name}) + "\n")
print("entities.jsonl ->", len(ents), "entities")
