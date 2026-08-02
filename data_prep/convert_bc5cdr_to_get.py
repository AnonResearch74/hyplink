#!/usr/bin/env python3
"""Convert BC5CDR (HypLink JSONL) to GET format.

GET expects:
    {"id": "...", "input": "abstract text", "output": ["Entity Name 1", "Entity Name 2"]}

Plus an entity_names.json — flat JSON list of every entity name in the
trie (canonical only, ~2.3K names for our restricted KB).

We map BC5CDR gold CUIs -> canonical names via the entity file we built.
"""
import argparse, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--in_dir",    default="data/processed/bc5cdr")
p.add_argument("--entity_path", default="data/processed/bc5cdr/entities_restricted.jsonl")
p.add_argument("--out_dir",   default="data/processed/bc5cdr_get_format")
args = p.parse_args()
OUT = Path(args.out_dir); OUT.mkdir(parents=True, exist_ok=True)

# CUI -> canonical name (and a small fallback chain)
cui_to_name = {}
all_names = set()
for line in open(args.entity_path):
    r = json.loads(line)
    name = (r.get("canonical_name") or "").strip()
    if not name:  # fall back to first synonym if no canonical
        syns = r.get("synonyms") or []
        name = (syns[0].strip() if syns else "")
    if not name:
        continue
    cui_to_name[r["cui"]] = name
    all_names.add(name)
print(f"CUI->name lookup: {len(cui_to_name):,} entries")

for split in ["train", "dev", "test"]:
    in_path  = f"{args.in_dir}/{split}.jsonl"
    out_path = OUT / f"{split}.jsonl"
    n = 0; skipped = 0; unknown = 0; total_gold = 0; kept_gold = 0
    with open(in_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            r = json.loads(line)
            seen, names = set(), []
            for c in r["gold_cuis"]:
                total_gold += 1
                name = cui_to_name.get(c)
                if not name:
                    unknown += 1; continue
                if name in seen:
                    continue
                seen.add(name); names.append(name); kept_gold += 1
            if not names:
                skipped += 1; continue
            fout.write(json.dumps({
                "id":     r["doc_id"],
                "input":  r["text"],
                "output": names,
            }) + "\n")
            n += 1
    print(f"  {split:5s}: {n:>4d} docs   gold mapped: {kept_gold}/{total_gold}  "
          f"unknown-CUI dropped: {unknown}  empty docs skipped: {skipped}")

# entity_names.json — the trie label set (canonical names only, ~2.3K)
names_path = OUT / "entity_names.json"
with open(names_path, "w") as f:
    json.dump(sorted(all_names), f, ensure_ascii=False)
print(f"\nWrote {len(all_names):,} unique entity names -> {names_path}")
print(f"Done. GET-format files in: {OUT}")
