#!/usr/bin/env python3
"""
build_get_pred_jsonl.py — Attach real doc ids to GET's predictions_dev.txt.

GET's training-time `predictions_dev.txt` is one line per dev example, in the
same order as the GET dev.jsonl, but it carries NO id. comprehensive_comparison
aligns GET (system B) gold by id from Hypencoder (system A), so we must stamp
each prediction line with the corresponding dev id.

We zip, in order:
    dev.jsonl[i]["id"]              <- the doc/sentence id (matches Hypencoder)
    predictions_dev.txt[i]         <- the predicted entity names for that example

Each predictions line is either:
    ['Name 1', 'Name 2', ...]                 (bare python list literal)
or:
    <input text>\t['Name 1', 'Name 2', ...]   (tab-separated)

Output: {"id": <dev id>, "output": ["Name 1", ...]} one per line.

Run:
    python3 build_get_pred_jsonl.py \\
        --dev_jsonl    data/medmentions_abstract/dev.jsonl \\
        --pred_txt     experiments/get_medmentions_abstract/predictions_dev.txt \\
        --output_path  experiments/get_medmentions_abstract/get_abstract_pred_with_ids.jsonl
"""

import argparse
import ast
import json

parser = argparse.ArgumentParser()
parser.add_argument("--dev_jsonl",   required=True,
                    help="GET-format dev.jsonl (carries the ids, in order).")
parser.add_argument("--pred_txt",    required=True,
                    help="GET predictions_dev.txt (predicted names, same order).")
parser.add_argument("--output_path", required=True)
args = parser.parse_args()


def parse_names(line: str):
    line = line.strip()
    if not line:
        return []
    # tab-separated: take the last field (the list); bare: the whole line
    field = line.split("\t")[-1].strip()
    try:
        val = ast.literal_eval(field)
    except Exception:
        return []
    if isinstance(val, str):
        try:
            val = ast.literal_eval(val)
        except Exception:
            val = [val]
    return list(val) if isinstance(val, (list, tuple)) else []


ids = []
with open(args.dev_jsonl, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        ids.append(rec.get("id", rec.get("sentence_id", rec.get("doc_id", str(len(ids))))))

pred_lines = []
with open(args.pred_txt, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            pred_lines.append(parse_names(line))

print(f"dev ids        : {len(ids):,}")
print(f"prediction rows: {len(pred_lines):,}")
if len(ids) != len(pred_lines):
    print("WARNING: counts differ — order-based zip may be misaligned. "
          "Zipping to the shorter length.")

n = min(len(ids), len(pred_lines))
with open(args.output_path, "w") as out:
    for i in range(n):
        out.write(json.dumps({"id": ids[i], "output": pred_lines[i]}) + "\n")

print(f"Wrote {n:,} rows -> {args.output_path}")
