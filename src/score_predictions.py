# src/score_predictions.py
import argparse, json
from metrics import make_sums, update_sums, finalise, print_metric_block, print_definitions

p = argparse.ArgumentParser()
p.add_argument("--pred_path", required=True)
p.add_argument("--sentence_path", required=True,   # authoritative: all sentences + gold
               help="The sentence JSONL the arm was run on (defines the full sentence set).")
p.add_argument("--label", default="")
args = p.parse_args()
TOP_KS = [1,5,10,20,50,100]

def load(path): return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

preds = {}
for d in load(args.pred_path):
    sid = d.get("id") or d.get("sentence_id")
    preds[sid] = d.get("predictions", [])

print_definitions()
sums = make_sums(TOP_KS); n_missing = 0
for r in load(args.sentence_path):
    sid = r.get("sentence_id") or r.get("doc_id") or r.get("id")
    p_list = preds.get(sid)
    if p_list is None:
        p_list = []; n_missing += 1          # NER fired nothing on this sentence -> empty = miss
    update_sums(sums, p_list, set(r.get("gold_cuis", [])), TOP_KS)

print_metric_block(finalise(sums), TOP_KS, title=f"PIPELINE RESULTS {args.label}")
print(f"  [sentences with no predictions counted as empty: {n_missing}]")