
#!/usr/bin/env python3

import argparse, json

from collections import defaultdict



p = argparse.ArgumentParser()

p.add_argument("--mention_rankings", required=True)

p.add_argument("--sentence_path", required=True)

p.add_argument("--output_path", required=True)

p.add_argument("--agg", default="top1", choices=["top1", "topn", "maxpool", "sumpool"])

p.add_argument("--topn", type=int, default=3)

args = p.parse_args()



def load(path): return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]



sent_gold = {}

for r in load(args.sentence_path):

    sid = r.get("sentence_id") or r.get("doc_id") or r.get("id")

    sent_gold[sid] = r.get("gold_cuis", [])



by_sent = defaultdict(list)

for r in load(args.mention_rankings):

    by_sent[r["sentence_id"]].append(r)



def agg(ms):

    if args.agg == "sumpool":

        sc = defaultdict(float)

        for m in ms:

            for c, s in m["ranked"]:

                sc[c] += s

    else:

        sc = {}

        for m in ms:

            lst = (m["ranked"][:1] if args.agg == "top1"

                   else m["ranked"][:args.topn] if args.agg == "topn"

                   else m["ranked"])

            for c, s in lst:

                sc[c] = max(sc.get(c, -1e9), s)

    return [c for c, _ in sorted(sc.items(), key=lambda x: -x[1])]



with open(args.output_path, "w") as fout:

    for sid, ms in by_sent.items():

        fout.write(json.dumps({"id": sid, "predictions": agg(ms),

                               "gold_cuis": sent_gold.get(sid, [])}) + "\n")

print("wrote", len(by_sent), "sentences ->", args.output_path)

