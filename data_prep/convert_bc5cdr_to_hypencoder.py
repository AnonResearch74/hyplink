#!/usr/bin/env python3
import argparse, json, os
from bioc import biocxml

p = argparse.ArgumentParser()
p.add_argument("--xml_dir", default="data/raw/bc5cdr/CDR_Data/CDR.Corpus.v010516")
p.add_argument("--out_dir", default="data/processed/bc5cdr")
args = p.parse_args()

splits = {"train": "CDR_TrainingSet.BioC.xml",
          "dev":   "CDR_DevelopmentSet.BioC.xml",
          "test":  "CDR_TestSet.BioC.xml"}
os.makedirs(args.out_dir, exist_ok=True)
KEEP = {"Disease", "Chemical"}

for split, fname in splits.items():
    with open(os.path.join(args.xml_dir, fname)) as f:
        coll = biocxml.load(f)
    n_docs = n_anns = n_dropped = n_gold = no_gold = 0
    with open(os.path.join(args.out_dir, f"{split}.jsonl"), "w") as fout:
        for doc in coll.documents:
            text = " ".join(p.text for p in doc.passages if p.text)
            gold = set()
            for passage in doc.passages:
                for ann in passage.annotations:
                    if ann.infons.get("type") not in KEEP:
                        continue
                    n_anns += 1
                    mesh = ann.infons.get("MESH", "")
                    if not mesh or mesh == "-1":
                        n_dropped += 1; continue
                    for c in mesh.split("|"):
                        c = c.strip()
                        if c and c != "-1":
                            gold.add(c)
            if not gold:
                no_gold += 1; continue
            fout.write(json.dumps({"doc_id": str(doc.id), "text": text,
                                   "gold_cuis": sorted(gold)}) + "\n")
            n_docs += 1; n_gold += len(gold)
    print(f"  {split:5s}: {n_docs:>4d} docs, {n_anns:>5d} anns "
          f"({n_dropped} dropped as -1), {no_gold} skipped (no gold), "
          f"avg gold/doc = {n_gold/max(n_docs,1):.1f}")
