import json, argparse, spacy
from scispacy.abbreviation import AbbreviationDetector
from scispacy.linking import EntityLinker

ap = argparse.ArgumentParser()
ap.add_argument("--eval_path", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--index_path", default="data/processed/entities/canonical_enriched.jsonl")
ap.add_argument("--restrict_index", action="store_true",
                help="keep only predicted CUIs present in the HypLink index")
ap.add_argument("--kmax", type=int, default=100)
args = ap.parse_args()

idx = {json.loads(l)["cui"] for l in open(args.index_path)} if args.restrict_index else None

nlp = spacy.load("en_core_sci_lg")
nlp.add_pipe("abbreviation_detector")
nlp.add_pipe("scispacy_linker",
            config={"resolve_abbreviations": True, "linker_name": "umls",
                    "threshold": 0.3, "max_entities_per_mention": 10})

def metrics(pred_ranked, gold):
    gold = set(gold); n = len(gold)
    def rec_at(k): return len(gold & set(pred_ranked[:k]))/n if n else 0.0
    # R-Precision = recall at |gold|
    rprec = rec_at(n)
    hit = {k: 1.0 if gold & set(pred_ranked[:k]) else 0.0 for k in (1,5,10)}
    mrr = 0.0
    for r,c in enumerate(pred_ranked,1):
        if c in gold: mrr = 1.0/r; break
    return rprec, {k:rec_at(k) for k in (1,5,10,20,50,100)}, hit, mrr

import statistics as st
R=[]; Rec={k:[] for k in (1,5,10,20,50,100)}; H={1:[],5:[],10:[]}; M=[]
preds_out=[]
for line in open(args.eval_path):
    d=json.loads(line); doc=nlp(d["text"])
    scored={}
    for ent in doc.ents:
        for cui,score in ent._.kb_ents:
            if idx is not None and cui not in idx: continue
            if score>scored.get(cui,-1): scored[cui]=score
    ranked=[c for c,_ in sorted(scored.items(), key=lambda x:-x[1])][:args.kmax]
    rprec,rec,hit,mrr=metrics(ranked, d["gold_cuis"])
    R.append(rprec); M.append(mrr)
    for k in Rec: Rec[k].append(rec[k])
    for k in H: H[k].append(hit[k])
    preds_out.append({"doc_id":d.get("doc_id"),"pred":ranked,"gold":d["gold_cuis"]})
json.dump(preds_out, open(args.out,"w"))
print(f"n={len(R)}")
print(f"R-Precision {st.mean(R):.4f} | MRR {st.mean(M):.4f}")
print("Hit@  ", {k:round(st.mean(v),4) for k,v in H.items()})
print("Recall", {k:round(st.mean(v),4) for k,v in Rec.items()})
