import json, re, statistics as st
RAW = "data/raw/wikimed/WikiMed.json"
OUT = "data/processed/wikimed/test.jsonl"
IDX = "data/processed/entities/canonical_enriched.jsonl"

idx = {json.loads(l)["cui"] for l in open(IDX)}
boundary = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\'])|\n+')
def split_sents(t):
    spans=[]; start=0
    for m in boundary.finditer(t):
        spans.append((start, m.start())); start=m.end()
    spans.append((start, len(t)))
    return [(s,e) for s,e in spans if e>s]

n_docs=n_sent=0; gold_sizes=[]
raw_cuis=0; inidx_cuis=0
with open(RAW) as f, open(OUT,"w") as out:
    for line in f:
        d=json.loads(line)
        if d.get("split")!="test": continue
        n_docs+=1
        text=d["text"]; sents=split_sents(text)
        buckets={}
        for m in d["mentions"]:
            raw_cuis+=1
            if m["link_id"] in idx: inidx_cuis+=1
            so=m["start_offset"]
            for i,(s,e) in enumerate(sents):
                if s<=so<e: buckets.setdefault(i,set()).add(m["link_id"]); break
        for i,cuis in buckets.items():
            cuis={c for c in cuis if c in idx}      # keep only in-index gold
            if not cuis: continue
            s,e=sents[i]; sent=text[s:e].strip()
            if not sent: continue
            n_sent+=1; gold_sizes.append(len(cuis))
            out.write(json.dumps({"doc_id":f"{d['_id']}_s{i}","text":sent,
                                  "gold_cuis":sorted(cuis)})+"\n")
print(f"test docs {n_docs} | mentions {raw_cuis}, in-index {inidx_cuis} "
      f"({100*inidx_cuis/max(raw_cuis,1):.1f}% coverage)")
print(f"sentences kept (>=1 in-index gold): {n_sent} | "
      f"avg gold/sent {st.mean(gold_sizes):.2f}, median {sorted(gold_sizes)[len(gold_sizes)//2]}, "
      f">=2 gold {100*sum(g>=2 for g in gold_sizes)/len(gold_sizes):.0f}%")
