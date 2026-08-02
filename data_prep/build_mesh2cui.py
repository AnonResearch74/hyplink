import json, os
MRCONSO = "data/raw/umls/MRCONSO.RRF"
OUT = "data/processed/bc5cdr_umls/mesh2cui.json"
# MRCONSO columns: 0=CUI ... 11=SAB 13=CODE
m = {}
with open(MRCONSO, encoding="utf-8") as f:
    for line in f:
        p = line.split("|")
        if len(p) < 14: continue
        cui, sab, code = p[0], p[11], p[13]
        if sab != "MSH" or not code: continue
        m.setdefault(code, set()).add(cui)
m = {k: sorted(v) for k, v in m.items()}
json.dump(m, open(OUT, "w"))
print("MeSH codes mapped:", len(m))
