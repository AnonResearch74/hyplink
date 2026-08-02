# src/build_full_umls_entities.py — MRCONSO+MRDEF+MRSTY -> enriched {cui,text} JSONL
import json, sys
from collections import defaultdict

META = "2017AA-full/output/2017AA/META"
OUT  = "data/processed/entities/full_umls_2017AA.jsonl"
MAX_SYN = 20   # cap synonyms so concept text stays reasonable

# --- MRSTY: cui -> [semantic type names] ---
print("MRSTY...", file=sys.stderr)
types = defaultdict(list)
for line in open(META+"/MRSTY.RRF", encoding="utf-8"):
    f = line.split("|")            # CUI|TUI|STN|STY|...
    types[f[0]].append(f[3])

# --- MRDEF: cui -> one definition ---
print("MRDEF...", file=sys.stderr)
defs = {}
for line in open(META+"/MRDEF.RRF", encoding="utf-8"):
    f = line.split("|")            # CUI|AUI|ATUI|SATUI|SAB|DEF|...
    if f[0] not in defs:
        defs[f[0]] = f[5]

# --- MRCONSO: cui -> canonical name + synonyms (English) ---
print("MRCONSO...", file=sys.stderr)
names = defaultdict(list)          # cui -> [(ispref, str)]
for line in open(META+"/MRCONSO.RRF", encoding="utf-8"):
    f = line.split("|")            # CUI|LAT|TS|LUI|STT|SUI|ISPREF|AUI|...|SAB|TTY|CODE|STR|...
    if f[1] != "ENG":              # English only
        continue
    if f[16] in ("O", "E"):        # skip obsolete/suppressible atoms
        continue
    names[f[0]].append((f[6], f[14]))   # (ISPREF, STR)

# --- write enriched entities ---
print(f"writing {len(names):,} concepts...", file=sys.stderr)
n = 0
with open(OUT, "w", encoding="utf-8") as fout:
    for cui, atoms in names.items():
        pref = [s for isp, s in atoms if isp == "Y"]
        canonical = pref[0] if pref else atoms[0][1]
        syns = list(dict.fromkeys(s for _, s in atoms if s != canonical))[:MAX_SYN]
        sty  = list(dict.fromkeys(types.get(cui, [])))
        definition = defs.get(cui, "")
        parts = [canonical] + syns + sty + ([definition] if definition else [])
        fout.write(json.dumps({
            "cui": cui,
            "text": " | ".join(parts),
            "canonical_name": canonical,
            "synonyms": syns,
            "semantic_types": sty,
            "definition": definition,
        }, ensure_ascii=False) + "\n")
        n += 1
print(f"wrote {n:,} -> {OUT}", file=sys.stderr)