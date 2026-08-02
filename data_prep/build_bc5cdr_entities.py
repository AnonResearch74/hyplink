#!/usr/bin/env python3
import argparse, json, os

p = argparse.ArgumentParser()
p.add_argument("--medic_tsv",   default="data/raw/medic/CTD_diseases.tsv")
p.add_argument("--chem_tsv",    default="data/raw/ctd_chem/CTD_chemicals.tsv")
p.add_argument("--output_path", default="data/processed/bc5cdr/entities.jsonl")
args = p.parse_args()
os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

def strip_prefix(s): return s.split(":", 1)[1] if ":" in s else s

def parse_tsv(path, kind, name_idx, id_idx, def_idx, syn_idxs):
    out, seen, n_rows = [], set(), 0
    for line in open(path):
        if line.startswith("#") or not line.strip(): continue
        cols = line.rstrip("\n").split("\t"); n_rows += 1
        needed = max([name_idx, id_idx, def_idx] + syn_idxs)
        if len(cols) <= needed: continue
        name = cols[name_idx].strip()
        raw_id = cols[id_idx].strip()
        definition = cols[def_idx].strip()
        synonyms = []
        for i in syn_idxs:
            synonyms.extend(s.strip() for s in cols[i].split("|") if s.strip())
        cui = strip_prefix(raw_id)
        if not cui or cui in seen: continue
        seen.add(cui)
        text_parts = [name] + synonyms
        if definition: text_parts.append(definition)
        out.append({"cui": cui, "text": " | ".join(text_parts),
                    "canonical_name": name, "synonyms": synonyms,
                    "definition": definition, "kb_source": kind, "raw_id": raw_id})
    return out, n_rows

medic, mr = parse_tsv(args.medic_tsv, "MEDIC",   name_idx=0, id_idx=1, def_idx=3, syn_idxs=[7])
chem,  cr = parse_tsv(args.chem_tsv,  "CTD_CHEM", name_idx=0, id_idx=1, def_idx=7, syn_idxs=[11, 12])

merged = {}
for e in medic + chem:
    if e["cui"] not in merged: merged[e["cui"]] = e

with open(args.output_path, "w") as fout:
    for e in merged.values(): fout.write(json.dumps(e) + "\n")

print(f"MEDIC:    {len(medic):,} entities (from {mr} rows)")
print(f"CTD-chem: {len(chem):,} entities (from {cr} rows)")
print(f"Combined (deduped by CUI): {len(merged):,} entities → {args.output_path}")
