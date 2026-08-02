import json, os
# UMLS index the models know (34,724 CUIs)
idx = {json.loads(l)["cui"] for l in open("data/processed/entities/canonical_enriched.jsonl")}
mesh2cui = json.load(open("data/processed/bc5cdr_umls/mesh2cui.json"))
os.makedirs("data/processed/bc5cdr_umls", exist_ok=True)
for split in ["test", "dev", "train"]:
    src = f"data/processed/bc5cdr/{split}.jsonl"
    if not os.path.exists(src): continue
    out = f"data/processed/bc5cdr_umls/{split}.jsonl"
    n_docs=n_mesh=n_mesh_mapped=n_kept_docs=n_inidx_gold=drop=0
    with open(out, "w") as fout:
        for line in open(src):
            d = json.loads(line); n_docs += 1
            gold = set()
            for mesh in d["gold_cuis"]:
                n_mesh += 1
                cuis = mesh2cui.get(mesh, [])
                if cuis: n_mesh_mapped += 1
                gold.update(c for c in cuis if c in idx)
            if gold:
                n_kept_docs += 1; n_inidx_gold += len(gold)
                fout.write(json.dumps({"doc_id": d["doc_id"], "text": d["text"],
                                       "gold_cuis": sorted(gold)}) + "\n")
            else:
                drop += 1
    print(f"{split}: {n_docs} docs | MeSH gold {n_mesh}, mapped-to-any-CUI "
          f"{n_mesh_mapped} ({100*n_mesh_mapped/max(n_mesh,1):.1f}%) | "
          f"docs kept {n_kept_docs}, dropped(no in-index gold) {drop} | "
          f"avg in-index gold/doc {n_inidx_gold/max(n_kept_docs,1):.2f}")
