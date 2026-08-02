import json, os, sys, argparse, torch
from tqdm import tqdm
from transformers import AutoTokenizer
from metrics import make_sums, update_sums, finalise, print_metric_block

p = argparse.ArgumentParser()
p.add_argument("--model_dir", required=True)
p.add_argument("--eval_path", required=True)
p.add_argument("--entity_path", required=True)
p.add_argument("--out_pred", required=True)     # incremental predictions jsonl (resume file)
p.add_argument("--emb_cache", required=True)    # .pt embedding cache (encode once)
p.add_argument("--query_max_length", type=int, default=128)
p.add_argument("--passage_max_length", type=int, default=256)
p.add_argument("--encode_bs", type=int, default=64)
p.add_argument("--topk", type=int, default=200) # store enough preds for @100 + R-Prec
p.add_argument("--chunk", type=int, default=50000)
args = p.parse_args()

DEV = "cuda" if torch.cuda.is_available() else "cpu"
cfg = json.load(open(os.path.join(args.model_dir, "config.json")))
is_bce = "bce" in str(cfg.get("loss_type", ""))
if is_bce:
    from hypencoder_cb.modeling.hypencoder_bce import HypencoderDualEncoderBCE as Enc
else:
    from hypencoder_cb.modeling.hypencoder import HypencoderDualEncoder as Enc
tok = AutoTokenizer.from_pretrained(args.model_dir)
model = Enc.from_pretrained(args.model_dir).to(DEV).eval()

ents = [json.loads(l) for l in open(args.entity_path, encoding="utf-8") if l.strip()]
cuis = [e["cui"] for e in ents]; texts = [e["text"] for e in ents]

# ---- entity embeddings: load cache or encode+save (the expensive part, done once) ----
if os.path.exists(args.emb_cache):
    print("loading cached embeddings...", file=sys.stderr)
    ent_embs = torch.load(args.emb_cache)
else:
    print(f"encoding {len(texts):,} entities (one time)...", file=sys.stderr)
    embs = []
    for s in tqdm(range(0, len(texts), args.encode_bs), file=sys.stderr):
        inp = tok(texts[s:s+args.encode_bs], return_tensors="pt", padding=True,
                  truncation=True, max_length=args.passage_max_length)
        inp = {k: v.to(DEV) for k, v in inp.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            embs.append(model.passage_encoder(**inp).representation.cpu())
    ent_embs = torch.cat(embs, 0)
    torch.save(ent_embs, args.emb_cache)
    print("saved ->", args.emb_cache, file=sys.stderr)

# ---- resumable scoring: skip queries already written ----
done = set()
if os.path.exists(args.out_pred):
    for l in open(args.out_pred):
        if l.strip(): done.add(json.loads(l)["id"])
    print(f"resuming: {len(done)} already scored", file=sys.stderr)

recs = [json.loads(l) for l in open(args.eval_path, encoding="utf-8") if l.strip()]
fout = open(args.out_pred, "a")
for r in tqdm(recs, file=sys.stderr):
    sid = r.get("sentence_id") or r.get("doc_id") or r.get("id")
    if sid in done: continue
    inp = tok([r["text"]], return_tensors="pt", padding=True, truncation=True, max_length=args.query_max_length)
    inp = {k: v.to(DEV) for k, v in inp.items() if k in ("input_ids", "attention_mask")}
    with torch.no_grad():
        qn = model.query_encoder(**inp).representation
        outs = []
        for st in range(0, ent_embs.shape[0], args.chunk):
            ch = ent_embs[st:st+args.chunk].to(DEV)
            outs.append(qn(ch.unsqueeze(1)).squeeze(-1).squeeze(-1).cpu())
        scores = torch.cat(outs)
    idx = torch.topk(scores, min(args.topk, scores.shape[0])).indices.tolist()
    fout.write(json.dumps({"id": sid, "predictions": [cuis[i] for i in idx],
                           "gold_cuis": r.get("gold_cuis", [])}) + "\n")
    fout.flush()
fout.close()

# ---- metrics from the predictions file ----
TOP_KS = [1,5,10,20,50,100]
sums = make_sums(TOP_KS)
for l in open(args.out_pred):
    d = json.loads(l)
    update_sums(sums, d["predictions"], set(d["gold_cuis"]), TOP_KS)
print_metric_block(finalise(sums), TOP_KS, title="FULL-UMLS (resumable)")