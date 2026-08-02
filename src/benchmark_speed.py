#!/usr/bin/env python3
"""Speed/efficiency benchmark for retrieval systems (HypLink, bi-encoder,
ColBERT, single-vec ColBERT). Measures index build time, index memory, and
per-query latency/throughput on a fixed set of test sentences."""
import argparse, json, sys, time
import torch

p = argparse.ArgumentParser()
p.add_argument("--model_type", required=True,
               choices=["hyplink", "biencoder", "colbert", "singlevec"])
p.add_argument("--checkpoint", help="colbert-family .pt checkpoint")
p.add_argument("--model_dir", help="hyplink model dir (HypencoderDualEncoder)")
p.add_argument("--eval_path", required=True)
p.add_argument("--entity_path", required=True)
p.add_argument("--backbone", default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")
p.add_argument("--dim", type=int, default=768)
p.add_argument("--n_queries", type=int, default=500)
p.add_argument("--warmup", type=int, default=20)
p.add_argument("--query_maxlen", type=int, default=128)
p.add_argument("--passage_maxlen", type=int, default=256)
p.add_argument("--label", default="")
args = p.parse_args()

DEV = "cuda"
def load_jsonl(path): return [json.loads(l) for l in open(path) if l.strip()]

recs = load_jsonl(args.eval_path)[:args.n_queries + args.warmup]
ents = load_jsonl(args.entity_path)
ent_texts = [e["text"] for e in ents]
print(f"[{args.model_type}] queries={len(recs)}  concepts={len(ents):,}", file=sys.stderr)

def sync(): torch.cuda.synchronize()

# ---------------- model loading ----------------
if args.model_type == "hyplink":
    from transformers import AutoTokenizer
    from hypencoder_cb.modeling.hypencoder import HypencoderDualEncoder
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = HypencoderDualEncoder.from_pretrained(args.model_dir).to(DEV).eval()
    PASSAGE_MAX_LENGTH = args.passage_maxlen
    QUERY_MAX_LENGTH = args.query_maxlen

    @torch.no_grad()
    def build_index():
        embs = []
        for st in range(0, len(ent_texts), 128):
            b = tok(ent_texts[st:st+128], return_tensors="pt", padding=True,
                    truncation=True, max_length=PASSAGE_MAX_LENGTH)
            b = {k: v.to(DEV) for k, v in b.items()}
            emb = model.passage_encoder(input_ids=b["input_ids"],
                                        attention_mask=b["attention_mask"]).representation
            embs.append(emb.cpu())
        return torch.cat(embs), None

    @torch.no_grad()
    def score_one(text, idx, msk):
        b = tok([text], return_tensors="pt", padding=True, truncation=True,
                max_length=QUERY_MAX_LENGTH)
        b = {k: v.to(DEV) for k, v in b.items()}
        q_net = model.query_encoder(input_ids=b["input_ids"],
                                    attention_mask=b["attention_mask"]).representation
        outs = []
        for st in range(0, idx.shape[0], 50000):
            ch = idx[st:st+50000].to(DEV)
            outs.append(q_net(ch.unsqueeze(1)).squeeze(-1).squeeze(-1))
        return torch.cat(outs)
else:
    import torch.nn.functional as F
    from colbert_scorer import ColBERTScorer
    from colbert_singlevec_scorer import SingleVecColBERTScorer
    class BiEncoder(ColBERTScorer):
        def _pool(self, texts, marker_id, maxlen, is_query):
            emb, keep = self._encode(texts, marker_id, maxlen, is_query)
            keepf = keep.unsqueeze(-1).float()
            return F.normalize((emb*keepf).sum(1)/keepf.sum(1).clamp(min=1.0), dim=-1)
        def encode_query_vec(self, t): return self._pool(t, self.Q_marker_id, self.query_maxlen, True)
        def encode_doc_vec(self, t):   return self._pool(t, self.D_marker_id, self.doc_maxlen, False)
    C = {"colbert": ColBERTScorer, "singlevec": SingleVecColBERTScorer,
         "biencoder": BiEncoder}[args.model_type]
    model = C(backbone=args.backbone, dim=args.dim,
              query_maxlen=args.query_maxlen, doc_maxlen=args.passage_maxlen,
              mask_augment=False).to(DEV)
    model.load_state_dict(torch.load(args.checkpoint, map_location=DEV))
    model.eval()

    @torch.no_grad()
    def build_index():
        if args.model_type == "colbert":
            vecs, msks = [], []
            L = args.passage_maxlen
            for s in range(0, len(ent_texts), 128):
                D, Dm = model.encode_doc(ent_texts[s:s+128])
                # pad token dim to fixed L
                if D.shape[1] < L:
                    pad = L - D.shape[1]
                    D = torch.nn.functional.pad(D, (0,0,0,pad))
                    Dm = torch.nn.functional.pad(Dm, (0,pad))
                vecs.append(D[:, :L].half().cpu()); msks.append(Dm[:, :L].cpu())
            return torch.cat(vecs), torch.cat(msks)
        enc = model.encode_doc_single if args.model_type == "singlevec" else model.encode_doc_vec
        vecs = []
        for s in range(0, len(ent_texts), 128):
            vecs.append(enc(ent_texts[s:s+128]).half().cpu())
        return torch.cat(vecs), None

    @torch.no_grad()
    def score_one(text, idx, msk):
        if args.model_type == "colbert":
            Q, Qm = model.encode_query([text]); Q = Q[0][Qm[0].bool()].float(); out = []
            for s in range(0, idx.shape[0], 8192):
                D = idx[s:s+8192].to(DEV).float(); Dm = msk[s:s+8192].to(DEV)
                out.append(ColBERTScorer.maxsim(Q, None, D, Dm))
            return torch.cat(out)
        if args.model_type == "singlevec":
            Q, Qm = model.encode_query([text]); Q = Q[0][Qm[0].bool()].float(); out = []
            for s in range(0, idx.shape[0], 200000):
                D = idx[s:s+200000].to(DEV).float()
                out.append(SingleVecColBERTScorer.asym_score(Q, D, "max", 1))
            return torch.cat(out)
        qv = model.encode_query_vec([text])[0].float()
        return idx.to(DEV).float() @ qv

# ---------------- index build timing ----------------
sync(); t0 = time.time()
idx, msk = build_index()
sync(); build_s = time.time() - t0
idx_gb = idx.element_size() * idx.nelement() / 1e9
if msk is not None:
    idx_gb += msk.element_size() * msk.nelement() / 1e9

# ---------------- query timing ----------------
# warmup
for r in recs[:args.warmup]:
    _ = score_one(r["text"], idx, msk); sync()

lat = []
sync(); tq0 = time.time()
for r in recs[args.warmup:args.warmup + args.n_queries]:
    sync(); s = time.time()
    _ = score_one(r["text"], idx, msk)
    sync(); lat.append((time.time() - s) * 1000)
tq_total = time.time() - tq0

lat.sort()
n = len(lat)
print("\n" + "=" * 60)
print(f"BENCHMARK: {args.label or args.model_type}  ({len(ents):,} concepts)")
print("=" * 60)
print(f"  Index build time     : {build_s:8.1f} s")
print(f"  Index memory         : {idx_gb:8.3f} GB")
print(f"  Query latency median : {lat[n//2]:8.2f} ms")
print(f"  Query latency p90    : {lat[int(n*0.9)]:8.2f} ms")
print(f"  Throughput           : {args.n_queries / tq_total:8.2f} queries/sec")
print(f"  (n={args.n_queries} queries, {args.warmup} warmup)")
