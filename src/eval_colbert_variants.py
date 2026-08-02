#!/usr/bin/env python3
"""eval_colbert_variants.py — test-set evaluation for saved ColBERT,
single-vector ColBERT, and bi-encoder checkpoints (all built on ColBERTScorer).
Run from src/."""
import argparse, json, sys
import torch, torch.nn.functional as F
from tqdm import tqdm
from colbert_scorer import ColBERTScorer
from colbert_singlevec_scorer import SingleVecColBERTScorer
from metrics import make_sums, update_sums, finalise, print_metric_block, print_definitions

p=argparse.ArgumentParser()
p.add_argument("--model_type", required=True, choices=["colbert","singlevec","biencoder"])
p.add_argument("--checkpoint", required=True)
p.add_argument("--eval_path", required=True)
p.add_argument("--entity_path", required=True)
p.add_argument("--backbone", default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")
p.add_argument("--dim", type=int, default=128)
p.add_argument("--query_maxlen", type=int, default=128)
p.add_argument("--doc_maxlen", type=int, default=64)
p.add_argument("--no_mask_augment", action="store_true")
p.add_argument("--agg", default="max", choices=["max","topk"])
p.add_argument("--topk", type=int, default=4)
p.add_argument("--label", default="")
args=p.parse_args()

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
TOP_KS=[1,5,10,20,50,100]
def load_jsonl(x): return [json.loads(l) for l in open(x,encoding="utf-8") if l.strip()]

class BiEncoder(ColBERTScorer):
    def _pool(self, texts, marker_id, maxlen, is_query):
        emb, keep = self._encode(texts, marker_id, maxlen, is_query)
        keepf=keep.unsqueeze(-1).float()
        return F.normalize((emb*keepf).sum(1)/keepf.sum(1).clamp(min=1.0), dim=-1)
    def encode_query_vec(self,t): return self._pool(t,self.Q_marker_id,self.query_maxlen,True)
    def encode_doc_vec(self,t):   return self._pool(t,self.D_marker_id,self.doc_maxlen,False)

C={"colbert":ColBERTScorer,"singlevec":SingleVecColBERTScorer,"biencoder":BiEncoder}[args.model_type]
model=C(backbone=args.backbone, dim=args.dim, query_maxlen=args.query_maxlen,
        doc_maxlen=args.doc_maxlen, mask_augment=not args.no_mask_augment).to(DEVICE)
model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE)); model.eval()

ents=load_jsonl(args.entity_path); cuis=[r["cui"] for r in ents]; texts=[r["text"] for r in ents]
recs=load_jsonl(args.eval_path)
print(f"  Eval {len(recs):,} | Concepts {len(ents):,}")

@torch.no_grad()
def build_index(bs=256):
    if args.model_type=="colbert":
        bags,masks=[],[]
        for s in tqdm(range(0,len(texts),bs),desc="Index",file=sys.stderr):
            D,Dm=model.encode_doc(texts[s:s+bs])
            pad=args.doc_maxlen-D.shape[1]
            if pad>0: D=F.pad(D,(0,0,0,pad)); Dm=F.pad(Dm,(0,pad))
            bags.append(D.half().cpu()); masks.append(Dm.cpu())
        return torch.cat(bags), torch.cat(masks)
    enc = model.encode_doc_single if args.model_type=="singlevec" else model.encode_doc_vec
    vecs=[]
    for s in tqdm(range(0,len(texts),bs),desc="Index",file=sys.stderr):
        vecs.append(enc(texts[s:s+bs]).half().cpu())
    return torch.cat(vecs), None

@torch.no_grad()
def score_all(q, idx, msk):
    if args.model_type=="colbert":
        Q,Qm=model.encode_query([q]); Q=Q[0][Qm[0].bool()].float(); out=[]
        for s in range(0,idx.shape[0],8192):
            D=idx[s:s+8192].to(DEVICE).float(); Dm=msk[s:s+8192].to(DEVICE)
            out.append(ColBERTScorer.maxsim(Q,None,D,Dm).cpu())
        return torch.cat(out)
    if args.model_type=="singlevec":
        Q,Qm=model.encode_query([q]); Q=Q[0][Qm[0].bool()].float(); out=[]
        for s in range(0,idx.shape[0],200000):
            D=idx[s:s+200000].to(DEVICE).float()
            out.append(SingleVecColBERTScorer.asym_score(Q,D,args.agg,args.topk).cpu())
        return torch.cat(out)
    qv=model.encode_query_vec([q])[0].float().cpu()
    return idx.float()@qv

idx,msk=build_index()
sums=make_sums(TOP_KS)
for r in tqdm(recs,desc="Eval",file=sys.stderr):
    sc=score_all(r["text"],idx,msk)
    ranked=[cuis[i] for i in torch.argsort(sc,descending=True)[:100].tolist()]
    update_sums(sums,ranked,set(r.get("gold_cuis",[])),TOP_KS)
print_definitions()
print_metric_block(finalise(sums),TOP_KS,title=f"TEST {args.label or args.model_type}")
