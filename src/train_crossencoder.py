#!/usr/bin/env python3
"""Cross-encoder reranker. Pair=(marked sentence, candidate concept text).
Pointwise BCE, RANDOM negatives (!= gold), bf16. Run from src/."""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

p = argparse.ArgumentParser()
p.add_argument("--mention_train", required=True)
p.add_argument("--mention_dev", required=True)
p.add_argument("--rankings_dev", required=True)
p.add_argument("--entity_path", required=True)
p.add_argument("--output_dir", required=True)
p.add_argument("--experiment_name", required=True)
p.add_argument("--backbone", default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")
p.add_argument("--topk", type=int, default=64)
p.add_argument("--num_neg", type=int, default=15)
p.add_argument("--max_length", type=int, default=256)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--warmup_ratio", type=float, default=0.1)
p.add_argument("--max_train_mentions", type=int, default=None)
p.add_argument("--dev_eval_size", type=int, default=5000)
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
random.seed(args.seed); torch.manual_seed(args.seed)
def load_jsonl(pth): return [json.loads(l) for l in open(pth,encoding="utf-8") if l.strip()]

CAND_KEYS=("ranked","candidates","ranking","predictions","cuis","pred")
def extract_cuis(rec):
    for k in CAND_KEYS:
        v=rec.get(k)
        if isinstance(v,list):
            out=[]
            for x in v:
                if isinstance(x,str): out.append(x)
                elif isinstance(x,(list,tuple)) and x: out.append(x[0])
                elif isinstance(x,dict): out.append(x.get("cui") or x.get("id"))
            return [c for c in out if c]
    return []
def mid(rec): return rec.get("mention_id") or f'{rec.get("sentence_id")}_{rec.get("mention_text","")}'
def marked(rec): return rec.get("marked_text") or rec.get("text")

ent={r["cui"]: r["text"] for r in load_jsonl(args.entity_path)}
all_cuis=list(ent.keys())
rank_dv={mid(r): extract_cuis(r) for r in load_jsonl(args.rankings_dev)}

def build_train(mentions):
    ex=[]
    for m in mentions:
        gold=m.get("gold_cui")
        if not gold or gold not in ent: continue
        q=marked(m)
        ex.append((q, ent[gold], 1.0))
        negs=[c for c in random.sample(all_cuis, args.num_neg+5) if c!=gold][:args.num_neg]
        for n in negs: ex.append((q, ent[n], 0.0))
    random.shuffle(ex); return ex

men_tr=load_jsonl(args.mention_train)
if args.max_train_mentions: men_tr=men_tr[:args.max_train_mentions]
men_dv=load_jsonl(args.mention_dev)
men_dv=random.sample(men_dv, min(args.dev_eval_size, len(men_dv)))
train_ex=build_train(men_tr)
print(f"train pairs: {len(train_ex):,}  (from {len(men_tr):,} mentions) | dev eval on {len(men_dv):,}")

tok=AutoTokenizer.from_pretrained(args.backbone)
specials=[t for t in ["[START]","[END]"] if tok.convert_tokens_to_ids(t)==tok.unk_token_id]
if specials: tok.add_special_tokens({"additional_special_tokens":specials})

class DS(Dataset):
    def __init__(s,ex): s.ex=ex
    def __len__(s): return len(s.ex)
    def __getitem__(s,i): return s.ex[i]
def collate(b):
    enc=tok([x[0] for x in b],[x[1] for x in b],padding=True,truncation=True,max_length=args.max_length,return_tensors="pt")
    enc["labels"]=torch.tensor([x[2] for x in b]); return enc

model=AutoModelForSequenceClassification.from_pretrained(args.backbone, num_labels=1).to(DEVICE)
if specials: model.resize_token_embeddings(len(tok))
lossf=nn.BCEWithLogitsLoss()
loader=DataLoader(DS(train_ex),batch_size=args.batch_size,shuffle=True,collate_fn=collate,drop_last=True)
opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
total=len(loader)*args.epochs
sched=get_linear_schedule_with_warmup(opt,int(args.warmup_ratio*total),total)
AMP=torch.cuda.is_available()

@torch.no_grad()
def score_pairs(q, texts, bs=128):
    model.eval(); out=[]
    for s in range(0,len(texts),bs):
        c=texts[s:s+bs]
        enc=tok([q]*len(c),c,padding=True,truncation=True,max_length=args.max_length,return_tensors="pt").to(DEVICE)
        out.append(model(**enc).logits.squeeze(-1).float().cpu())
    return torch.cat(out) if out else torch.tensor([])

@torch.no_grad()
def evaluate(mentions, rankings):
    a1=0.0; mrr=0.0; n=0
    for m in tqdm(mentions, desc="dev", file=sys.stderr):
        gold=m.get("gold_cui"); i=mid(m); n+=1
        cands=[c for c in rankings.get(i,[])[:args.topk] if c in ent]
        if not gold or gold not in cands: continue
        sc=score_pairs(marked(m),[ent[c] for c in cands])
        order=[cands[j] for j in torch.argsort(sc,descending=True).tolist()]
        r=order.index(gold)+1; a1+=(r==1); mrr+=1.0/r
    return a1/n, mrr/n

MD=Path(args.output_dir)/"models"/args.experiment_name; MD.mkdir(parents=True,exist_ok=True); best=-1.0
for ep in range(args.epochs):
    model.train(); tot=0.0
    for enc in tqdm(loader, desc=f"epoch {ep+1}", file=sys.stderr):
        y=enc.pop("labels").to(DEVICE); enc={k:v.to(DEVICE) for k,v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            loss=lossf(model(**enc).logits.squeeze(-1), y)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); sched.step(); opt.zero_grad(); tot+=loss.item()
    a1,mrr=evaluate(men_dv, rank_dv)
    print(f"epoch {ep+1}: loss {tot/len(loader):.4f} | dev acc@1 {a1:.4f} | dev MRR {mrr:.4f}")
    if a1>best:
        best=a1; model.save_pretrained(MD); tok.save_pretrained(MD)
        print(f"  *** new best acc@1 {best:.4f} -> saved")
print(f"best dev acc@1 {best:.4f} -> {MD}")
#!/usr/bin/env python3
"""Cross-encoder reranker. Pair=(marked sentence, candidate concept text).
Pointwise BCE, RANDOM negatives (!= gold), bf16. Run from src/."""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

p = argparse.ArgumentParser()
p.add_argument("--mention_train", required=True)
p.add_argument("--mention_dev", required=True)
p.add_argument("--rankings_dev", required=True)
p.add_argument("--entity_path", required=True)
p.add_argument("--output_dir", required=True)
p.add_argument("--experiment_name", required=True)
p.add_argument("--backbone", default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")
p.add_argument("--topk", type=int, default=64)
p.add_argument("--num_neg", type=int, default=15)
p.add_argument("--max_length", type=int, default=256)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--warmup_ratio", type=float, default=0.1)
p.add_argument("--max_train_mentions", type=int, default=None)
p.add_argument("--dev_eval_size", type=int, default=5000)
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
random.seed(args.seed); torch.manual_seed(args.seed)
def load_jsonl(pth): return [json.loads(l) for l in open(pth,encoding="utf-8") if l.strip()]

CAND_KEYS=("ranked","candidates","ranking","predictions","cuis","pred")
def extract_cuis(rec):
    for k in CAND_KEYS:
        v=rec.get(k)
        if isinstance(v,list):
            out=[]
            for x in v:
                if isinstance(x,str): out.append(x)
                elif isinstance(x,(list,tuple)) and x: out.append(x[0])
                elif isinstance(x,dict): out.append(x.get("cui") or x.get("id"))
            return [c for c in out if c]
    return []
def mid(rec): return rec.get("mention_id") or f'{rec.get("sentence_id")}_{rec.get("mention_text","")}'
def marked(rec): return rec.get("marked_text") or rec.get("text")

ent={r["cui"]: r["text"] for r in load_jsonl(args.entity_path)}
all_cuis=list(ent.keys())
rank_dv={mid(r): extract_cuis(r) for r in load_jsonl(args.rankings_dev)}

def build_train(mentions):
    ex=[]
    for m in mentions:
        gold=m.get("gold_cui")
        if not gold or gold not in ent: continue
        q=marked(m)
        ex.append((q, ent[gold], 1.0))
        negs=[c for c in random.sample(all_cuis, args.num_neg+5) if c!=gold][:args.num_neg]
        for n in negs: ex.append((q, ent[n], 0.0))
    random.shuffle(ex); return ex

men_tr=load_jsonl(args.mention_train)
if args.max_train_mentions: men_tr=men_tr[:args.max_train_mentions]
men_dv=load_jsonl(args.mention_dev)
men_dv=random.sample(men_dv, min(args.dev_eval_size, len(men_dv)))
train_ex=build_train(men_tr)
print(f"train pairs: {len(train_ex):,}  (from {len(men_tr):,} mentions) | dev eval on {len(men_dv):,}")

tok=AutoTokenizer.from_pretrained(args.backbone)
specials=[t for t in ["[START]","[END]"] if tok.convert_tokens_to_ids(t)==tok.unk_token_id]
if specials: tok.add_special_tokens({"additional_special_tokens":specials})

class DS(Dataset):
    def __init__(s,ex): s.ex=ex
    def __len__(s): return len(s.ex)
    def __getitem__(s,i): return s.ex[i]
def collate(b):
    enc=tok([x[0] for x in b],[x[1] for x in b],padding=True,truncation=True,max_length=args.max_length,return_tensors="pt")
    enc["labels"]=torch.tensor([x[2] for x in b]); return enc

model=AutoModelForSequenceClassification.from_pretrained(args.backbone, num_labels=1).to(DEVICE)
if specials: model.resize_token_embeddings(len(tok))
lossf=nn.BCEWithLogitsLoss()
loader=DataLoader(DS(train_ex),batch_size=args.batch_size,shuffle=True,collate_fn=collate,drop_last=True)
opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
total=len(loader)*args.epochs
sched=get_linear_schedule_with_warmup(opt,int(args.warmup_ratio*total),total)
AMP=torch.cuda.is_available()

@torch.no_grad()
def score_pairs(q, texts, bs=128):
    model.eval(); out=[]
    for s in range(0,len(texts),bs):
        c=texts[s:s+bs]
        enc=tok([q]*len(c),c,padding=True,truncation=True,max_length=args.max_length,return_tensors="pt").to(DEVICE)
        out.append(model(**enc).logits.squeeze(-1).float().cpu())
    return torch.cat(out) if out else torch.tensor([])

@torch.no_grad()
def evaluate(mentions, rankings):
    a1=0.0; mrr=0.0; n=0
    for m in tqdm(mentions, desc="dev", file=sys.stderr):
        gold=m.get("gold_cui"); i=mid(m); n+=1
        cands=[c for c in rankings.get(i,[])[:args.topk] if c in ent]
        if not gold or gold not in cands: continue
        sc=score_pairs(marked(m),[ent[c] for c in cands])
        order=[cands[j] for j in torch.argsort(sc,descending=True).tolist()]
        r=order.index(gold)+1; a1+=(r==1); mrr+=1.0/r
    return a1/n, mrr/n

MD=Path(args.output_dir)/"models"/args.experiment_name; MD.mkdir(parents=True,exist_ok=True); best=-1.0
for ep in range(args.epochs):
    model.train(); tot=0.0
    for enc in tqdm(loader, desc=f"epoch {ep+1}", file=sys.stderr):
        y=enc.pop("labels").to(DEVICE); enc={k:v.to(DEVICE) for k,v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            loss=lossf(model(**enc).logits.squeeze(-1), y)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); sched.step(); opt.zero_grad(); tot+=loss.item()
    a1,mrr=evaluate(men_dv, rank_dv)
    print(f"epoch {ep+1}: loss {tot/len(loader):.4f} | dev acc@1 {a1:.4f} | dev MRR {mrr:.4f}")
    if a1>best:
        best=a1; model.save_pretrained(MD); tok.save_pretrained(MD)
        print(f"  *** new best acc@1 {best:.4f} -> saved")
print(f"best dev acc@1 {best:.4f} -> {MD}")
