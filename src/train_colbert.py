#!/usr/bin/env python3
"""
train_colbert.py — ColBERT (late-interaction) baseline for MedMentions EL.
Matched to train_2.py: same data, same negatives, same metrics. Only the
scorer differs (MaxSim over token bags instead of Hypencoder q-net / dot product).
Run from src/ like train_2.py.
"""
from __future__ import annotations
import argparse, copy, json, math, random, sys
from pathlib import Path
from typing import Dict, List
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from colbert_scorer import ColBERTScorer
from metrics import (make_sums, update_sums, finalise, print_metric_block,
                     print_definitions, metrics_to_wandb_dict)

p = argparse.ArgumentParser()
p.add_argument("--level", required=True, choices=["sentence", "abstract", "mention"])
p.add_argument("--train_path", required=True)
p.add_argument("--dev_path", required=True)
p.add_argument("--entity_path", required=True)
p.add_argument("--output_dir", required=True)
p.add_argument("--experiment_name", required=True)
p.add_argument("--backbone", default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")
p.add_argument("--dim", type=int, default=128)
p.add_argument("--query_maxlen", type=int, default=None)   # 512 abstract / 128 else
p.add_argument("--doc_maxlen", type=int, default=64)
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--accumulation_steps", type=int, default=4)
p.add_argument("--lr", type=float, default=8e-6)
p.add_argument("--warmup_ratio", type=float, default=0.1)
p.add_argument("--max_grad_norm", type=float, default=1.0)
p.add_argument("--num_negatives", type=int, default=15)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--no_wandb", action="store_true")
p.add_argument("--wandb_project", default="medmentions-el")
p.add_argument("--wandb_entity", default="YOUR_WANDB_ENTITY")
p.add_argument("--max_train", type=int, default=None)
p.add_argument("--max_dev", type=int, default=None)
args = p.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = torch.bfloat16 if (DEVICE=="cuda" and torch.cuda.is_bf16_supported()) else None
QLEN = args.query_maxlen or (512 if args.level=="abstract" else 128)
TOP_KS = [1,5,10,20,50,100]
OUT = Path(args.output_dir)
MODEL_DIR = OUT/"models"/args.experiment_name
RESULTS = OUT/"results"/f"{args.experiment_name}.json"

random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
def load_jsonl(pth): return [json.loads(l) for l in open(pth, encoding="utf-8")]

# ---------------- data (mirrors ELTrainDataset) ----------------
class ColBERTDataset(Dataset):
    def __init__(self, records, text_by_cui, all_cuis, level, nneg):
        self.t, self.all, self.n = text_by_cui, all_cuis, nneg
        self.ex = []
        for r in records:
            if level == "mention":
                pos = r["gold_cui"]
                if pos in text_by_cui: self.ex.append((r["marked_text"], pos, {pos}))
            else:
                gs = set(r["gold_cuis"])
                for pos in r["gold_cuis"]:
                    if pos in text_by_cui: self.ex.append((r["text"], pos, gs))
        print(f"  Training examples: {len(self.ex):,}")
    def __len__(self): return len(self.ex)
    def __getitem__(self, i):
        q, pos, gs = self.ex[i]
        negs = random.sample([c for c in self.all if c not in gs], k=self.n)
        return {"q": q, "pos": self.t[pos], "negs": [self.t[c] for c in negs]}

def collate(b): return b  # ColBERT tokenizes internally; keep raw texts

# ---------------- encode a concept index to fixed-length bags ----------------
@torch.no_grad()
def build_index(model, texts, bs=256):
    bags, masks = [], []
    for s in tqdm(range(0, len(texts), bs), desc="  Index", file=sys.stderr):
        D, Dm = model.encode_doc(texts[s:s+bs])            # [b, Lb, dim]
        pad = args.doc_maxlen - D.shape[1]
        if pad > 0:
            D  = F.pad(D,  (0,0,0,pad)); Dm = F.pad(Dm, (0,pad))
        bags.append(D.half().cpu()); masks.append(Dm.cpu())
    return torch.cat(bags), torch.cat(masks)               # [C, doc_maxlen, dim], [C, doc_maxlen]

# ---------------- score one query vs whole index ----------------
@torch.no_grad()
def score_all(model, qtext, idx_bags, idx_masks, chunk=8192):
    Q, Qm = model.encode_query([qtext])
    Q = Q[0][Qm[0].bool()]                                  # [nq, dim]
    out = []
    for s in range(0, idx_bags.shape[0], chunk):
        D  = idx_bags[s:s+chunk].to(DEVICE).float()
        Dm = idx_masks[s:s+chunk].to(DEVICE)
        out.append(ColBERTScorer.maxsim(Q.float(), None, D, Dm).cpu())
    return torch.cat(out)                                    # [C]

@torch.no_grad()
def evaluate(model, records, entity_cuis, idx_bags, idx_masks, level):
    model.eval(); sums = make_sums(TOP_KS)
    if level == "mention":
        # sentence-aggregate: max over mentions
        groups = {}
        for r in records:
            g = groups.setdefault(r["sentence_id"], {"gold": set(), "ms": []})
            g["gold"].add(r["gold_cui"]); g["ms"].append(r["marked_text"])
        for g in tqdm(groups.values(), desc="  Eval", file=sys.stderr):
            agg = torch.full((len(entity_cuis),), float("-inf"))
            for m in g["ms"]: agg = torch.maximum(agg, score_all(model, m, idx_bags, idx_masks))
            ranked = [entity_cuis[i] for i in torch.argsort(agg, descending=True).tolist()]
            update_sums(sums, ranked, g["gold"], TOP_KS)
    else:
        for r in tqdm(records, desc="  Eval", file=sys.stderr):
            sc = score_all(model, r["text"], idx_bags, idx_masks)
            ranked = [entity_cuis[i] for i in torch.argsort(sc, descending=True).tolist()]
            update_sums(sums, ranked, set(r["gold_cuis"]), TOP_KS)
    return finalise(sums)

# ---------------- train one epoch ----------------
def train_epoch(model, loader, opt, sched):
    model.train(); tot = 0.0; opt.zero_grad()
    for step, batch in enumerate(tqdm(loader, desc="  Train", file=sys.stderr)):
        loss = 0.0
        with torch.autocast("cuda", dtype=AMP, enabled=AMP is not None):
            for ex in batch:
                Q, Qm = model.encode_query([ex["q"]])
                docs = [ex["pos"]] + ex["negs"]
                D, Dm = model.encode_doc(docs)              # [1+neg, Ld, dim]
                scores = ColBERTScorer.maxsim(Q[0][Qm[0].bool()], None, D, Dm)  # [1+neg]
                loss = loss + F.cross_entropy(scores.unsqueeze(0),
                                              torch.zeros(1, dtype=torch.long, device=DEVICE))
            loss = loss / len(batch)
        (loss / args.accumulation_steps).backward()
        tot += loss.item()
        if (step+1) % args.accumulation_steps == 0 or (step+1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            opt.step(); sched.step(); opt.zero_grad()
    return tot / len(loader)

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True); RESULTS.parent.mkdir(parents=True, exist_ok=True)
    use_wandb = not args.no_wandb
    if use_wandb:
        try:
            import wandb; wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                                     name=args.experiment_name, config=vars(args))
        except Exception as e:
            print("wandb off:", e); use_wandb = False

    print_definitions()
    train_recs = load_jsonl(args.train_path)[:args.max_train] if args.max_train else load_jsonl(args.train_path)
    dev_recs   = load_jsonl(args.dev_path)[:args.max_dev] if args.max_dev else load_jsonl(args.dev_path)
    ents = load_jsonl(args.entity_path)
    text_by_cui = {r["cui"]: r["text"] for r in ents}
    entity_cuis = [r["cui"] for r in ents]; entity_texts = [r["text"] for r in ents]
    print(f"  Train {len(train_recs):,} | Dev {len(dev_recs):,} | Concepts {len(ents):,}")

    model = ColBERTScorer(backbone=args.backbone, dim=args.dim,
                          query_maxlen=QLEN, doc_maxlen=args.doc_maxlen).to(DEVICE)

    ds = ColBERTDataset(train_recs, text_by_cui, entity_cuis, args.level, args.num_negatives)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total = math.ceil(len(loader)/args.accumulation_steps) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup_ratio*total), total)

    best = -1.0; best_metrics = None; history = []
    for ep in range(args.epochs):
        print("="*80, f"\nEPOCH {ep+1}/{args.epochs}")
        avg = train_epoch(model, loader, opt, sched)
        idx_bags, idx_masks = build_index(model, entity_texts)
        metrics = evaluate(model, dev_recs, entity_cuis, idx_bags, idx_masks, args.level)
        print_metric_block(metrics, TOP_KS, title=f"DEV epoch {ep+1}")
        sel = metrics["r_precision"]
        history.append({"epoch": ep+1, "loss": avg, "metrics": metrics})
        if use_wandb:
            import wandb; wandb.log({"epoch": ep+1, "train/loss": avg,
                                     **metrics_to_wandb_dict(metrics, TOP_KS)}, step=ep+1)
        if sel > best:
            best, best_metrics = sel, copy.deepcopy(metrics)
            torch.save(model.state_dict(), MODEL_DIR/"colbert.pt")
            print(f"  *** NEW BEST R-Prec={best:.4f} → saved")
    json.dump({"experiment_name": args.experiment_name, "level": args.level,
               "backbone": args.backbone, "best_r_precision": best,
               "best_metrics": best_metrics, "epoch_history": history},
              open(RESULTS, "w"), indent=2)
    print(f"\nBest R-Prec {best:.4f} → {RESULTS}")

if __name__ == "__main__":
    main()