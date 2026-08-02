import json, torch, torch.nn.functional as F, statistics as st
from transformers import AutoTokenizer, AutoModel
dev="cuda"; name="microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"
tok=AutoTokenizer.from_pretrained(name); m=AutoModel.from_pretrained(name).eval().to(dev)

@torch.no_grad()
def enc_names(names, bs=256):
    out=[]
    for i in range(0,len(names),bs):
        b=tok(names[i:i+bs],return_tensors="pt",padding=True,truncation=True,max_length=32).to(dev)
        h=m(**b).last_hidden_state; mk=b["attention_mask"].unsqueeze(-1)
        out.append(F.normalize((h*mk).sum(1)/mk.sum(1).clamp(min=1),dim=-1).cpu())
    return torch.cat(out)

@torch.no_grad()
def enc_mentions(recs, bs=128):
    out=[]
    for i in range(0,len(recs),bs):
        chunk=recs[i:i+bs]
        enc=tok([r["text"] for r in chunk],return_tensors="pt",padding=True,truncation=True,
                max_length=256,return_offsets_mapping=True)
        off=enc.pop("offset_mapping"); enc={k:v.to(dev) for k,v in enc.items()}
        h=m(**enc).last_hidden_state; vecs=[]
        for j,r in enumerate(chunk):
            mt=r["marked_text"]; si=mt.find("[START] ")
            s=si if si>=0 else r["text"].find(r["mention_text"]); s=max(s,0)
            e=s+len(r["mention_text"]); om=off[j]
            msk=((om[:,0]<e)&(om[:,1]>s)&(om[:,1]>0))
            if msk.sum()==0: msk=enc["attention_mask"][j].bool().cpu()
            vecs.append(h[j][msk.to(dev)].mean(0))
        out.append(F.normalize(torch.stack(vecs),dim=-1).cpu())
        if i%12800==0: print("  enc", i, "/", len(recs))
    return torch.cat(out)

ents=[json.loads(l) for l in open("data/processed/entities/canonical_enriched.jsonl")]
cuis=[e["cui"] for e in ents]; cui2i={c:k for k,c in enumerate(cuis)}
name_emb=enc_names([e["canonical_name"] for e in ents]); print("names", name_emb.shape)

# supervised prototypes from training mentions
train=[json.loads(l) for l in open("data/processed/mention/train.jsonl") if json.loads(l)["gold_cui"] in cui2i]
print("train mentions", len(train))
Qtr=enc_mentions(train)
idxs=torch.tensor([cui2i[r["gold_cui"]] for r in train])
psum=torch.zeros(len(cuis),768).index_add_(0,idxs,Qtr)
pcnt=torch.zeros(len(cuis)).index_add_(0,idxs,torch.ones(len(train)))
has=pcnt>0
proto=name_emb.clone()
proto[has]=F.normalize(psum[has]/pcnt[has].unsqueeze(1),dim=-1)
print("entities with train prototype:", int(has.sum()), "/", len(cuis))
E=proto.to(dev)

recs=[json.loads(l) for l in open("data/processed/mention/test.jsonl")]
Q=enc_mentions(recs); print("test", Q.shape)
ks=[1,5,10,20,50,100]; acc=[];Hit={k:[] for k in ks};MRR=[]
for i in range(0,len(recs),512):
    topi=(Q[i:i+512].to(dev)@E.T).topk(100,dim=1).indices.cpu().numpy()
    for jl,r in enumerate(recs[i:i+512]):
        g=r["gold_cui"]; preds=[cuis[x] for x in topi[jl]]
        acc.append(1.0 if preds[0]==g else 0.0)
        for k in ks: Hit[k].append(1.0 if g in preds[:k] else 0.0)
        mm=0.0
        for rk,c in enumerate(preds,1):
            if c==g: mm=1/rk;break
        MRR.append(mm)
mean=lambda x:round(st.mean(x),4)
out={"n":len(acc),"accuracy_at1":mean(acc),"mrr":mean(MRR),"hit":{k:mean(Hit[k]) for k in ks}}
print(json.dumps(out,indent=2))
json.dump(out,open("outputs/results/krissbert_MMtest_mention_metrics.json","w"),indent=2)
