# colbert_singlevec_scorer.py — ColBERT variant: SINGLE vector per ontology term.
# Concept -> one mean-pooled vector d; sentence -> token bag {q_i}.
# score = agg_i (q_i . d)  with agg = max (default) or mean of top-k.
import torch, torch.nn.functional as F
from colbert_scorer import ColBERTScorer

class SingleVecColBERTScorer(ColBERTScorer):
    def encode_doc_single(self, texts):
        """Concept name -> single L2-normalized vector [B, dim] (mean over kept tokens)."""
        emb, keep = self.encode_doc(texts)              # [B, L, dim], [B, L]
        keepf = keep.unsqueeze(-1).float()
        summed = (emb * keepf).sum(dim=1)               # [B, dim]
        counts = keepf.sum(dim=1).clamp(min=1.0)        # [B, 1]
        mean = summed / counts
        return F.normalize(mean, dim=-1)                # [B, dim]

    @staticmethod
    def asym_score(Q, D, agg="max", topk=4):
        """
        Q: [nq, dim] one query's kept token embeddings
        D: [C, dim]  candidate concept single-vectors
        returns [C]. Non-degenerate: aggregation is over QUERY tokens.
        """
        sim = torch.einsum("id,cd->ci", Q, D)           # [C, nq]
        if agg == "max":
            return sim.max(dim=1).values                # [C] best-matching sentence token
        elif agg == "topk":
            k = min(topk, sim.shape[1])
            return sim.topk(k, dim=1).values.mean(dim=1)
        raise ValueError(f"unknown agg {agg}")
