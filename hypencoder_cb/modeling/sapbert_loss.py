"""SapBERT-style Multi-Similarity loss + online hard pairs mining.
Operates on a batch of normalized [CLS] embeddings with integer CUI labels."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiSimilarityLoss(nn.Module):
    def __init__(self, alpha=2.0, beta=50.0, epsilon=0.5, margin=0.1):
        super().__init__()
        self.alpha = alpha; self.beta = beta
        self.epsilon = epsilon; self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embeddings.float(), dim=-1)
        sim = emb @ emb.t()                                    # (N, N)
        N = sim.size(0)
        eye = torch.eye(N, device=sim.device, dtype=sim.dtype)

        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.t()).float() * (1 - eye)  # same CUI, not self
        neg_mask = 1.0 - (labels == labels.t()).float()        # different CUI

        # hardest neg per anchor = max neg sim; hardest pos per anchor = min pos sim
        sim_neg = sim - 1e6 * (1 - neg_mask)
        sim_pos = sim + 1e6 * (1 - pos_mask)
        hardest_neg = sim_neg.max(dim=1, keepdim=True).values
        hardest_pos = sim_pos.min(dim=1, keepdim=True).values

        # hard pair selection
        hard_pos = pos_mask * (sim < (hardest_neg + self.margin)).float()
        hard_neg = neg_mask * (sim > (hardest_pos - self.margin)).float()

        # MS loss
        pos_exp = torch.exp(-self.alpha * (sim - self.epsilon)) * hard_pos
        neg_exp = torch.exp(self.beta * (sim - self.epsilon))  * hard_neg
        pos_term = (1.0 / self.alpha) * torch.log1p(pos_exp.sum(dim=1))
        neg_term = (1.0 / self.beta)  * torch.log1p(neg_exp.sum(dim=1))

        valid = (hard_pos.sum(dim=1) + hard_neg.sum(dim=1)) > 0
        if valid.sum() == 0:
            return sim.sum() * 0.0  # zero-grad fallback
        return ((pos_term + neg_term) * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
