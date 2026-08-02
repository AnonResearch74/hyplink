"""Pointwise BCE-on-logits loss for Hypencoder.

Reuses HypencoderCrossEntropyLoss._get_similarity to obtain the score tensor
of shape (num_queries, num_items_per_query), where column 0 is the positive
and columns 1..N are sampled negatives. Targets are 1 for positives, 0 for
negatives.

Unlike softmax CE (positive vs negatives compete on the same scale), BCE
optimizes each (query, item) pair independently and calibrates scores around
zero: positive logit -> match, negative logit -> not a match.
"""
from typing import Optional

import torch
import torch.nn as nn

from hypencoder_cb.modeling.similarity_and_losses import (
    HypencoderCrossEntropyLoss,
    SimilarityAndLossOutput,
)
from hypencoder_cb.modeling.shared import EncoderOutput


class HypencoderBCELoss(HypencoderCrossEntropyLoss):
    def __init__(self, pos_weight: Optional[float] = None, **kwargs):
        super().__init__(**kwargs)
        if not hasattr(self, "use_cross_device_negatives"):
            self.use_cross_device_negatives = False
        if pos_weight is not None:
            self.loss = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([float(pos_weight)])
            )
        else:
            self.loss = nn.BCEWithLogitsLoss()

    def _loss(self, similarity: torch.Tensor, labels: torch.Tensor = None,
              **kwargs) -> torch.Tensor:
        target = torch.zeros_like(similarity)
        target[:, 0] = 1.0
        return self.loss(similarity, target)

    def forward(self, query_output: EncoderOutput,
                passage_output: EncoderOutput,
                labels: Optional[torch.Tensor] = None,
                **kwargs) -> SimilarityAndLossOutput:
        similarity = self._get_similarity(query_output, passage_output, **kwargs)
        loss = self.scale * self._loss(similarity)
        return SimilarityAndLossOutput(similarity=similarity, loss=loss)
