"""Multi-positive BCE-on-logits loss for Hypencoder.

Each training row has variable positives and a fixed number of negatives,
padded within a batch to a constant items-per-query. A 'positives_mask'
(B, items_per_query) of 1/0 tells the loss which columns are positives.
"""
from typing import Optional
import torch
import torch.nn as nn
from hypencoder_cb.modeling.similarity_and_losses import (
    HypencoderCrossEntropyLoss, SimilarityAndLossOutput,
)
from hypencoder_cb.modeling.shared import EncoderOutput


class HypencoderBCEMultiPosLoss(HypencoderCrossEntropyLoss):
    def __init__(self, pos_weight: Optional[float] = None, **kwargs):
        kwargs.setdefault("use_in_batch_negatives", False)
        super().__init__(**kwargs)
        self.use_cross_device_negatives = False
        if pos_weight is not None:
            self.loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(pos_weight)]))
        else:
            self.loss = nn.BCEWithLogitsLoss()

    def forward(self, query_output: EncoderOutput, passage_output: EncoderOutput,
                labels: Optional[torch.Tensor] = None,
                positives_mask: Optional[torch.Tensor] = None,
                **kwargs) -> SimilarityAndLossOutput:
        if positives_mask is None:
            raise ValueError("HypencoderBCEMultiPosLoss requires positives_mask")
        similarity = self._get_similarity(query_output, passage_output, **kwargs)
        target = positives_mask.float().to(similarity.device)
        if target.shape != similarity.shape:
            raise ValueError(f"shape mismatch: sim {similarity.shape} mask {target.shape}")
        loss = self.scale * self.loss(similarity, target)
        return SimilarityAndLossOutput(similarity=similarity, loss=loss)
