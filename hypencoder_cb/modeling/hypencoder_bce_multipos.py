from hypencoder_cb.modeling.hypencoder import (
    HypencoderDualEncoder, HypencoderDualEncoderConfig,
)
from hypencoder_cb.modeling.similarity_and_losses import (
    HypencoderCrossEntropyLoss, HypencoderMarginMSELoss,
)
from hypencoder_cb.modeling.bce_loss import HypencoderBCELoss
from hypencoder_cb.modeling.bce_multipos_loss import HypencoderBCEMultiPosLoss


class HypencoderDualEncoderBCEMultiPos(HypencoderDualEncoder):
    config_class = HypencoderDualEncoderConfig

    def _get_similarity_loss(self, config):
        self.similarity_losses = []
        for loss_type, loss_kwargs in zip(config.loss_type, config.loss_kwargs):
            if loss_type == "margin_mse":
                self.similarity_losses.append(HypencoderMarginMSELoss(**loss_kwargs))
            elif loss_type == "cross_entropy":
                self.similarity_losses.append(HypencoderCrossEntropyLoss(**loss_kwargs))
            elif loss_type == "bce":
                self.similarity_losses.append(HypencoderBCELoss(**loss_kwargs))
            elif loss_type == "bce_multipos":
                self.similarity_losses.append(HypencoderBCEMultiPosLoss(**loss_kwargs))
            else:
                raise ValueError(f"Unknown loss type: {loss_type}")
