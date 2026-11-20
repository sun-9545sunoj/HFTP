"""
Masked patch reconstruction pretraining for the patch-token LOB Transformer.

A random `mask_ratio` of the patch embeddings is replaced by a learnable
[MASK] token; the encoder must reconstruct the original (normalized) values of
the masked patches through a linear decoder. Loss = MSE on masked patches only.
No labels are used. The encoder is a PatchTransformerLOB whose weights are
saved under `encoder.*` and loaded into DeepLOBModule by train.py --init_encoder.
"""

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.models.deeplob import PatchTransformerLOB


class MaskedLOBPretrainer(pl.LightningModule):
    def __init__(
        self,
        in_features: int = 60,
        seq_len: int = 100,
        patch_len: int = 5,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        mask_ratio: float = 0.4,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.01,
        max_epochs: int = 10,
        feature_cols: list | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.encoder = PatchTransformerLOB(
            in_features=in_features,
            seq_len=seq_len,
            patch_len=patch_len,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
        )
        # The classification head is not trained during pretraining
        self.encoder.classifier.requires_grad_(False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.decoder = nn.Linear(d_model, patch_len * in_features)

    def masked_loss(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.encoder.patchify(x)  # (B, N, P*F) reconstruction target
        tokens = self.encoder.patch_embed(patches)
        b, n, _ = tokens.shape
        n_mask = max(1, int(round(self.hparams.mask_ratio * n)))
        # Exactly n_mask random positions per window
        mask = torch.rand(b, n, device=x.device).argsort(dim=1) < n_mask
        tokens = torch.where(mask.unsqueeze(-1), self.mask_token.expand(b, n, -1), tokens)
        recon = self.decoder(self.encoder.encode(tokens))
        return ((recon - patches) ** 2).mean(dim=-1)[mask].mean()

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        loss = self.masked_loss(batch[0])
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx: int) -> torch.Tensor:
        loss = self.masked_loss(batch[0])
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = AdamW(params, lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.hparams.max_epochs, eta_min=1e-5)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


def load_pretrained_encoder(model: nn.Module, ckpt_path: str) -> list:
    """
    Copy `encoder.*` weights (except the classifier) from a MaskedLOBPretrainer
    checkpoint into a PatchTransformerLOB. Returns the keys left at their
    initial values (should be the classifier only).
    """
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    enc = {
        k[len("encoder."):]: v
        for k, v in state.items()
        if k.startswith("encoder.") and not k.startswith("encoder.classifier.")
    }
    missing, unexpected = model.load_state_dict(enc, strict=False)
    if unexpected or any(not k.startswith("classifier.") for k in missing):
        raise ValueError(f"Encoder mismatch. missing={missing} unexpected={unexpected}")
    return missing
