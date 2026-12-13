import lightning as L
import torch
from torch import nn


class ModelTrainer(L.LightningModule):
    """Train objectives returning (mean loss, number of contributing examples).

    The objective defines what an example is; the trainer uses only its generic
    aggregation weight. Batches with no examples still yield a differentiable
    zero loss but do not contribute to epoch metrics.
    """
    def __init__(
        self,
        model: nn.Module,
        objective: nn.Module,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        min_learning_rate: float = 1e-5,
    ) -> None:
        super().__init__()

        self.model = model
        self.objective = objective

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.min_learning_rate = min_learning_rate

        self.save_hyperparameters(
            ignore=["model", "objective"],
        )

    def training_step(
        self,
        batch: dict,
        batch_idx: int,
    ) -> torch.Tensor:
        loss, count = self.objective(self.model, batch)

        if count:
            self.log(
                "train/loss",
                loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=count,
            )

        return loss

    def validation_step(
        self,
        batch: dict,
        batch_idx: int,
    ) -> torch.Tensor:
        loss, count = self.objective(self.model, batch)

        if count:
            self.log(
                "val/loss",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=count,
            )

        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs,
            eta_min=self.min_learning_rate,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
