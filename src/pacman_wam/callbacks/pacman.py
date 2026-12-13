import lightning as L
import torch


class OracleCallback(L.Callback):
    def __init__(self) -> None:
        super().__init__()

        self.metrics = None
        self.sums = {}
        self.count = 0

    @torch.no_grad()
    def on_validation_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ) -> None:
        try:
            if trainer.sanity_checking:
                return

            kl, count = pl_module.objective.kl(pl_module.model, batch)
            if count > 0:
                pl_module.log("val/kl", kl, on_step=False, on_epoch=True, batch_size=count)

            if self.metrics is not None:
                return
            metrics, count = pl_module.objective.metrics(pl_module.model, batch)
            if not metrics:
                return
            for name, value in metrics.items():
                self.sums[name] = self.sums.get(name, 0.0) + value.detach().item() * count
            self.count += count
        finally:
            pl_module.objective.clear_validation_cache()

    def on_validation_epoch_end(
        self,
        trainer,
        pl_module,
    ) -> None:
        if trainer.sanity_checking:
            return

        if self.metrics is None:
            if self.count == 0:
                return

            self.metrics = {
                name: value / self.count
                for name, value in self.sums.items()
            }

            self.sums.clear()
            self.count = 0

        for name, value in self.metrics.items():
            pl_module.log(
                f"val/{name}",
                value,
                on_step=False,
                on_epoch=True,
            )
