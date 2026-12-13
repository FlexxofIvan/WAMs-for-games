from pathlib import Path

import hydra
import lightning as L
import torch

from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from pacman_wam.data.pacman.dataset import ObjectSpatialDataset
from pacman_wam.world_models.pacman.dynamics import PacmanDynamics
from pacman_wam.objectives.pacman import GhostDirectionObjective
from pacman_wam.callbacks.pacman import OracleCallback
from pacman_wam.trainer import ModelTrainer


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="train",
)
def main(cfg: DictConfig) -> None:
    L.seed_everything(cfg.seed, workers=True)

    torch.set_float32_matmul_precision("high")

    train_dataset = ObjectSpatialDataset(cfg.data.train_path, include_next=False)
    val_dataset = ObjectSpatialDataset(cfg.data.val_path, include_next=False)

    dataloader_kwargs = OmegaConf.to_container(
        cfg.dataloader,
        resolve=True,
    )
    if dataloader_kwargs.get("num_workers", 0) == 0:
        dataloader_kwargs.pop("multiprocessing_context", None)
        dataloader_kwargs["persistent_workers"] = False

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **dataloader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **dataloader_kwargs,
    )

    sample = train_dataset[0]["observation"]

    height, width = sample["map"].shape[-2:]
    num_ghosts = sample["positions"].shape[0] - 1

    ghost_spawn_positions = sample["positions"][1:].clone()

    model = instantiate(
        cfg.model,
        height=height,
        width=width,
        num_ghosts=num_ghosts,
    )

    dynamics = PacmanDynamics(
        ghost_spawn_positions=ghost_spawn_positions,
    )

    objective = GhostDirectionObjective(
        dynamics=dynamics,
        **OmegaConf.to_container(
            cfg.objective,
            resolve=True,
        ),
    )

    module = ModelTrainer(
        model=model,
        objective=objective,
        **OmegaConf.to_container(
            cfg.optimizer,
            resolve=True,
        ),
    )

    logger = TensorBoardLogger(
        **OmegaConf.to_container(
            cfg.logging,
            resolve=True,
        ),
    )

    log_dir = Path(logger.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    OmegaConf.save(
        config=cfg,
        f=log_dir / "config.yaml",
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=log_dir / "checkpoints",
        **OmegaConf.to_container(
            cfg.checkpoint,
            resolve=True,
        ),
    )

    trainer = L.Trainer(
        logger=logger,
        callbacks=[
            checkpoint_callback,
            OracleCallback(),
        ],
        **OmegaConf.to_container(
            cfg.trainer,
            resolve=True,
        ),
    )

    trainer.fit(
        module,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=cfg.resume,
    )


if __name__ == "__main__":
    main()
