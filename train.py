# train.py — HF multimolecule training entrypoint
import os
import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger

from bin.data import RBPDataModule
from bin.module import RBPTrainingModule
from bin.checkpoints import load_trusted_state
import pytorch_lightning as pl

class DM(pl.LightningDataModule):
    def __init__(self, rbp_dm):
        super().__init__()
        self.rbp_dm = rbp_dm

    def train_dataloader(self):
        # Rebuilt every epoch because we set reload_dataloaders_every_n_epochs=1
        return self.rbp_dm.get_train_loader()

    def val_dataloader(self):
        # Built once, reused
        return self.rbp_dm.get_val_loader()

    def test_dataloader(self):
        # Built once, reused
        return self.rbp_dm.get_test_loader()


@hydra.main(config_path="configs", config_name="k562", version_base="1.3")
def train(cfg: DictConfig):
    seed_everything(cfg.train.seed, workers=True)
    # Data
    # data_module = RBPDataModule(cfg.data)
    rbp_dm = RBPDataModule(cfg.data)   # your existing class (unchanged)
    data_module = DM(rbp_dm)
    print(">>> cfg.model.learning_rate =", cfg.model.learning_rate)
    print(">>> cfg.model.hybrid_params.n_bytenet_layers =", cfg.model.hybrid_params.n_bytenet_layers)

    # Loggers
    wandb_config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    loggers = [CSVLogger(save_dir="logs", name=cfg.data.cell_line)]
    if cfg.wandb.enabled:
        wandb_logger = pl.loggers.WandbLogger(
            project=cfg.wandb.project_name,
            name=cfg.wandb.run_name,
            config=wandb_config,
            save_dir=cfg.wandb.log_dir,
            log_model=False,
        )
        loggers.append(wandb_logger)

    stop_metric = "val_pearson"
    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.train.checkpoint_dir,
        monitor=stop_metric,
        mode='max',
        save_top_k=cfg.train.save_top_k,
        every_n_epochs=1,
        filename=f"{cfg.wandb.run_name}-{{epoch}}-{{{stop_metric}:.4f}}",
        auto_insert_metric_name=False,
    )
    early_stopping = EarlyStopping(stop_metric, patience=cfg.train.early_stopping_patience, verbose=True, mode='max')
    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    # Model
    model = RBPTrainingModule(cfg.model)
    if cfg.get("checkpoint_path"):
        print(f"Loading model from checkpoint: {cfg.checkpoint_path}")
        model = load_trusted_state(model, cfg.checkpoint_path)

    trainer = pl.Trainer(
        **cfg.trainer,
        logger=loggers,
        callbacks=[checkpoint_callback, early_stopping, lr_monitor],
    )

    # trainer.fit(
    #     model,
    #     train_dataloaders=data_module.get_train_loader(),
    #     val_dataloaders=data_module.get_val_loader(),
    # )
    if cfg.run.test_only:
        if not cfg.get("checkpoint_path"):
            raise ValueError("Test-only mode requires checkpoint_path")
        trainer.test(model, datamodule=data_module)
    else:
        trainer.fit(model, datamodule=data_module)





if __name__ == "__main__":
    train()
