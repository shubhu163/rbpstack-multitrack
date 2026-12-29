# evaluate.py
import os
import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from bin.data import RBPDataModule
from bin.module import RBPTrainingModule


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def evaluate(cfg: DictConfig):
    # ---- Model ----
    if cfg.get("checkpoint_path"):
        print(f"Loading model from checkpoint: {cfg.checkpoint_path}")
        model = RBPTrainingModule.load_from_checkpoint(cfg.checkpoint_path, cfg=cfg.model)
    else:
        print("No checkpoint provided. Initializing a new model.")
        model = RBPTrainingModule(cfg.model)

    # ---- Data ----
    data_module = RBPDataModule(cfg.data)

    # ---- Trainer (no external logger) ----
    trainer = pl.Trainer(
        **cfg.trainer,
        logger=None,  # no WandB/CSV/etc.
    )

    # ---- Test ----
    test_results = trainer.test(
        model=model,
        dataloaders=data_module.get_test_loader(),
        # verbose is optional; PL supports it, but you can drop it if your version complains
        verbose=True,
    )

    # ---- Save results locally ----
    print("\nTest Results:")
    print(test_results)
    out_dir = cfg.wandb.get("log_dir", "./logs")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "test_results.yaml")

    # OmegaConf.save expects an OmegaConf object (or standard containers).
    # Wrap in OmegaConf.create to be safe across PL versions (list[dict]).
    OmegaConf.save(config=OmegaConf.create({"results": test_results}), f=result_path)
    print(f"Test results saved to {result_path}")


if __name__ == "__main__":
    evaluate()
