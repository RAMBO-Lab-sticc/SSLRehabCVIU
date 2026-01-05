import os
import hydra
import pyrootutils
from lightning import Trainer
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.callbacks import RichProgressBar
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.callbacks import ModelCheckpoint

pyrootutils.setup_root(__file__, indicator="environment.yml", pythonpath=True)

from src.utils import get_pylogger, log_hyperparameters, print_config_tree
from src.data.ntu import DatasetPretrainModule
from src.models.model_pretrain import PretrainLightningModule

pylogger_instance = get_pylogger(__name__)


@hydra.main(version_base="1.3", config_path="../", config_name="config_pretrain_ntu.yaml")
def main(cfg):
    """
    Main function to set up and run the pretraining process.

    Args:
        cfg (dict): Configuration dictionary containing all necessary parameters.

    The function performs the following steps:
    1. Prints the configuration tree.
    2. Initializes the data module and model using the provided configuration.
    3. Sets up callbacks for progress bar, learning rate monitoring, and model checkpointing.
    4. Configures the logger for experiment tracking.
    5. Creates a Trainer instance with the specified callbacks, logger, and other trainer parameters.
    6. Creates a directory for storing results.
    7. Logs hyperparameters for experiment tracking.
    8. Starts the training process using the Trainer instance.
    """
    print_config_tree(cfg, resolve=True, save_to_file=True)
    datamodule = DatasetPretrainModule(cfg.data)
    model = PretrainLightningModule(cfg.model)
    callbacks = [
        RichProgressBar(),
        LearningRateMonitor(logging_interval='epoch'),
        ModelCheckpoint(
            dirpath=f"{cfg.paths.output_dir}/checkpoints",
            filename="epoch_{epoch:05d}",
            monitor="train/loss",
            mode="min",
            save_last=True,
            auto_insert_metric_name=False,
            every_n_epochs=1,
            save_on_train_epoch_end=True,
            save_weights_only=True
        )
    ]
    logger = WandbLogger(
        project=cfg.logger.project,
        name=cfg.logger.name,
        save_dir=cfg.logger.save_dir
    )
    trainer = Trainer(callbacks=callbacks, logger=logger, **cfg.trainer)

    results_dir = os.path.join(trainer.default_root_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    log_hyperparameters(
        {"cfg": cfg, "datamodule": datamodule, "model": model, "callbacks": callbacks, "logger": logger, "trainer": trainer}
    )
    trainer.fit(model=model, datamodule=datamodule)


if __name__ == "__main__":
    main()
