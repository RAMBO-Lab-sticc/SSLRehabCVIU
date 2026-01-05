import os
from typing import Any
import numpy as np
import torch
from lightning import LightningModule
import torch.optim as optim
import torch.nn.functional as F
import wandb
from PIL import Image
from src.data.tools import plot_scores
from src.models.transformer_finetune_kimore import TransformerFinetune


class FinetuneLightningModule(LightningModule):
    """
    A PyTorch Lightning module for fine-tuning a transformer model with LoRA (Low-Rank Adaptation).
    Args:
        cfg (Namespace): Configuration object containing model and training parameters.
    Attributes:
        net (TransformerFinetune): The transformer model to be fine-tuned.
        loss (torch.nn.MSELoss): Mean Squared Error loss function.
        lora_stage (int): LoRA stage parameter.
        lora_rank (int): LoRA rank parameter.
        ckpt_path (str): Path to the checkpoint file.
        default_root_dir (str): Default directory to save results.
        optimizer (torch.optim.AdamW): Optimizer for training.
        scheduler (torch.optim.lr_scheduler.CosineAnnealingLR): Learning rate scheduler.
        outputs_train (list): List to store training outputs.
        outputs_validation (list): List to store validation outputs.
        outputs_test (list): List to store test outputs.
        targets_train (list): List to store training targets.
        targets_validation (list): List to store validation targets.
        targets_test (list): List to store test targets.
        classes_test (list): List to store test classes.
    Methods:
        forward(batch): Forward pass of the model.
        training_step(batch, batch_idx): Training step.
        validation_step(batch, batch_idx): Validation step.
        test_step(batch, batch_idx): Test step.
        calculate_scores(outputs, targets): Calculate MAD, MAPE, and RMSE scores.
        on_train_epoch_end(): Log training metrics at the end of an epoch.
        on_validation_epoch_end(): Log validation metrics at the end of an epoch.
        on_test_epoch_end(): Log test metrics and save results at the end of an epoch.
        configure_optimizers(): Configure optimizers and learning rate scheduler.
    """
    def __init__(self, cfg):
        super().__init__()
        self.net = TransformerFinetune(lora_stage=cfg.lora_stage, lora_rank=cfg.lora_rank)
        self.loss = torch.nn.MSELoss()
        self.lora_stage = cfg.lora_stage
        self.lora_rank = cfg.lora_rank
        self.ckpt_path = cfg.ckpt_path
        self.default_root_dir = cfg.default_root_dir
        
        if self.ckpt_path != 'none':
            state_dict = torch.load(cfg.ckpt_path)['state_dict']
            for key in list(state_dict.keys()):
                if 'decoder' in key or 'mask_token' in key:
                    del state_dict[key]
                    
            for key in list(state_dict.keys()):
                state_dict[key.replace('net.', '')] = state_dict.pop(key)
            self.net.load_state_dict(state_dict, strict=False)
            
        required_grad_params = []
        if self.ckpt_path != 'none':
            for name, p in self.net.named_parameters():
                if 'finetuning' in name or 'head' in name:
                    p.requires_grad = True
                    required_grad_params.append(p)
                else:
                    p.requires_grad = False
        else:
            for name, p in self.net.named_parameters():
                p.requires_grad = True
                required_grad_params.append(p)
            else:
                p.requires_grad = False
        
        self.optimizer = torch.optim.AdamW(
            params=required_grad_params, lr=0.001, betas=(0.9, 0.999), weight_decay=0.05
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer=self.optimizer, T_max=cfg.max_epochs, eta_min=0.0005
        )
        
        self.outputs_train, self.outputs_validation, self.outputs_test = [], [], []
        self.targets_train, self.targets_validation, self.targets_test = [], [], []
        self.classes_test = []
        
    def forward(self, batch):
        """
        Perform a forward pass through the network.

        Args:
            batch (dict): A dictionary containing the input data and adjacency matrix.
                - 'data' (Tensor): The input data tensor.
                - 'adj' (list of Tensors): A list containing the adjacency matrix tensor.

        Returns:
            Tensor: The output of the network after the forward pass, with the second dimension squeezed.
        """
        return self.net(batch['data'], batch['adj'][0]).squeeze(1)

    def training_step(self, batch: Any, batch_idx: int):
        """
        Perform a single training step.

        Args:
            batch (Any): A batch of data containing input features and target scores.
            batch_idx (int): Index of the batch.

        Returns:
            dict: A dictionary containing the loss, predicted scores, and ground truth scores.
        """
        outputs = self(batch)
        loss = self.loss(outputs, batch['score'])
        self.log("train/loss", value=loss, on_step=False, on_epoch=True, sync_dist=True)
        self.outputs_train += [outputs]
        self.targets_train += [batch['score']]
        return {"loss": loss, "scores_pred": outputs, 'scores_gt': batch['score']}
    
    def validation_step(self, batch: Any, batch_idx: int):
        """
        Perform a single validation step.

        Args:
            batch (Any): The input batch of data, expected to contain 'score' key for ground truth scores.
            batch_idx (int): The index of the batch.

        Returns:
            dict: A dictionary containing the validation loss, predicted scores, and ground truth scores.
        """
        outputs = self(batch)
        loss = self.loss(outputs, batch['score'])
        self.log("val/loss", value=loss, on_step=False, on_epoch=True, sync_dist=True)
        self.outputs_validation += [outputs]
        self.targets_validation += [batch['score']]
        return {"loss": loss, "scores_pred": outputs, 'scores_gt': batch['score']}
    
    def test_step(self, batch: Any, batch_idx: int):
        """
        Perform a single test step.

        Args:
            batch (Any): The input batch of data.
            batch_idx (int): The index of the batch.

        Returns:
            dict: A dictionary containing the loss, predicted scores, and ground truth scores.

        Logs:
            test/loss: The loss value for the test step, logged on epoch level and synchronized across distributed systems.

        Updates:
            self.outputs_test: Appends the predicted outputs.
            self.targets_test: Appends the ground truth scores.
            self.classes_test: Appends the ground truth labels.
        """
        outputs = self(batch)
        loss = self.loss(outputs, batch['score'])
        self.log("test/loss", value=loss, on_step=False, on_epoch=True, sync_dist=True)
        self.outputs_test += [outputs]
        self.targets_test += [batch['score']]
        self.classes_test += [batch['labels']]
        return {"loss": loss, "scores_pred": outputs, 'scores_gt': batch['score']}
    
    def calculate_scores(self, outputs, targets):
        """
        Calculate evaluation scores between predicted and target values.

        Args:
            outputs (list of torch.Tensor): List of tensors containing the predicted values.
            targets (list of torch.Tensor): List of tensors containing the ground truth values.

        Returns:
            dict: A dictionary containing the following evaluation metrics:
                - 'MAD': Mean Absolute Deviation
                - 'MAPE': Mean Absolute Percentage Error
                - 'RMSE': Root Mean Squared Error
        """
        scores_gt, scores_pred = torch.cat(outputs, dim=0), torch.cat(targets, dim=0)
        mad = torch.mean(abs(scores_gt-scores_pred))
        mape = torch.mean(torch.abs((scores_gt-scores_pred)/(scores_gt+10e-8))) * 100
        rmse = torch.sqrt(F.mse_loss(scores_gt, scores_pred))
        return {'MAD': mad, 'MAPE': mape, 'RMSE': rmse}
        
    def on_train_epoch_end(self):
        """
        Called at the end of the training epoch.

        This method calculates the training scores (MAD, MAPE, RMSE) using the 
        outputs and targets from the training data and logs these metrics.

        Metrics:
            - MAD: Mean Absolute Deviation
            - MAPE: Mean Absolute Percentage Error
            - RMSE: Root Mean Squared Error

        The metrics are logged with the following parameters:
            - on_step: False (metrics are not logged at each step)
            - on_epoch: True (metrics are logged at the end of the epoch)
            - sync_dist: True (metrics are synchronized across distributed training)

        """
        scores = self.calculate_scores(self.outputs_train, self.targets_train)
        self.log("train/MAD", value=scores['MAD'], on_step=False, on_epoch=True, sync_dist=True)
        self.log("train/MAPE", value=scores['MAPE'], on_step=False, on_epoch=True, sync_dist=True)
        self.log("train/RMSE", value=scores['RMSE'], on_step=False, on_epoch=True, sync_dist=True)
    
    def on_validation_epoch_end(self):
        """
        Called at the end of the validation epoch.

        This method calculates various evaluation metrics (MAD, MAPE, RMSE) 
        based on the validation outputs and targets, and logs them for monitoring.

        Metrics:
            - MAD: Mean Absolute Deviation
            - MAPE: Mean Absolute Percentage Error
            - RMSE: Root Mean Square Error

        The metrics are logged with the following parameters:
            - on_step: False (metrics are not logged at each step)
            - on_epoch: True (metrics are logged at the end of the epoch)
            - sync_dist: True (metrics are synchronized across distributed processes)
        """
        scores = self.calculate_scores(self.outputs_validation, self.targets_validation)
        self.log("val/MAD", value=scores['MAD'], on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/MAPE", value=scores['MAPE'], on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/RMSE", value=scores['RMSE'], on_step=False, on_epoch=True, sync_dist=True)
        
    def on_test_epoch_end(self):
        """
        This method is called at the end of the test epoch. It performs the following tasks:
        1. Calculates the test scores (MAD, MAPE, RMSE) using the outputs and targets from the test set.
        2. Logs the calculated scores.
        3. Collects the predicted scores, ground truth scores, and class labels from the test set.
        4. Converts the collected scores and class labels to numpy arrays.
        5. Saves the predicted and ground truth scores as .npy files in the results directory.
        6. Plots the scores for all exercises and for each class separately, saving the plots in the results directory.
        7. Logs the generated plots and .npy files to the experiment tracking system (e.g., Wandb).
        Note:
            - The method assumes that `self.outputs_test`, `self.targets_test`, and `self.classes_test` are available and populated.
            - The method uses `self.default_root_dir` to determine the directory for saving results.
            - The method uses `self.logger.experiment` to log figures and artifacts.
        """
        scores = self.calculate_scores(self.outputs_test, self.targets_test)
        self.log("test/MAD", value=scores['MAD'], on_step=False, on_epoch=True, sync_dist=True)
        self.log("test/MAPE", value=scores['MAPE'], on_step=False, on_epoch=True, sync_dist=True)
        self.log("test/RMSE", value=scores['RMSE'], on_step=False, on_epoch=True, sync_dist=True)
        
        test_scores_pred, test_scores_gt, test_classes = [], [], []
        for outputs, gts, cs in zip(self.outputs_test, self.targets_test, self.classes_test):
            for out, gt, c in zip(outputs, gts, cs):
                test_scores_pred.append(out.item())
                test_scores_gt.append(gt.item())
                test_classes.append(c.item())
                
        test_scores_pred = np.asarray(test_scores_pred)
        test_scores_gt = np.asarray(test_scores_gt)
        test_classes = np.asarray(test_classes)

        results_dir = os.path.join(self.default_root_dir, "results")
        plot_scores(test_scores_pred, test_scores_gt, path_save=results_dir, exp_name="all_exercises")
        for c in list(set(test_classes)):
            plot_scores(
                test_scores_pred[test_classes == c], test_scores_gt[test_classes == c], path_save=results_dir, exp_name=c
            )
        np.save(os.path.join(results_dir, "test_scores_pred.npy"), test_scores_pred)
        np.save(os.path.join(results_dir, "test_scores_gt.npy"), test_scores_gt)
        
        figures = []
        for file_name in os.listdir(results_dir):
            if file_name.endswith(".png"):
                figures.append(wandb.Image(Image.open(os.path.join(results_dir, file_name)), caption=f"File: {file_name}"))
                self.logger.experiment.log({"Figures": figures})
            else:
                artifact = wandb.Artifact(file_name, type="dataset")
                artifact.add_file(os.path.join(results_dir, file_name))
                self.logger.experiment.log_artifact(artifact)
            
    def configure_optimizers(self):
        return {"optimizer": self.optimizer, "lr_scheduler": {"scheduler": self.scheduler}}
