from typing import Any
import hydra
import torch
from lightning import LightningModule
import torch.optim as optim
from src.models.layers import LossPretrain
from src.models.transformer_pretrain import TransformerPretrain


class PretrainLightningModule(LightningModule):
    """
    A PyTorch Lightning module for pretraining a transformer model with LoRA (Low-Rank Adaptation).
    Args:
        cfg (Namespace): Configuration object containing the following attributes:
            - mask_ratio (float): The ratio of tokens to mask during pretraining.
            - lora_stage (str): The stage of the model where LoRA is applied.
            - lora_rank (int): The rank of the LoRA adaptation.
            - ckpt_path (str): Path to the checkpoint file for loading pretrained weights. If 'none', no checkpoint is loaded.
            - max_epochs (int): The maximum number of epochs for the learning rate scheduler.
    Attributes:
        net (TransformerPretrain): The transformer model for pretraining.
        loss (LossPretrain): The loss function for pretraining.
        lora_stage (str): The stage of the model where LoRA is applied.
        lora_rank (int): The rank of the LoRA adaptation.
        ckpt_path (str): Path to the checkpoint file for loading pretrained weights.
        optimizer (torch.optim.AdamW): The optimizer for training.
        scheduler (torch.optim.lr_scheduler.CosineAnnealingLR): The learning rate scheduler.
    Methods:
        configure_optimizers(): Configures the optimizer and learning rate scheduler.
        forward(batch): Forward pass of the model.
        training_step(batch, batch_idx): Training step for a single batch.
    """
    def __init__(self, cfg):
        super().__init__()
        self.net = TransformerPretrain(mask_ratio=cfg.mask_ratio, lora_stage=cfg.lora_stage, lora_rank=cfg.lora_rank)
        self.loss = LossPretrain(norm_skes_loss=True, patch_size=1, t_patch_size=4)
        self.lora_stage = cfg.lora_stage
        self.lora_rank = cfg.lora_rank
        self.ckpt_path = cfg.ckpt_path
        
        if self.ckpt_path != 'none':
            state_dict = torch.load(cfg.ckpt_path)['state_dict']
            for key in list(state_dict.keys()):
                state_dict[key.replace('net.', '')] = state_dict.pop(key)
            self.net.load_state_dict(state_dict, strict=False)
        
        required_grad_params = []
        if self.ckpt_path != 'none':
            for name, param in self.net.named_parameters():
                if self.lora_stage in name:
                    param.requires_grad = True
                    required_grad_params.append(param)
                else:
                    param.requires_grad = False
        else:
            for name, param in self.net.named_parameters():
                param.requires_grad = True
                required_grad_params.append(param)
            else:
                param.requires_grad = False
                
        self.optimizer = torch.optim.AdamW(
            params=required_grad_params, lr=0.001, betas=(0.9, 0.999), weight_decay=0.05
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer=self.optimizer, T_max=cfg.max_epochs, eta_min=0.0005
        )
        
    def configure_optimizers(self):
        """
        Configures the optimizers and learning rate schedulers for the model.

        Returns:
            dict: A dictionary containing the optimizer and the learning rate scheduler.
                  The dictionary has two keys:
                  - "optimizer": The optimizer instance.
                  - "lr_scheduler": A dictionary with the key "scheduler" that maps to the learning rate scheduler instance.
        """
        return {"optimizer": self.optimizer, "lr_scheduler": {"scheduler": self.scheduler}}

    def forward(self, batch):
        """
        Perform a forward pass through the network.

        Args:
            batch (dict): A dictionary containing the input data and adjacency matrix.
                - 'data': The input data to the network.
                - 'adj': A list containing the adjacency matrix.

        Returns:
            torch.Tensor: The output of the network after the forward pass.
        """
        return self.net(batch['data'], batch['adj'][0])

    def training_step(self, batch: Any, batch_idx: int):
        """
        Perform a single training step.

        Args:
            batch (Any): The input batch of data.
            batch_idx (int): The index of the batch.

        Returns:
            dict: A dictionary containing the loss value.
        """
        x_motion, pred, mask = self(batch)
        loss = self.loss(x_motion, pred, mask)
        self.log("train/loss", value=loss, on_step=False, on_epoch=True, sync_dist=True)
        return {"loss": loss}
