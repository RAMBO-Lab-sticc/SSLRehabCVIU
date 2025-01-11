import torch
import torch.nn as nn
from src.models.layers import BlockPretrain, BlockPretrain, GraphEmbed
from src.models.functions import patchify, init_weights, extract_motion, motion_aware_random_masking, patchify, random_masking, trunc_normal_


class TransformerPretrain(nn.Module):
    """
    TransformerPretrain is a neural network model for pretraining transformers with motion-aware masking.
    Args:
        mask_ratio (float): The ratio of tokens to mask.
        lora_stage (str): The stage of LoRA (Low-Rank Adaptation) to use.
        lora_rank (int): The rank of LoRA.
    Attributes:
        mask_ratio (float): The ratio of tokens to mask.
        lora_stage (str): The stage of LoRA (Low-Rank Adaptation) to use.
        lora_rank (int): The rank of LoRA.
        lora_stage_index (int): The index of the LoRA stage.
        motion_stride (int): The stride for motion extraction.
        motion_aware_tau (float): The tau parameter for motion-aware masking.
        dim_in (int): The input dimension.
        dim_feat (int): The feature dimension.
        num_heads (int): The number of attention heads.
        dim_mlp (int): The dimension of the MLP.
        ln_learnable (bool): Whether the layer norm is learnable.
        num_frames (int): The number of frames.
        t_patch_size (int): The temporal patch size.
        num_joints (int): The number of joints.
        patch_size (int): The patch size.
        encoder_depth (int): The depth of the encoder.
        decoder_depth (int): The depth of the decoder.
        embedding_n_layers_graph_network (int): The number of layers in the graph network embedding.
        embedding_aggr (str): The aggregation method for the embedding.
        joints_embed (GraphEmbed): The graph embedding layer for joints.
        blocks (nn.ModuleList): The list of encoder blocks.
        temp_embed (nn.Parameter): The temporal embedding parameter.
        pos_embed (nn.Parameter): The positional embedding parameter.
        norm (nn.LayerNorm): The layer normalization layer.
        decoder_embed (nn.Linear): The linear layer for decoder embedding.
        mask_token (nn.Parameter): The mask token parameter.
        decoder_blocks (nn.ModuleList): The list of decoder blocks.
        decoder_temp_embed (nn.Parameter): The temporal embedding parameter for the decoder.
        decoder_pos_embed (nn.Parameter): The positional embedding parameter for the decoder.
        decoder_norm (nn.LayerNorm): The layer normalization layer for the decoder.
        decoder_pred (nn.Linear): The linear layer for decoder prediction.
    Methods:
        forward_encoder(x, adj):
            Forward pass through the encoder.
            Args:
                x (torch.Tensor): The input tensor.
                adj (torch.Tensor): The adjacency matrix.
            Returns:
                tuple: The encoded output, mask, and ids_restore.
        forward_decoder(x, ids_restore):
            Forward pass through the decoder.
            Args:
                x (torch.Tensor): The encoded input tensor.
                ids_restore (torch.Tensor): The ids to restore the original order.
            Returns:
                torch.Tensor: The decoded output.
        forward(x, adj):
            Forward pass through the entire model.
            Args:
                x (torch.Tensor): The input tensor.
                adj (torch.Tensor): The adjacency matrix.
            Returns:
                tuple: The motion, prediction, and mask.
    """
    def __init__(self, mask_ratio, lora_stage, lora_rank):
        super().__init__()
        
        self.mask_ratio = mask_ratio
        self.lora_stage = lora_stage
        self.lora_rank = lora_rank
        if not (isinstance(lora_stage, str) and lora_stage[-1].isdigit()):
            raise ValueError("lora_stage must be a string ending with a digit")
        self.lora_stage_index = int(lora_stage[-1])
        self.motion_stride = 1
        self.motion_aware_tau = 0.8
        self.dim_in = 3
        self.dim_feat = 256
        self.num_heads = 8
        self.dim_mlp = 1024
        self.ln_learnable = False
        self.num_frames = 120
        self.t_patch_size = 4
        self.num_joints = 25
        self.patch_size = 1
        self.encoder_depth = 8
        self.decoder_depth = 3
        self.embedding_n_layers_graph_network = 2
        self.embedding_aggr = 'mean'
        
        self.joints_embed = GraphEmbed(
            self.dim_in, self.dim_feat, n_layers=self.embedding_n_layers_graph_network, aggr=self.embedding_aggr
        )
        self.blocks = nn.ModuleList([
            BlockPretrain(
                dim=self.dim_feat, num_heads=self.num_heads, dim_mlp=self.dim_mlp, 
                lora_stage_index=self.lora_stage_index, lora_rank=self.lora_rank, 
            )
            for _ in range(self.encoder_depth)])
        self.temp_embed = nn.Parameter(torch.zeros(1, self.num_frames//self.t_patch_size, 1, self.dim_feat))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, self.num_joints//self.patch_size, self.dim_feat))
        trunc_normal_(self.temp_embed, std=.02)
        trunc_normal_(self.pos_embed, std=.02)        
        
        self.norm = nn.LayerNorm(self.dim_feat, eps=1e-6, elementwise_affine=False)
        
        # MAE decoder specifics
        self.decoder_embed = nn.Linear(self.dim_feat, self.dim_feat)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.dim_feat))
        trunc_normal_(self.mask_token, std=.02)
        self.decoder_blocks = nn.ModuleList([
            BlockPretrain(
                dim=self.dim_feat, num_heads=self.num_heads, dim_mlp=self.dim_mlp, 
                lora_stage_index=self.lora_stage_index, lora_rank=self.lora_rank, 
            )
            for _ in range(self.decoder_depth)])
        self.decoder_temp_embed = nn.Parameter(torch.zeros(1, self.num_frames//self.t_patch_size, 1, self.dim_feat))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, 1, self.num_joints//self.patch_size, self.dim_feat))
        trunc_normal_(self.decoder_temp_embed, std=.02)
        trunc_normal_(self.decoder_pos_embed, std=.02)
        
        self.decoder_norm = nn.LayerNorm(self.dim_feat, eps=1e-6, elementwise_affine=False)
        self.decoder_pred = nn.Linear(self.dim_feat, self.t_patch_size * self.patch_size * self.dim_in)

        # Initialize weights
        self.apply(init_weights)

    def forward_encoder(self, x, adj):
        """
        Forward pass for the encoder.
        Args:
            x (torch.Tensor): Input tensor of shape (N, C, T, V) where N is the batch size, 
                              C is the number of channels, T is the number of time steps, 
                              and V is the number of joints.
            adj (torch.Tensor): Adjacency matrix for the skeleton graph.
        Returns:
            tuple: A tuple containing:
                - outputs (torch.Tensor): The output tensor after applying the Transformer blocks.
                - mask (torch.Tensor): The mask tensor used for masking.
                - ids_restore (torch.Tensor): The indices used to restore the original order of the masked elements.
        """
        x_orig = patchify(x, self.patch_size, self.t_patch_size)
        
        # embed skeletons
        x = self.joints_embed(x, adj)
        NM, TP, VP, _ = x.shape
        
        # add pos & temp embed
        x = x + self.pos_embed[:, :, :VP, :] + self.temp_embed[:, :TP, :, :]
        
        # masking: length -> length * mask_ratio
        x = x.reshape(NM, TP * VP, -1)
        if self.motion_aware_tau > 0:
            x_orig = x_orig.reshape(shape=(NM, TP, VP, -1))
            x, mask, ids_restore, _ = motion_aware_random_masking(x, x_orig, self.mask_ratio, self.motion_aware_tau)
        else:   
            x, mask, ids_restore, _ = random_masking(x, self.mask_ratio)
            
        # apply Transformer blocks
        outputs = x
        for blk in self.blocks:
            outputs = blk(outputs)
        
        #outputs = torch.mean(torch.stack(outputs), dim=0)
        outputs = self.norm(outputs)
        return outputs, mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        """
        Forward pass through the decoder.
        Args:
            x (torch.Tensor): Input tensor of shape (NM, *, C) where NM is the batch size, 
                              * represents the sequence length, and C is the feature dimension.
            ids_restore (torch.Tensor): Tensor containing the indices to restore the original order 
                                        of the masked tokens.
        Returns:
            torch.Tensor: Output tensor after passing through the decoder, of shape (NM, TP * VP, C).
        """
        NM = x.shape[0]
        TP = self.joints_embed.t_grid_size
        VP = self.joints_embed.grid_size
        
        # embed tokens
        x = self.decoder_embed(x)
        C = x.shape[-1]
        
        # append intra mask tokens to sequence
        mask_tokens = self.mask_token.repeat(NM, TP * VP - x.shape[1], 1)
        x_ = torch.cat([x[:, :, :], mask_tokens], dim=1)  # no cls token
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x_.shape[2]))  # unshuffle
        x = x_.view([NM, TP, VP, C])
        
        # add pos & temp embed
        x = x + self.decoder_pos_embed[:, :, :VP, :] + self.decoder_temp_embed[:, :TP, :, :]  # NM, TP, VP, C
        
        # apply Transformer blocks
        x = x.reshape(NM, TP * VP, C)
        outputs = x
        for blk in self.decoder_blocks:
            outputs = blk(outputs)

        #outputs = torch.mean(torch.stack(outputs), dim=0)
        outputs = self.decoder_norm(outputs)
        
        # predictor projection
        outputs = self.decoder_pred(outputs)
        return outputs

    def forward(self, x, adj):
        """
        Forward pass for the transformer pretraining model.

        Args:
            x (torch.Tensor): Input tensor of shape (N, C, T, V, M) where
                N is the batch size,
                C is the number of channels,
                T is the number of time steps,
                V is the number of joints (vertices),
                M is the number of people.
            adj (torch.Tensor): Adjacency matrix for the graph.

        Returns:
            tuple: A tuple containing:
                - x_motion (torch.Tensor): Extracted motion tensor.
                - pred (torch.Tensor): Predicted tensor after decoding.
                - mask (torch.Tensor): Mask tensor used during encoding.
        """
        N, C, T, V, M = x.shape
        x = x.permute(0, 4, 2, 3, 1).contiguous().view(N * M, T, V, C)
        x_motion = extract_motion(x, self.motion_stride)
        latent, mask, ids_restore = self.forward_encoder(x, adj)
        pred = self.forward_decoder(latent, ids_restore)  # [NM, TP * VP, C]
        return x_motion, pred, mask