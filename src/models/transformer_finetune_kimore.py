import torch
import torch.nn as nn
from src.models.layers import BlockFinetuning, BlockFinetuning, GraphEmbed, Head
from src.models.functions import init_weights


class TransformerFinetune(nn.Module):
    """
    TransformerFinetune is a neural network model designed for fine-tuning with a transformer architecture.
    Args:
        lora_stage (str): The stage of LoRA (Low-Rank Adaptation) to be used.
        lora_rank (int): The rank of LoRA to be used.
    Attributes:
        lora_stage (str): The stage of LoRA.
        lora_rank (int): The rank of LoRA.
        lora_stage_index (int): The index of the LoRA stage.
        motion_stride (int): The stride for motion.
        motion_aware_tau (float): The tau value for motion awareness.
        dim_in (int): The input dimension.
        dim_feat (int): The feature dimension.
        dropout (float): The dropout rate.
        num_heads (int): The number of attention heads.
        dim_mlp (int): The dimension of the MLP.
        ln_learnable (bool): Whether the layer normalization is learnable.
        num_frames (int): The number of frames.
        t_patch_size (int): The temporal patch size.
        num_joints (int): The number of joints.
        patch_size (int): The patch size.
        encoder_depth (int): The depth of the encoder.
        decoder_depth (int): The depth of the decoder.
        embedding_n_layers_graph_network (int): The number of layers in the graph network embedding.
        embedding_aggr (str): The aggregation method for embedding.
        num_outputs (int): The number of outputs.
        div_factor (int): The division factor for hidden dimensions.
        joints_embed (GraphEmbed): The graph embedding layer for joints.
        blocks (nn.ModuleList): The list of transformer blocks for fine-tuning.
        temp_embed (nn.Parameter): The temporal embedding parameter.
        pos_embed (nn.Parameter): The positional embedding parameter.
        norm (nn.LayerNorm): The layer normalization.
        head (Head): The head of the network for final output.
    Methods:
        forward(x, adj):
            Forward pass of the model.
            Args:
                x (torch.Tensor): The input tensor of shape (N, C, T, V, M).
                adj (torch.Tensor): The adjacency matrix.
            Returns:
                torch.Tensor: The output tensor.
    """
    def __init__(self, lora_stage, lora_rank):
        super().__init__()
        
        self.lora_stage = lora_stage
        self.lora_rank = lora_rank
        self.lora_stage_index = int(lora_stage[-1])
        self.motion_stride = 1
        self.motion_aware_tau = 0.8
        self.dim_in = 3
        self.dim_feat = 256
        self.dropout = 0.0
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
        self.num_outputs = 1
        self.div_factor = 4
        
        self.joints_embed = GraphEmbed(
            self.dim_in, self.dim_feat, n_layers=self.embedding_n_layers_graph_network, aggr=self.embedding_aggr
        )
        self.blocks = nn.ModuleList([
            BlockFinetuning(
                dim=self.dim_feat, num_heads=self.num_heads, dim_mlp=self.dim_mlp, 
                lora_stage_index=int(self.lora_stage[-1]), lora_rank=self.lora_rank, 
            )
            for _ in range(self.encoder_depth)])
        
        self.temp_embed = nn.Parameter(torch.zeros(1, self.num_frames//self.t_patch_size, 1, self.dim_feat))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, self.num_joints//self.patch_size, self.dim_feat))
        self.norm = nn.LayerNorm(self.dim_feat, eps=1e-6, elementwise_affine=False)

        self.head = Head(
            dim_feat=self.dim_feat, 
            hidden_dim=int(self.dim_feat // self.div_factor), 
            num_joints=self.num_joints,
            num_outputs=self.num_outputs
        )
        self.apply(init_weights)

    def forward(self, x, adj):
        """
        Perform a forward pass through the transformer model.
        Args:
            x (torch.Tensor): Input tensor of shape (N, C, T, V, M) where
                N is the batch size,
                C is the number of input channels,
                T is the number of time steps,
                V is the number of joints (vertices),
                M is the number of people (instances).
            adj (torch.Tensor): Adjacency matrix for the skeleton graph.
        Returns:
            torch.Tensor: Output tensor after passing through the transformer model.
        """
        N, C, T, V, M = x.shape
        x = x.permute(0, 4, 2, 3, 1).contiguous().view(N * M, T, V, C)
        
        # embed skeletons
        x = self.joints_embed(x, adj)
        NM, TP, VP, _ = x.shape
        
        # add pos & temp embed
        x = x + self.pos_embed[:, :, :VP, :] + self.temp_embed[:, :TP, :, :]
        
        x = x.reshape(NM, TP * VP, -1)
        
        # apply Transformer blocks
        outputs = x
        for blk in self.blocks:
            outputs = blk(outputs)
            
        #outputs = torch.mean(torch.stack(outputs), dim=0)
        outputs = self.norm(outputs)
        outputs = outputs.reshape(N, M, TP, VP, -1)
        outputs = self.head(outputs)
        return outputs
