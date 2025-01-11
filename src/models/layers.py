import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch_geometric.nn import DenseGraphConv
from src.models.functions import patchify


class LossPretrain(nn.Module):
    """
    A custom loss function for pretraining that computes the mean squared error 
    between the predicted sequence and the target sequence, with optional normalization (MAMP paper).

    Args:
        norm_skes_loss (bool): If True, normalize the target sequence before computing the loss.
        patch_size (int): The size of the patches in the spatial dimension.
        t_patch_size (int): The size of the patches in the temporal dimension.

    Methods:
        forward(input_sequence, pred_sequence, mask):
            Computes the loss between the input sequence and the predicted sequence.

            Args:
                input_sequence (torch.Tensor): The input sequence tensor.
                pred_sequence (torch.Tensor): The predicted sequence tensor.
                mask (torch.Tensor): The mask tensor indicating which joints were removed.

            Returns:
                torch.Tensor: The computed loss value.
    """
    def __init__(self, norm_skes_loss, patch_size, t_patch_size):
        super().__init__()
        self.norm_skes_loss = norm_skes_loss
        self.patch_size = patch_size
        self.t_patch_size = t_patch_size

    def forward(self, input_sequence, pred_sequence, mask):
        target = patchify(input_sequence, self.patch_size, self.t_patch_size)
        if self.norm_skes_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5
        loss = (pred_sequence - target) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * mask).sum() / mask.sum()
        return loss


class Head(nn.Module):
    """
    A neural network head module for processing features and producing outputs.
    This module is used at the end of the transformer model to do predictions (Function evaluation score).
    
    Args:
        dim_feat (int): The dimension of the input features.
        num_joints (int): The number of joints in the input data.
        hidden_dim (int): The dimension of the hidden layer.
        num_outputs (int): The number of output units.

    Methods:
        forward(feat):
            Forward pass through the network.

            Args:
                feat (torch.Tensor): Input feature tensor of shape (N, M, T, J, C).

            Returns:
                torch.Tensor: Output tensor after processing.
    """
    def __init__(self, dim_feat, num_joints, hidden_dim, num_outputs):
        super(Head, self).__init__()
        self.ln = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.fc1 = nn.Linear(dim_feat*num_joints, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_outputs)

    def forward(self, feat):
        N, M, T, J, C = feat.shape
        feat = feat.permute(0, 1, 3, 4, 2)
        feat = feat.mean(dim=-1).reshape(N, M, -1)
        feat = feat.mean(dim=1)

        feat = self.ln(self.fc1(feat))
        feat = F.gelu(feat)
        feat = self.fc2(feat)
        return feat


class GCN(torch.nn.Module):
    """
    Graph Convolutional Network (GCN) layer.

    Args:
        num_node_features (int): Number of input features per node.
        hidden_channels (int): Number of hidden channels.
        n_layers (int): Number of graph convolutional layers.
        aggr (str): Aggregation method to use ('add', 'mean', 'max').

    Methods:
        forward(x, adj):
            Forward pass through the GCN.
            
            Args:
                x (torch.Tensor): Input node features.
                adj (torch.Tensor): Adjacency matrix.
            
            Returns:
                torch.Tensor: Output node features after applying GCN layers.
    """
    def __init__(self, num_node_features, hidden_channels, n_layers, aggr):
        super(GCN, self).__init__()
        self.n_layers = n_layers
        if n_layers == 1:
            self.conv1 = DenseGraphConv(in_channels=num_node_features, out_channels=hidden_channels, aggr=aggr)
        elif n_layers == 2:
            self.conv1 = DenseGraphConv(in_channels=num_node_features, out_channels=hidden_channels, aggr=aggr)
            self.conv2 = DenseGraphConv(in_channels=hidden_channels, out_channels=hidden_channels, aggr=aggr)
        else:
            self.conv1 = DenseGraphConv(in_channels=num_node_features, out_channels=hidden_channels, aggr=aggr)
            self.conv2 = DenseGraphConv(in_channels=hidden_channels, out_channels=hidden_channels, aggr=aggr)
            self.conv3 = DenseGraphConv(in_channels=hidden_channels, out_channels=hidden_channels, aggr=aggr)

    def forward(self, x, adj):
        if self.n_layers == 1:
            x = F.gelu(self.conv1(x, adj))
        elif self.n_layers == 2:
            x = F.gelu(self.conv1(x, adj))
            x = F.gelu(self.conv2(x, adj))
        else:
            x = F.gelu(self.conv1(x, adj))
            x = F.gelu(self.conv2(x, adj))
            x = F.gelu(self.conv3(x, adj))
        return x


class GraphEmbed(nn.Module):
    """
    A neural network module for embedding graph-structured data with spatial and temporal projections.

    Args:
        dim_in (int): Number of input features per node. Default is 3.
        dim_feat (int): Number of output features per node after projection. Default is 256.
        num_frames (int): Number of frames in the input sequence. Default is 120.
        num_joints (int): Number of joints (nodes) in the graph. Default is 25.
        n_layers (int): Number of layers in the GCN (Graph Convolutional Network). Default is 2.
        aggr (str): Aggregation method for the GCN. Default is "mean".
        patch_size (int): Size of the spatial patch. Default is 1.
        t_patch_size (int): Size of the temporal patch. Default is 4.

    Attributes:
        proj_spatial (GCN): A GCN layer for spatial projection.
        grid_size (int): Size of the spatial grid.
        t_grid_size (int): Size of the temporal grid.
        proj_temporal (nn.Conv2d): A 2D convolutional layer for temporal projection.

    Methods:
        forward(x, adj):
            Forward pass through the network.

            Args:
                x (torch.Tensor): Input tensor of shape (B, T, V, C) where B is the batch size, T is the number of frames,
                                  V is the number of joints, and C is the number of input features per node.
                adj (torch.Tensor): Adjacency matrix for the graph.

            Returns:
                torch.Tensor: Output tensor of shape (B, T, V, C) after spatial and temporal projections.
    """
    def __init__(self, dim_in=3, dim_feat=256, num_frames=120, num_joints=25, n_layers=2, aggr="mean", patch_size=1, t_patch_size=4):
        super().__init__()
        self.proj_spatial = GCN(num_node_features=dim_in, hidden_channels=dim_feat, n_layers=n_layers, aggr=aggr)
        self.grid_size = num_joints // patch_size
        self.t_grid_size = num_frames // t_patch_size
        kernel_size = [t_patch_size, patch_size]
        self.proj_temporal = nn.Conv2d(dim_feat, dim_feat, kernel_size=kernel_size, stride=kernel_size)

    def forward(self, x, adj):
        B, T, V, C = x.shape
        x = x.view(B * T, V, C)
        x = self.proj_spatial(x, adj)
        x = x.view(B, T, V, -1)
        x = torch.einsum("ntsc->ncts", x)  # [N, C, T, V]
        x = self.proj_temporal(x)
        x = torch.einsum("ncts->ntsc", x)  # [N, T, V, C]
        return x


def split_last(x, shape):
    """
    Splits the last dimension of the input tensor `x` into the specified `shape`.

    Args:
        x (torch.Tensor): The input tensor to be reshaped.
        shape (tuple or list): The desired shape for the last dimension of the tensor. 
                               It can contain at most one -1, which will be inferred 
                               from the size of the last dimension of `x`.

    Returns:
        torch.Tensor: The reshaped tensor with the last dimension split into the specified `shape`.

    Raises:
        AssertionError: If `shape` contains more than one -1.
    """
    shape = list(shape)
    assert shape.count(-1) <= 1
    if -1 in shape:
        shape[shape.index(-1)] = int(x.size(-1) / -np.prod(shape))
    return x.view(*x.size()[:-1], *shape)


def merge_last(x, n_dims):
    """
    Merges the last `n_dims` dimensions of the input tensor `x` into a single dimension.

    Args:
        x (torch.Tensor): The input tensor.
        n_dims (int): The number of dimensions to merge. Must be greater than 1 and less than the number of dimensions in `x`.

    Returns:
        torch.Tensor: The reshaped tensor with the last `n_dims` dimensions merged into a single dimension.

    Raises:
        AssertionError: If `n_dims` is not greater than 1 or is not less than the number of dimensions in `x`.
    """
    s = x.size()
    assert n_dims > 1 and n_dims < len(s)
    return x.view(*s[:-n_dims], -1)


class LoRALayer(nn.Module):
    """
    LoRALayer is a custom neural network layer that implements Low-Rank Adaptation (LoRA).

    Args:
        in_dim (int): The number of input features.
        out_dim (int): The number of output features.
        rank (int): The rank of the low-rank approximation.
        alpha (float, optional): A scaling factor for the output. Default is 1.

    Attributes:
        A (nn.Linear): The first linear transformation layer with dimensions (in_dim, rank).
        B (nn.Linear): The second linear transformation layer with dimensions (rank, out_dim).
        alpha (float): The scaling factor for the output.

    Methods:
        forward(x):
            Applies the LoRA transformation to the input tensor x.

            Args:
                x (torch.Tensor): The input tensor.

            Returns:
                torch.Tensor: The transformed tensor.
    """
    def __init__(self, in_dim, out_dim, rank, alpha=1):
        super().__init__()
        self.A = nn.Linear(in_dim, rank, bias=False)
        self.B = nn.Linear(rank, out_dim, bias=False)
        self.A.weight = torch.nn.Parameter(torch.randn(rank, in_dim) * (1 / torch.sqrt(torch.tensor(rank).float())))
        self.B.weight = torch.nn.Parameter(torch.zeros(out_dim, rank))
        self.alpha = alpha

    def forward(self, x):
        return self.alpha * self.B(self.A(x))
    
    
class FC(nn.Module):
    """
    A fully connected neural network layer with two linear transformations and a GELU activation function.

    Args:
        dim (int): The input dimension of the first linear layer.
        dim_mlp (int): The output dimension of the first linear layer and input dimension of the second linear layer.
        bias (bool): If set to False, the linear layers will not learn an additive bias. Default: True.

    Methods:
        forward(x):
            Applies the first linear transformation, followed by a GELU activation function, and then the second linear transformation.
            Args:
                x (torch.Tensor): The input tensor.
            Returns:
                torch.Tensor: The output tensor after applying the transformations and activation function.
    """
    def __init__(self, dim, dim_mlp, bias):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim_mlp, bias=bias)
        self.fc2 = nn.Linear(dim_mlp, dim, bias=bias)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))
    
    
class FCLoRA(nn.Module):
    """
    A fully connected layer with Low-Rank Adaptation (LoRA) layers.

    This module consists of two LoRA layers with a GELU activation function in between.

    Args:
        dim (int): The input dimension.
        dim_mlp (int): The dimension of the intermediate MLP layer.
        rank (int): The rank for the LoRA layers.

    Methods:
        forward(x):
            Passes the input through the first LoRA layer, applies GELU activation, 
            and then passes it through the second LoRA layer.
    """
    def __init__(self, dim, dim_mlp, rank):
        super().__init__()
        self.fc1 = LoRALayer(dim, dim_mlp, rank)
        self.fc2 = LoRALayer(dim_mlp, dim, rank)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))
    
    
class MultiHeadAttentionLoRA(nn.Module):
    """
    Multi-Head Attention with Low-Rank Adaptation (LoRA).

    This class implements a multi-head attention mechanism where the query, key, 
    and value projections are replaced with LoRA layers. LoRA layers are used to 
    reduce the number of parameters by decomposing the weight matrices into low-rank 
    matrices.

    Args:
        dim (int): The dimension of the input and output features.
        num_heads (int): The number of attention heads.
        rank (int): The rank for the LoRA layers.
        alpha (float, optional): A scaling factor for the LoRA layers. Default is 1.

    Attributes:
        proj_q (LoRALayer): The LoRA layer for the query projection.
        proj_k (LoRALayer): The LoRA layer for the key projection.
        proj_v (LoRALayer): The LoRA layer for the value projection.
        n_heads (int): The number of attention heads.

    Methods:
        forward(x):
            Computes the query, key, and value projections using the LoRA layers.

            Args:
                x (torch.Tensor): The input tensor of shape (batch_size, seq_length, dim).

            Returns:
                tuple: A tuple containing the query, key, and value projections.
    """
    def __init__(self, dim, num_heads, rank, alpha=1):
        super().__init__()
        self.proj_q = LoRALayer(dim, dim, rank, alpha)
        self.proj_k = LoRALayer(dim, dim, rank, alpha)
        self.proj_v = LoRALayer(dim, dim, rank, alpha)
        self.n_heads = num_heads

    def forward(self, x):
        return self.proj_q(x), self.proj_k(x), self.proj_v(x)
    
    
class MultiHeadAttention(nn.Module):
    """
    Multi-head Attention layer.

    This class implements a multi-head attention mechanism, which is a key 
    component in many transformer-based models.

    Attributes:
        proj_q (nn.Linear): Linear layer to project the input to query vectors.
        proj_k (nn.Linear): Linear layer to project the input to key vectors.
        proj_v (nn.Linear): Linear layer to project the input to value vectors.
        n_heads (int): Number of attention heads.

    Args:
        dim (int): Dimensionality of the input and output vectors.
        num_heads (int): Number of attention heads.

    Methods:
        forward(x):
            Projects the input tensor into query, key, and value tensors.

            Args:
                x (torch.Tensor): Input tensor of shape (batch_size, seq_length, dim).

            Returns:
                tuple: A tuple containing the projected query, key, and value tensors.
    """
    def __init__(self, dim, num_heads):
        super().__init__()
        self.proj_q = nn.Linear(dim, dim)
        self.proj_k = nn.Linear(dim, dim)
        self.proj_v = nn.Linear(dim, dim)
        self.n_heads = num_heads

    def forward(self, x):
        return self.proj_q(x), self.proj_k(x), self.proj_v(x)


class BlockPretrain(nn.Module):
    """
    A neural network block designed for pretraining with LoRA (Low-Rank Adaptation) stages.
    Args:
        dim (int): The dimensionality of the input and output features.
        num_heads (int): The number of attention heads.
        dim_mlp (int): The dimensionality of the MLP (Multi-Layer Perceptron) layer.
        lora_stage_index (int): The number of LoRA stages to include.
        lora_rank (int): The rank for the LoRA layers.
    Attributes:
        num_heads (int): The number of attention heads.
        lora_stage_index (int): The number of LoRA stages.
        attention (MultiHeadAttention): The main multi-head attention layer.
        projection (nn.Linear): The linear projection layer.
        norm1 (nn.LayerNorm): The first layer normalization.
        norm2 (nn.LayerNorm): The second layer normalization.
        mlp (FC): The MLP layer.
    Methods:
        multihead_attention(q, k, v):
            Computes the multi-head attention scores and applies them to the value vectors.
        forward_projection_mlp(x_attn, x):
            Applies the projection and MLP layers to the input, with residual connections.
        forward(x):
            The forward pass of the block, applying attention, LoRA stages, and MLP layers.
    """
    def __init__(self, dim, num_heads, dim_mlp, lora_stage_index, lora_rank):
        super().__init__()
        self.num_heads = num_heads
        self.lora_stage_index = lora_stage_index
        for i in range(1, lora_stage_index+1):
            setattr(self, f'stage{i}', MultiHeadAttentionLoRA(dim, num_heads, lora_rank))
        self.attention = MultiHeadAttention(dim, num_heads)
        self.projection = nn.Linear(dim, dim, bias=True)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.mlp = FC(dim, dim_mlp, bias=True)
        
    def multihead_attention(self, q, k, v):
        q, k, v = (split_last(x, (self.num_heads, -1)).transpose(1, 2) for x in [q, k, v])
        scores = q @ k.transpose(-2, -1) / np.sqrt(k.size(-1))
        scores = F.softmax(scores, dim=-1)
        h = (scores @ v).transpose(1, 2).contiguous()
        h = merge_last(h, 2)
        return h

    def forward_projection_mlp(self, x_attn, x):
        h = self.projection(x_attn)
        x = x + h
        h = self.mlp(self.norm2(x))
        x = x + h
        return x
    
    def forward(self, x):
        q, k, v = self.attention(self.norm1(x))
        x0 = self.forward_projection_mlp(self.multihead_attention(q, k, v), x)
        for i in range(1, self.lora_stage_index+1):
            layer = getattr(self, f'stage{i}')
            qi, ki, vi = layer(self.norm1(x))
            q = q + qi
            k = k + ki
            v = v + vi
            x0 = x0 + self.forward_projection_mlp(self.multihead_attention(q, k, v), x)
        return x0


class BlockFinetuning(nn.Module):
    """
    BlockFinetuning is a neural network module that applies multi-head attention with LoRA (Low-Rank Adaptation) 
    for fine-tuning purposes. It consists of multiple stages of attention layers and a final fine-tuning attention layer.
    Attributes:
        num_heads (int): Number of attention heads.
        lora_stage_index (int): Index indicating the number of LoRA stages.
        attention (MultiHeadAttention): Standard multi-head attention layer.
        projection (nn.Linear): Linear projection layer.
        norm1 (nn.LayerNorm): Layer normalization applied before attention.
        norm2 (nn.LayerNorm): Layer normalization applied before MLP.
        mlp (FC): Fully connected layer for MLP.
    Methods:
        multihead_attention(q, k, v):
            Computes the multi-head attention scores and returns the attended values.
        forward_projection_mlp(x_attn, x):
            Applies projection and MLP to the attention output and returns the updated input.
        forward(x):
            Forward pass through the BlockFinetuning module, applying attention and LoRA stages.
    """
    def __init__(self, dim, num_heads, dim_mlp, lora_stage_index, lora_rank):
        super().__init__()
        self.num_heads = num_heads
        self.lora_stage_index = lora_stage_index
        for i in range(1, lora_stage_index+1):
            setattr(self, f'stage{i}', MultiHeadAttentionLoRA(dim, num_heads, lora_rank))
        setattr(self, 'finetuning', MultiHeadAttentionLoRA(dim, num_heads, rank=8, alpha=1*(lora_stage_index+1)))
        self.attention = MultiHeadAttention(dim, num_heads)
        self.projection = nn.Linear(dim, dim, bias=True)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.mlp = FC(dim, dim_mlp, bias=True)     
           
    def multihead_attention(self, q, k, v):
        q, k, v = (split_last(x, (self.num_heads, -1)).transpose(1, 2) for x in [q, k, v])
        scores = q @ k.transpose(-2, -1) / np.sqrt(k.size(-1))
        scores = F.softmax(scores, dim=-1)
        h = merge_last((scores @ v).transpose(1, 2).contiguous(), 2)
        return h

    def forward_projection_mlp(self, x_attn, x):
        h = self.projection(x_attn)
        x = x + h
        h = self.mlp(self.norm2(x))
        x = x + h
        return x
    
    def forward(self, x):
        q, k, v = self.attention(self.norm1(x))
        x0 = self.forward_projection_mlp(self.multihead_attention(q, k, v), x)
        for i in range(1, self.lora_stage_index+1):
            layer = getattr(self, f'stage{i}')
            qi, ki, vi = layer(self.norm1(x))
            q = q + qi
            k = k + ki
            v = v + vi
            x0 = x0 + self.forward_projection_mlp(self.multihead_attention(q, k, v), x)
        layer = getattr(self, 'finetuning')
        qi, ki, vi = layer(self.norm1(x))
        q = q + qi
        k = k + ki
        v = v + vi
        x0 = x0 + self.forward_projection_mlp(self.multihead_attention(q, k, v), x)
        return x0
