# model.py
# gnns.py->model
# (直接采用原始代码，因为它设计得很好)

import torch
from torch_geometric.nn import SAGEConv, GCNConv, LayerNorm
import torch.nn.functional as F
class GNCNConv(torch.nn.Module):
    """
    Graph Normalized Convolutional Network Layer as described in the VGNAE paper.
    这个层封装了 线性变换 -> L2归一化 -> 图传播 的过程。
    """
    def __init__(self, in_channels, out_channels, scaling_factor=1.0):
        super().__init__()
        # 论文中，GNCN 首先通过一个可学习的权重矩阵 W 将特征从 R^m 转换到 R^f
        # 这里的 GCNConv 实际上就扮演了这个角色，它会先进行线性变换，然后再进行邻居聚合
        self.conv = GCNConv(in_channels, out_channels, cached=False) # cached=False更灵活
        self.scaling_factor = scaling_factor # 对应论文中的缩放因子 s

    def forward(self, x, edge_index):
        # 1. GCNConv的第一部分：线性变换 (X' = XW)
        # 我们通过调用 conv.lin(x) 来手动完成这一步
        x_transformed = self.conv.lin(x)

        # 2. L2归一化 (对应论文中的 g() 函数)
        # F.normalize 会进行 L2 归一化，eps=1e-12 防止除以零
        x_normalized = F.normalize(x_transformed, p=2, dim=1, eps=1e-12) * self.scaling_factor

        # 3. 信息传播 (对应论文中的 D^-0.5 * A * D^-0.5 * H_normalized)
        # GCNConv 的 propagate 方法完成了这一步
        return self.conv.propagate(edge_index, x=x_normalized, edge_weight=None, size=None)

#VariationalGraphNormalizedEncoder->VGloopEncoder
class VGloopEncoder(torch.nn.Module):
    """
    VGNAE 的编码器，完全复现论文中的结构。
    - 使用 GNCN 生成均值向量 (μ)
    - 使用标准的 GCN 生成对数方差向量 (logσ)
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 论文建议的 scaling_factor s=1.8，我们可以将其作为默认值
        # 论文中 μ 和 logσ 的隐藏层维度通常是一样的
        hidden_channels = 2 * out_channels

        # 用于生成 μ 的路径
        self.conv1_mu = GCNConv(in_channels, hidden_channels)
        self.gncn_mu = GNCNConv(hidden_channels, out_channels, scaling_factor=1.8)

        # 用于生成 logσ 的路径
        self.conv1_logstd = GCNConv(in_channels, hidden_channels)
        self.conv2_logstd = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        # 计算均值 μ
        x_mu = F.relu(self.conv1_mu(x, edge_index))
        mu = self.gncn_mu(x_mu, edge_index)  # GNCNConv的输出直接作为 μ

        # 计算对数方差 logσ
        x_logstd = F.relu(self.conv1_logstd(x, edge_index))
        logstd = self.conv2_logstd(x_logstd, edge_index)

        return mu, logstd


# --- END: 新增 VGNAE 相关组件 ---


##VariationalGraphSageEncoder->VGloopSageEncoder
class VGloopSageEncoder(torch.nn.Module):
    """
    VGAE的编码器，使用GraphSAGE。
    这个模型是论文的核心，我们将用它来做环路调用。
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, 2 * out_channels, aggr='mean')
        self.conv_mu = SAGEConv(2 * out_channels, out_channels, aggr='mean')
        self.conv_logstd = SAGEConv(2 * out_channels, out_channels, aggr='mean')

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        return self.conv_mu(x, edge_index), self.conv_logstd(x, edge_index)

#SimpleMLP->LinkPredictorMLP
class LinkPredictorMLP(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        # === 精确复现原始结构 ===
        self.embedding_layers = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 256),
            torch.nn.Dropout(p=0.2),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 64),
            torch.nn.Dropout(p=0.2),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 16),
        )
        self.compressing_layers = torch.nn.Sequential(
            # 在原始代码中，这里的激活函数是在得到16维向量之后
            # 因此，ReLU和Dropout应该放在这里
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.2),
            torch.nn.Linear(16, 1)
        )

    def forward(self, x):
        z = self.embedding_layers(x)
        # 激活和压缩
        y_logit = self.compressing_layers(z)
        return y_logit

# VGloopDecoder 的 mlp 初始化应该使用 LinkPredictorMLP(2 * input_dim)
# 它内部的 forward 实现是正确的
#DenseDecoder->VGloopDecoder
class VGloopDecoder(torch.nn.Module):
    """
    一个基于MLP的解码器，用于预测边的存在概率。
    它接收节点嵌入 z，并对给定的 edge_index 进行打分。
    """
    def __init__(self, input_dim):
        super().__init__()
        # 解码器接收的是两个拼接在一起的节点嵌入，所以输入维度是 2 * input_dim
        self.mlp = LinkPredictorMLP(2 * input_dim)

    def forward(self, z, edge_index, sigmoid=True):
        # 将边的两个端点的嵌入向量拼接起来
        edge_features = torch.cat([z[edge_index[0]], z[edge_index[1]]], dim=-1)
        # 通过MLP得到一个logit值
        value = self.mlp(edge_features).squeeze(-1)
        return torch.sigmoid(value) if sigmoid else value