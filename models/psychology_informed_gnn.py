"""
主要改进：
1. 添加Hop-Diffused Attention机制（多跳信息聚合）
2. 引入hop embeddings（编码多跳距离信息）
3. 改进跨模态融合（轻量级查询机制）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from typing import List, Dict, Optional, Tuple

# 导入I²MoE风格MoE模块
try:
    # 首先尝试相对导入（如果文件在同一目录下）
    from .interaction_aware_moe import InteractionAwareMoE
except ImportError:
    try:
        # 尝试从当前目录导入
        import sys
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if current_dir not in sys.path:
            sys.path.insert(0, current_dir)
        from interaction_aware_moe import InteractionAwareMoE
    except ImportError:
        try:
            # 尝试从上级models目录导入（/share/home/zhengky/models）
            import sys
            parent_models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'models')
            if parent_models_dir not in sys.path:
                sys.path.insert(0, parent_models_dir)
            from interaction_aware_moe import InteractionAwareMoE
        except ImportError:
            InteractionAwareMoE = None
            print("  InteractionAwareMoE模块导入失败，交互感知MoE功能将被禁用（请确保interaction_aware_moe.py在models目录下）")

# 导入依赖
# 注意：可插拔模块使用预计算的先验数据（.pkl文件），不再需要PsychologicalPriorTable类

def compute_reasonable_num_heads(hidden_dim, max_heads=8, min_heads=1):
    """
    计算合理的注意力头数，确保hidden_dim能被num_heads整除
    
    Args:
        hidden_dim: 隐藏层维度
        max_heads: 最大头数（默认8）
        min_heads: 最小头数（默认1）
    
    Returns:
        num_heads: 合理的头数
    """
    # 尝试从最大头数向下搜索，找到能整除hidden_dim的最大值
    for num_heads in range(min(max_heads, hidden_dim), min_heads - 1, -1):
        if hidden_dim % num_heads == 0:
            return num_heads
    # 如果找不到，返回1（一定能整除）
    return min_heads

class HopDiffusedAttention(nn.Module):
    """
    Hop-Diffused Attention机制（借鉴Graph4MM）
    通过多跳扩散聚合结构信息，避免过平滑
    
    核心思想：
    - A_diffused = Σ(k=0 to K) θ_k * A^k
    - θ_k = α * (1-α)^k (PPR衰减)
    - 单层聚合多跳信息，避免堆叠多层导致过平滑
    """
    def __init__(self, hidden_dim, num_heads=4, alpha=0.1, max_hop=2, dropout=0.2):
        super(HopDiffusedAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.alpha = alpha  # PPR衰减参数
        self.max_hop = max_hop  # 最大跳数（统一默认值为2，与ImprovedGatedGCNLayer一致）
        
        # 自注意力层
        self.self_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, 
            dropout=dropout, 
            batch_first=False
        )
        
        # 可学习的hop权重（可选：固定PPR权重或学习自适应权重）
        self.learn_hop_weights = False
        if self.learn_hop_weights:
            self.hop_weight_params = nn.Parameter(torch.ones(max_hop + 1))
    
    def forward(self, node_features, adjacency_mask):
        """
        Args:
            node_features: [num_nodes, seq_len, hidden_dim] 或 [seq_len, num_nodes, hidden_dim]
            adjacency_mask: [num_nodes, num_nodes] - 邻接矩阵掩码
        Returns:
            diffused_features: [num_nodes, seq_len, hidden_dim]
        """
        # 处理输入维度
        if node_features.dim() == 3 and node_features.shape[0] != self.hidden_dim:
            # [num_nodes, seq_len, hidden_dim] -> [seq_len, num_nodes, hidden_dim]
            node_features = node_features.transpose(0, 1)
        
        seq_len, num_nodes, hidden_dim = node_features.shape
        device = node_features.device
        
        # 1. 计算原始注意力矩阵
        # 对每个token位置分别计算注意力
        attention_matrices = []
        for t in range(seq_len):
            # [num_nodes, hidden_dim]
            token_features = node_features[t]
            
            # 自注意力计算
            attn_output, attn_weights = self.self_attention(
                token_features.unsqueeze(0),  # [1, num_nodes, hidden_dim]
                token_features.unsqueeze(0),
                token_features.unsqueeze(0)
            )
            
            # 获取注意力权重 [num_heads, num_nodes, num_nodes]
            if isinstance(attn_weights, tuple):
                attn_weights = attn_weights[0]
            
            # 平均多个头 [num_nodes, num_nodes]
            attn_matrix = attn_weights.mean(dim=0).squeeze(0)
            
            # 应用邻接矩阵掩码
            masked_attn = attn_matrix * adjacency_mask.unsqueeze(0).squeeze(0)
            
            # 行归一化（保证每行和为1）
            row_sum = masked_attn.sum(dim=-1, keepdim=True) + 1e-9
            normalized_attn = masked_attn / row_sum
            
            attention_matrices.append(normalized_attn)
        
        # 堆叠所有token的注意力矩阵 [seq_len, num_nodes, num_nodes]
        A_base = torch.stack(attention_matrices, dim=0)
        
        # 2. 多跳扩散
        # 对每个token位置的注意力矩阵进行扩散
        diffused_features_list = []
        
        for t in range(seq_len):
            A_t = A_base[t]  # [num_nodes, num_nodes]
            
            # 计算扩散矩阵：A_diffused = Σ(k=0 to K) θ_k * A^k
            A_diffused = torch.zeros_like(A_t)
            
            # 单位矩阵（0跳）
            A_power = torch.eye(num_nodes, device=device)
            
            # PPR权重：θ_k = α * (1-α)^k
            if self.learn_hop_weights:
                # 可学习的权重
                weights = F.softmax(self.hop_weight_params, dim=0)
            else:
                # 固定PPR权重
                weights = torch.tensor([
                    self.alpha * ((1 - self.alpha) ** k) 
                    for k in range(self.max_hop + 1)
                ], device=device)
                # 归一化
                weights = weights / weights.sum()
            
            # 聚合多跳信息
            for k in range(self.max_hop + 1):
                weight_k = weights[k]
                A_diffused += weight_k * A_power
                
                # 计算下一跳的矩阵幂（如果还有下一跳）
                if k < self.max_hop:
                    A_power = torch.mm(A_power, A_t)
                    # 重新归一化（保持数值稳定）
                    row_sum = A_power.sum(dim=-1, keepdim=True) + 1e-9
                    A_power = A_power / row_sum
            
            # 3. 应用扩散矩阵更新特征
            token_features_t = node_features[t]  # [num_nodes, hidden_dim]
            diffused_features_t = torch.mm(A_diffused, token_features_t)  # [num_nodes, hidden_dim]
            diffused_features_list.append(diffused_features_t)
        
        # 堆叠 [seq_len, num_nodes, hidden_dim]
        diffused_features = torch.stack(diffused_features_list, dim=0)
        
        # 转回原始格式 [num_nodes, seq_len, hidden_dim]
        diffused_features = diffused_features.transpose(0, 1)
        
        return diffused_features

class ImprovedGatedGCNLayer(nn.Module):
    """
    改进的GatedGCN层：结合Hop-Diffused Attention和多维边特征
    """
    def __init__(self, feature_dim, hidden_dim, dropout=0.2, edge_feature_dim=64, 
                 use_hop_diffusion=True, max_hop=2, edge_threshold=0.1, threshold_temperature=0.1,
                 learnable_threshold=True):
        super(ImprovedGatedGCNLayer, self).__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.edge_feature_dim = edge_feature_dim
        self.use_hop_diffusion = use_hop_diffusion
        self.learnable_threshold = learnable_threshold
        self.threshold_temperature = threshold_temperature
        
        # 可学习的边阈值参数（用于过滤边）
        if learnable_threshold:
            self.edge_threshold = nn.Parameter(torch.tensor(edge_threshold))
        else:
            self.register_buffer('edge_threshold', torch.tensor(edge_threshold))
        
        # 计算合理的注意力头数（确保hidden_dim能被num_heads整除）
        num_heads = compute_reasonable_num_heads(hidden_dim, max_heads=8, min_heads=1)
        
        # 节点特征投影
        self.node_projection = nn.Linear(feature_dim, hidden_dim)
        
        # Hop-Diffused Attention（可选）
        if use_hop_diffusion:
            print("Using Hop-Diffused Attention")
            self.hop_diffusion = HopDiffusedAttention(
                hidden_dim=hidden_dim,
                num_heads=num_heads,  # 使用统一的num_heads计算
                alpha=0.1,
                max_hop=max_hop,
                dropout=dropout
            )
        else:
            # 传统交叉注意力（保留原设计）
            print("Using Cross Attention")
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,  # 使用统一的num_heads计算
                dropout=dropout,
                batch_first=False
            )
        
        # 边特征处理
        self.edge_projection = nn.Sequential(
            nn.Linear(edge_feature_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # 门控机制
        # 修改：包含源节点特征 + 目标节点特征 + 边特征
        self.edge_gate = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_feature_dim, hidden_dim),  # 源节点 + 目标节点 + 边特征
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        # 消息生成：用 gate_input 直接生成消息（融合源节点、目标节点和边特征）
        self.message_generator = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_feature_dim, hidden_dim),  # 输入：源节点 + 目标节点 + 边特征
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # 位置编码（保留）
        max_nodes = 28
        pos_emb_dim = (hidden_dim + 1) // 2  # 使用向上取整，避免精度损失
        self.node_id_embedding = nn.Embedding(max_nodes, pos_emb_dim)
        max_seq_len = 8
        self.token_pos_embedding = nn.Embedding(max_seq_len, pos_emb_dim)
        
        # 消息融合
        # 修改：包含节点特征 + 邻居消息（消息已经融合了源节点、目标节点和边特征）
        self.message_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),  # 节点特征 + 邻居消息
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def _compute_adjacency_mask(self, edge_strength, use_soft_threshold=None):
        """
        计算邻接矩阵掩码（使用软阈值或硬阈值）
        
        Args:
            edge_strength: 边强度 [..., num_nodes, num_nodes] 或 [num_nodes, num_nodes]
            use_soft_threshold: 是否使用软阈值（None时根据self.training和self.learnable_threshold自动选择）
        
        Returns:
            adjacency_mask: 邻接矩阵掩码，形状与edge_strength相同
        """
        if use_soft_threshold is None:
            use_soft_threshold = self.training and self.learnable_threshold
        
        if use_soft_threshold:
            # 训练时且使用可学习参数：使用软阈值（可微，支持梯度反向传播）
            adjacency_mask = torch.sigmoid(
                (edge_strength - self.edge_threshold) / self.threshold_temperature
            )
        else:
            # 推理时或固定阈值：使用硬阈值（快速，明确的0/1）
            threshold_val = self.edge_threshold.item() if isinstance(self.edge_threshold, nn.Parameter) else float(self.edge_threshold)
            adjacency_mask = (edge_strength > threshold_val).float()
        
        return adjacency_mask
    
    def _hop_diffusion_batch(self, projected, adjacency_mask):
        """
        批处理版本的Hop-Diffused Attention（节点级别聚合版本）
        
        修改：节点特征现在直接就是CLS token，不需要提取
        projected: [batch_size, max_nodes, hidden_dim] - 已经是CLS token
        """
        # projected: [batch_size, max_nodes, hidden_dim] - 已经是CLS token
        # adjacency_mask: [batch_size, max_nodes, max_nodes]
        # node_mask: [batch_size, max_nodes]
        batch_size, max_nodes, hidden_dim = projected.shape
        device = projected.device
        
        # 1. 节点embedding就是projected本身（已经是CLS token）
        node_embeddings = projected  # [batch_size, max_nodes, hidden_dim]
        
        # 2. 计算注意力矩阵（基于节点embedding，真正的批处理版本）
        # 优化：使用批处理注意力计算，避免循环
        # MultiheadAttention期望: [seq_len, batch_size, embed_dim]，batch_first=False
        # 将 [batch_size, max_nodes, hidden_dim] 重塑为 [max_nodes, batch_size, hidden_dim]
        node_emb_transposed = node_embeddings.transpose(0, 1)  # [max_nodes, batch_size, hidden_dim]
        
        attn_output, attn_weights = self.hop_diffusion.self_attention(
            node_emb_transposed,  # [max_nodes, batch_size, hidden_dim]
            node_emb_transposed,
            node_emb_transposed
        )
        
        # PyTorch MultiheadAttention返回的attn_weights格式：
        # - batch_first=False时: [batch_size, seq_len, seq_len] (已对所有头平均)
        # - 如果返回tuple，取第一个元素
        if isinstance(attn_weights, tuple):
            attn_weights = attn_weights[0]
        
        # attn_weights已经是[batch_size, max_nodes, max_nodes]格式
        # 对应论文公式(5): A'_{i,j} = Softmax_j(q_vi^T * k_vj / sqrt(d))
        # 其中i,j对应节点索引，已经对所有注意力头进行了平均
        A_base = attn_weights  # [batch_size, max_nodes, max_nodes]
        
        # 3. 应用邻接矩阵掩码（批处理）
        masked_attn = A_base * adjacency_mask  # [batch_size, max_nodes, max_nodes]
        
        # 行归一化（批处理）
        row_sum = masked_attn.sum(dim=-1, keepdim=True) + 1e-9  # [batch_size, max_nodes, 1]
        A_base = masked_attn / row_sum  # [batch_size, max_nodes, max_nodes]
        
        # 4. 多跳扩散（批处理版本）
        # 计算扩散矩阵：A_diffused = Σ(k=0 to K) θ_k * A^k
        A_diffused = torch.zeros(batch_size, max_nodes, max_nodes, device=device, dtype=projected.dtype)
        
        # PPR权重（对所有batch相同）
        if self.hop_diffusion.learn_hop_weights:
            weights = F.softmax(self.hop_diffusion.hop_weight_params, dim=0)
        else:
            weights = torch.tensor([
                self.hop_diffusion.alpha * ((1 - self.hop_diffusion.alpha) ** k)
                for k in range(self.hop_diffusion.max_hop + 1)
            ], device=device)
            weights = weights / weights.sum()
        
        # 单位矩阵（0跳）批处理版本
        A_power = torch.eye(max_nodes, device=device).unsqueeze(0).expand(batch_size, -1, -1)  # [batch_size, max_nodes, max_nodes]
        
        # 聚合多跳信息（批处理）
        for k in range(self.hop_diffusion.max_hop + 1):
            weight_k = weights[k]
            A_diffused = A_diffused + weight_k * A_power  # [batch_size, max_nodes, max_nodes]
            
            # 计算下一跳的矩阵幂（如果还有下一跳）
            if k < self.hop_diffusion.max_hop:
                A_power = torch.bmm(A_power, A_base)  # [batch_size, max_nodes, max_nodes]
                # 重新归一化（保持数值稳定）
                row_sum = A_power.sum(dim=-1, keepdim=True) + 1e-9
                A_power = A_power / row_sum
        
        # 5. 应用扩散矩阵更新节点embedding（批处理）
        # node_embeddings: [batch_size, max_nodes, hidden_dim]
        # A_diffused: [batch_size, max_nodes, max_nodes]
        updated_node_embeddings = torch.bmm(A_diffused, node_embeddings)  # [batch_size, max_nodes, hidden_dim]
        
        # 6. 返回更新后的节点embedding（已经是CLS token，不需要写回）
        return updated_node_embeddings  # [batch_size, max_nodes, hidden_dim]
    
    def _cross_attention_batch(self, projected, node_mask):
        """
        批处理版本的交叉注意力
        修改：节点特征现在直接就是CLS token，不需要对每个token位置处理
        """
        # projected: [batch_size, max_nodes, hidden_dim] - 已经是CLS token
        # 直接返回，不需要额外的处理
        return projected  # [batch_size, max_nodes, hidden_dim]
    
    def _edge_gating_batch(self, structural_features, edge_features, adjacency_mask, node_mask):
        """
        批处理版本的边特征门控
        修改：节点特征现在直接就是CLS token，不需要提取
        structural_features: [batch_size, max_nodes, hidden_dim] - 已经是CLS token
        adjacency_mask: [batch_size, max_nodes, max_nodes] - 邻接矩阵，标识哪些节点之间有连接
        """
        # structural_features: [batch_size, max_nodes, hidden_dim] - 已经是CLS token
        batch_size, max_nodes, hidden_dim = structural_features.shape
        device = structural_features.device
        
        # 1. 节点embedding就是structural_features本身（已经是CLS token）
        node_embeddings = structural_features  # [batch_size, max_nodes, hidden_dim]
        
        # 2. 边特征投影（批处理）
        # edge_features: [batch_size, max_nodes, max_nodes, edge_feature_dim]
        edge_proj = edge_features.view(batch_size * max_nodes * max_nodes, -1)  # [batch_size * max_nodes * max_nodes, edge_feature_dim]
        edge_proj = self.edge_projection(edge_proj)  # [batch_size * max_nodes * max_nodes, hidden_dim]
        edge_proj = edge_proj.view(batch_size, max_nodes, max_nodes, hidden_dim)  # [batch_size, max_nodes, max_nodes, hidden_dim]
        
        # 3. 门控计算（基于节点embedding，批处理）
        # 修改：对于边(i,j)，应该使用源节点i和目标节点j的特征
        # 源节点特征：扩展为 [batch_size, max_nodes, max_nodes, hidden_dim]
        source_node_feat = node_embeddings.unsqueeze(2).expand(-1, -1, max_nodes, -1)  # [batch_size, max_nodes, max_nodes, hidden_dim]
        # source_node_feat[:, i, j, :] = node_embeddings[:, i, :] (源节点i的特征)
        
        # 目标节点特征：扩展为 [batch_size, max_nodes, max_nodes, hidden_dim]
        target_node_feat = node_embeddings.unsqueeze(1).expand(-1, max_nodes, -1, -1)  # [batch_size, max_nodes, max_nodes, hidden_dim]
        # target_node_feat[:, i, j, :] = node_embeddings[:, j, :] (目标节点j的特征)
        
        # 拼接：源节点特征 + 目标节点特征 + 边特征
        gate_input = torch.cat([source_node_feat, target_node_feat, edge_features], dim=-1)  # [batch_size, max_nodes, max_nodes, 2*hidden_dim + edge_feature_dim]
        gate_input_flat = gate_input.view(batch_size * max_nodes * max_nodes, -1)
        
        # 3.1 计算门控权重
        gate_weights = self.edge_gate(gate_input_flat)  # [batch_size * max_nodes * max_nodes, hidden_dim]
        gate_weights = gate_weights.view(batch_size, max_nodes, max_nodes, hidden_dim)
        
        # 3.2 用 gate_input 生成消息（融合源节点、目标节点和边特征）
        # 修改：直接用 gate_input 变换生成消息，更符合消息传递机制
        messages = self.message_generator(gate_input_flat)  # [batch_size * max_nodes * max_nodes, hidden_dim]
        messages = messages.view(batch_size, max_nodes, max_nodes, hidden_dim)
        
        # 4. 应用门控权重到消息
        gated_messages = messages * gate_weights  # [batch_size, max_nodes, max_nodes, hidden_dim]
        
        # 5. 聚合邻居消息（使用邻接矩阵和node_mask）
        # 修改：使用邻接矩阵，只聚合有连接的邻居的消息
        # 5.1 应用邻接矩阵（只保留有连接的边）
        adjacency_expanded = adjacency_mask.unsqueeze(-1)  # [batch_size, max_nodes, max_nodes, 1]
        gated_messages = gated_messages * adjacency_expanded  # 只保留有连接的边的消息
        
        # 5.2 应用node_mask（排除padding节点）
        if node_mask is not None:
            mask_expanded = node_mask.unsqueeze(2).float()  # [batch_size, max_nodes, 1]
            gated_messages = gated_messages * mask_expanded.unsqueeze(-1)  # 应用mask
            # 计算每个节点的真实邻居数量（有连接且不是padding的节点）
            neighbor_counts = (adjacency_mask * node_mask.unsqueeze(1).float()).sum(dim=2, keepdim=True) + 1e-9  # [batch_size, max_nodes, 1]
            neighbor_agg = gated_messages.sum(dim=2) / neighbor_counts  # [batch_size, max_nodes, hidden_dim]
        else:
            # 只使用邻接矩阵计算邻居数量
            neighbor_counts = adjacency_mask.sum(dim=2, keepdim=True) + 1e-9  # [batch_size, max_nodes, 1]
            neighbor_agg = gated_messages.sum(dim=2) / neighbor_counts  # [batch_size, max_nodes, hidden_dim]
        
        # 6. 融合节点特征和邻居消息
        fused_input = torch.cat([node_embeddings, neighbor_agg], dim=-1)  # [batch_size, max_nodes, 2*hidden_dim]
        fused_flat = fused_input.view(batch_size * max_nodes, -1)
        fused = self.message_fusion(fused_flat)  # [batch_size * max_nodes, hidden_dim]
        fused = fused.view(batch_size, max_nodes, hidden_dim)
        
        return fused  # [batch_size, max_nodes, hidden_dim]
    
    def _compute_hop_distances(self, edge_features, threshold=None):
        """
        从边特征计算跳数距离矩阵
        基于边特征的强度构建邻接矩阵，然后计算最短路径
        
        Args:
            edge_features: [num_nodes, num_nodes, edge_feature_dim]
            threshold: 边强度阈值（如果为None，使用self.edge_threshold）
        Returns:
            hop_distances: [num_nodes, num_nodes] - 节点间的跳数距离
        """
        num_nodes = edge_features.shape[0]
        device = edge_features.device
        
        # 使用边特征的第一维作为边强度
        edge_strength = edge_features[:, :, 0].abs()  # [num_nodes, num_nodes]
        
        # 构建二值邻接矩阵（基于阈值）
        # 对于跳数距离计算，使用硬阈值（需要明确的0/1值）
        if threshold is None:
            threshold = self.edge_threshold.item() if isinstance(self.edge_threshold, nn.Parameter) else self.edge_threshold
        adjacency = (edge_strength > threshold).float()
        # 使用非就地操作添加自环（虽然这里不需要梯度，但为了一致性）
        eye_mask = torch.eye(num_nodes, device=device, dtype=adjacency.dtype)
        adjacency = adjacency + (1.0 - adjacency) * eye_mask  # 只在对角线上设置1，其他地方保持原值
        
        # 使用BFS计算最短路径（跳数）
        hop_distances = torch.full((num_nodes, num_nodes), float('inf'), device=device)
        hop_distances.fill_diagonal_(0)
        
        # 简化的最短路径计算（Floyd-Warshall的简化版）
        for k in range(num_nodes):
            for i in range(num_nodes):
                for j in range(num_nodes):
                    if adjacency[i, k] > 0 and adjacency[k, j] > 0:
                        hop_distances[i, j] = min(
                            hop_distances[i, j],
                            hop_distances[i, k] + hop_distances[k, j]
                        )
        
        # 将inf替换为最大跳数
        max_hop = int(hop_distances[hop_distances != float('inf')].max().item() + 1) if (hop_distances != float('inf')).any() else 2
        hop_distances[hop_distances == float('inf')] = max_hop
        
        return hop_distances.int()
    
    def forward(self, node_features, edge_features, node_mask=None):
        """
        前向传播（支持批处理和单个样本）
        
        Args:
            node_features: [num_nodes, feature_dim] 或 [batch_size, max_nodes, feature_dim] - 只有CLS token
            edge_features: [num_nodes, num_nodes, edge_feature_dim] 或 [batch_size, max_nodes, max_nodes, edge_feature_dim]
            node_mask: Optional [max_nodes] 或 [batch_size, max_nodes] - True表示真实节点，False表示padding
        Returns:
            updated_node_features: [num_nodes, hidden_dim] 或 [batch_size, max_nodes, hidden_dim] - 只有CLS token
        """
        # 检测输入是否有batch维度
        is_batch = node_features.dim() == 3
        
        if is_batch:
            # 批处理模式
            # 修改：节点特征现在是 [batch_size, max_nodes, feature_dim]（只有CLS token），不再是 [batch_size, max_nodes, seq_len, feature_dim]
            batch_size, max_nodes, feature_dim = node_features.shape
            device = next(self.parameters()).device
            
            # 1. 节点特征投影（只有CLS token，不需要seq_len维度）
            # Reshape为 [batch_size * max_nodes, feature_dim] -> [batch_size * max_nodes, hidden_dim]
            projected = node_features.view(batch_size * max_nodes, feature_dim)
            projected = self.node_projection(projected)  # [batch_size * max_nodes, hidden_dim]
            projected = projected.view(batch_size, max_nodes, self.hidden_dim)  # [batch_size, max_nodes, hidden_dim] - 只有CLS token
            
            # 2. 构建邻接矩阵掩码（基于边特征）
            edge_strength = edge_features[:, :, :, 0].abs()  # [batch_size, max_nodes, max_nodes]
            adjacency_mask = self._compute_adjacency_mask(edge_strength)
            # 使用非就地操作添加自环（避免梯度计算错误）
            eye_mask = torch.eye(max_nodes, device=device, dtype=adjacency_mask.dtype).unsqueeze(0).expand(batch_size, -1, -1)  # [batch_size, max_nodes, max_nodes]
            adjacency_mask = adjacency_mask + (1.0 - adjacency_mask) * eye_mask  # 只在对角线上设置1，其他地方保持原值
            
            # 如果提供了node_mask，应用到邻接矩阵
            if node_mask is not None:
                # node_mask: [batch_size, max_nodes]
                mask_expanded = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)  # [batch_size, max_nodes, max_nodes]
                adjacency_mask = adjacency_mask * mask_expanded.float()
            
            # 3. 结构信息聚合
            if self.use_hop_diffusion:
                # 批处理版本的Hop-Diffused Attention
                structural_features = self._hop_diffusion_batch(projected, adjacency_mask)
            else:
                # 传统交叉注意力（批处理版本）
                structural_features = self._cross_attention_batch(projected, node_mask)
            
            # 4. 边特征门控（批处理版本）
            updated_features = self._edge_gating_batch(structural_features, edge_features, adjacency_mask, node_mask)  # [batch_size, max_nodes, hidden_dim]
            
            # 5. 残差连接和归一化
            # 使用structural_features作为残差连接（而不是projected），更符合设计意图
            # LayerNorm需要在节点维度上应用
            updated_features = updated_features.view(batch_size * max_nodes, self.hidden_dim)
            structural_features_flat = structural_features.view(batch_size * max_nodes, self.hidden_dim)
            updated_features = self.layer_norm(structural_features_flat + updated_features)
            updated_features = self.dropout(updated_features)
            updated_features = updated_features.view(batch_size, max_nodes, self.hidden_dim)
            
            return updated_features  # [batch_size, max_nodes, hidden_dim]
        else:
            # 单个样本模式：直接转换为批处理格式，复用批处理版本的代码
            # 检查输入维度：如果是 [num_nodes, seq_len, feature_dim]，只使用CLS token
            if node_features.dim() == 3 and node_features.shape[1] > 1:
                node_features = node_features[:, 0, :]  # [num_nodes, feature_dim] - 只使用CLS token
            
            # 转换为批处理格式（batch_size=1），直接复用批处理版本的代码
            node_features_batch = node_features.unsqueeze(0)  # [1, num_nodes, feature_dim]
            edge_features_batch = edge_features.unsqueeze(0)  # [1, num_nodes, num_nodes, edge_feature_dim]
            node_mask_batch = torch.ones(1, node_features.shape[0], dtype=torch.bool, device=node_features.device)  # [1, num_nodes]
            
            # 直接调用批处理版本的forward（递归调用）
            updated_features_batch = self.forward(node_features_batch, edge_features_batch, node_mask_batch)  # [1, num_nodes, hidden_dim]
            
            # 移除批处理维度
            return updated_features_batch.squeeze(0)  # [num_nodes, hidden_dim]

class PsychologyInformedGNNModule(nn.Module):
    """
    Psychology-Informed Graph Neural Network Module
    
    Corresponds to "psychology-informed graph neural network" in Psy-Graph framework.
    Encodes psychological theories into a 28-node prior graph with facial action units (16 nodes) 
    and acoustic features (12 nodes). Multi-dimensional edges encode inter-node association patterns.
    
    输入：
    - au_descriptions_list: List[List[str]] - 每个样本的AU描述列表
    - acoustic_features_list: List[Dict] - 每个样本的声学特征字典
    
    输出：
    - acoustic_features: [batch_size, 8, hidden_dim] - 声学子图特征
    - visual_features: [batch_size, 8, hidden_dim] - 视觉子图特征
    - features: [batch_size, 8, hidden_dim] - 完整子图特征
    
    设计：
    - 先验数据（node_embeddings和edge_features）提前计算好并保存
    - 模块只负责加载先验数据和进行前向推理
    """
    def __init__(self, 
                 hidden_dim=128,
                 edge_feature_dim=64,
                 feature_dim=768,  # BERT输出维度
                 max_seq_len=8,
                 num_nodes=28,
                 prior_data_path=None,
                 dropout=0.40,
                 use_hop_diffusion=True,
                 max_hop=2,
                 trainable=True,
                 pretrained_path=None,
                 use_psychology_moe=True,
                 moe_top_k=2,
                 moe_hidden_dim=256,
                 expert_warmup_epochs=15,
                 num_aus=8,
                 use_gated_aggregation=False):
        """
        Args:
            trainable: 模块参数是否可训练（True=端到端训练，False=冻结参数）
            pretrained_path: 预训练权重路径（如果提供，将加载预训练权重）
            use_psychology_moe: 是否使用心理学GraphMoE增强特征（默认False）
            moe_top_k: 每次激活的专家数（默认2）
            moe_hidden_dim: MoE专家网络的隐藏层维度（默认256）
        """
        super(PsychologyInformedGNNModule, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.edge_feature_dim = edge_feature_dim
        self.feature_dim = feature_dim
        self.max_seq_len = max_seq_len
        self.num_nodes = num_nodes
        self.use_psychology_moe = use_psychology_moe
        self.expert_warmup_epochs = expert_warmup_epochs  # 专家预热epoch数
        self.current_epoch = expert_warmup_epochs  # 当前epoch（需要在训练时更新）
        self.num_aus = num_aus  # 使用的AU数量（用于记录，实际限制在psygraph中完成）
        self.use_gated_aggregation = use_gated_aggregation  # 是否使用门控聚合
        
        # 定义28个图节点名称
        self.node_names = [
            # 16个AU节点
            'raise inner brow', 'raise outer brow', 'lower brow', 'raise upper lid', 
            'raise cheek', 'tighten lid', 'wrinkle nose', 'raise upper lip',
            'pull lip corner', 'depress lip corner', 'stretch lip', 'tighten lip',
            'part lip', 'drop jaw', 'suck lip', 'blink',
            # 12个声学特征节点
            'loudness low', 'loudness normal', 'loudness high',
            'jitter low', 'jitter normal', 'jitter high',
            'shimmer low', 'shimmer normal', 'shimmer high',
            'pitch low', 'pitch normal', 'pitch high'
        ]
        
        assert len(self.node_names) == num_nodes, f"Expected {num_nodes} nodes, got {len(self.node_names)}"
        
        # 可插拔GCN层（核心模块）
        self.gcn_layer = ImprovedGatedGCNLayer(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            edge_feature_dim=edge_feature_dim,
            use_hop_diffusion=use_hop_diffusion,
            max_hop=max_hop
        )
        
        # 子图聚合层（用于聚合节点特征为子图特征）
        self._init_subgraph_aggregation()
        
        # Interaction-Aware Mixture of Experts (用于特征增强和interaction loss计算)
        # Corresponds to "interaction-aware mixture of experts" in Psy-Graph framework
        if use_psychology_moe and InteractionAwareMoE is not None:
            self.interaction_moe = InteractionAwareMoE(
                hidden_dim=hidden_dim,
                expert_hidden_dim=moe_hidden_dim,
                embedding_dim=hidden_dim,  # embedding维度与hidden_dim相同，确保输出维度一致
                num_expert_layers=2,
                router_hidden_dim=moe_hidden_dim,
                num_router_layers=2,
                dropout=dropout,
                temperature=1.0,
                use_hinge_for_synergy=True,
                synergy_margin=1.0,
                use_prior_bias=True,  # 使用先验偏好约束引导路由器学习
                prior_bias_weight=1.0  # 先验偏好损失权重（增大以加强约束效果）
            )
            print(f" [GNN内部] Interaction-Aware MoE模块已启用（4个专家：Uni-A, Uni-V, Syn, Red）")
        else:
            self.interaction_moe = None
            if use_psychology_moe:
                print(f"  [GNN内部] Interaction-Aware MoE模块未启用（模块导入失败，InteractionAwareMoE={InteractionAwareMoE}）")
            else:
                print(f"  [GNN内部] Interaction-Aware MoE模块未启用（use_psychology_moe={use_psychology_moe}）")
        
        # 子图特征与原始模态特征的融合参数（用于有效增强原始模态特征）
        # 可学习的融合权重，通过sigmoid归一化到[0,1]范围
        self.fusion_alpha_audio = nn.Parameter(torch.zeros(1))  # 音频模态的融合权重
        self.fusion_alpha_visual = nn.Parameter(torch.zeros(1))  # 视觉模态的融合权重
        self.fusion_alpha_text = nn.Parameter(torch.zeros(1))     # 文本模态的融合权重
        
        # 加载预计算的先验数据
        self._load_prior_data(prior_data_path)
        
        # 加载预训练权重（如果提供）
        if pretrained_path is not None:
            self.load_pretrained(pretrained_path)
        
        # 设置参数是否可训练
        self.set_trainable(trainable)
    
    def set_trainable(self, trainable=True):
        """设置模块参数是否可训练"""
        for param in self.parameters():
            param.requires_grad = trainable
    
    def load_pretrained(self, pretrained_path):
        """加载预训练权重"""
        if pretrained_path is not None and os.path.exists(pretrained_path):
            try:
                checkpoint = torch.load(pretrained_path, map_location='cpu')
                # 如果checkpoint包含state_dict键，则使用它；否则直接使用checkpoint
                state_dict = checkpoint.get('state_dict', checkpoint)
                self.load_state_dict(state_dict, strict=False)
                print(f" 预训练权重加载成功: {pretrained_path}")
            except Exception as e:
                print(f"  预训练权重加载失败: {e}")
        else:
            if pretrained_path is not None:
                print(f"  预训练权重文件不存在: {pretrained_path}")
    
    def _init_subgraph_aggregation(self):
        """初始化子图聚合层"""
        # 注意力聚合
        self.attn_hidden = nn.Linear(self.hidden_dim, self.hidden_dim // 2, bias=True)
        self.attn_out = nn.Linear(self.hidden_dim // 2, 1, bias=False)
        
        # 门控聚合（可选）
        self.gate_hidden = nn.Linear(self.hidden_dim, self.hidden_dim // 2, bias=True)
        self.gate_out = nn.Linear(self.hidden_dim // 2, self.hidden_dim, bias=True)
        
        # 图规模编码
        self.fusion_size_mlp = nn.Sequential(
            nn.Linear(1, 16), nn.ReLU(),
            nn.Linear(16, 1)
        )
        
        # 最终投影（根据是否使用门控聚合调整输入维度）
        # 如果使用门控聚合：输入是2*hidden_dim（attn + gate）
        # 如果不使用门控聚合：输入是hidden_dim（只有attn）
        if self.use_gated_aggregation:
            self.readout_projector = nn.Sequential(
                nn.Linear(2 * self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(self.hidden_dim)
            )
        else:
            self.readout_projector = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(self.hidden_dim)
            )
    
    def _load_prior_data(self, prior_data_path):
        """加载预计算的先验数据"""
        # 如果没有提供路径，使用默认路径（BERT版本）
        if prior_data_path is None:
            prior_data_path = '/share/home/zhengky/psychology_prior_data_bert.pkl'
        
        if prior_data_path and os.path.exists(prior_data_path):
            try:
                import pickle
                with open(prior_data_path, 'rb') as f:
                    prior_data = pickle.load(f)
                
                # 加载节点嵌入（统一转换为float32，模型转换时会自动处理）
                if 'node_embeddings' in prior_data:
                    node_emb = prior_data['node_embeddings']
                    if isinstance(node_emb, torch.Tensor):
                        node_emb = node_emb.float()  # 统一转换为float32
                    # 验证维度匹配
                    if node_emb.shape[2] != self.feature_dim:
                        raise ValueError(
                            f"节点嵌入维度不匹配: 数据文件中的feature_dim={node_emb.shape[2]}, "
                            f"但代码中feature_dim={self.feature_dim}。请确保使用正确的先验数据文件。"
                        )
                    self.register_buffer('node_embeddings', node_emb)
                    model_name = prior_data.get('model_name', 'unknown')
                    print(f" 节点嵌入已加载: {self.node_embeddings.shape}, dtype: {self.node_embeddings.dtype}, 模型: {model_name}")
                else:
                    raise ValueError("prior_data中缺少node_embeddings")
                
                # 加载边特征（统一转换为float32，模型转换时会自动处理）
                if 'edge_features' in prior_data:
                    edge_feat = prior_data['edge_features']
                    if isinstance(edge_feat, torch.Tensor):
                        edge_feat = edge_feat.float()  # 统一转换为float32
                    # 验证维度匹配
                    if edge_feat.shape[2] != self.edge_feature_dim:
                        raise ValueError(
                            f"边特征维度不匹配: 数据文件中的edge_feature_dim={edge_feat.shape[2]}, "
                            f"但代码中edge_feature_dim={self.edge_feature_dim}"
                        )
                    self.register_buffer('edge_features', edge_feat)
                    print(f" 边特征已加载: {self.edge_features.shape}, dtype: {self.edge_features.dtype}")
                else:
                    raise ValueError("prior_data中缺少edge_features")
                    
            except Exception as e:
                print(f"  加载先验数据失败: {e}")
                raise
        else:
            # 如果没有提供路径，使用零初始化（用于测试）
            print("  未提供先验数据路径，使用零初始化")
            self.register_buffer('node_embeddings', 
                                torch.zeros(self.num_nodes, self.max_seq_len, self.feature_dim))
            self.register_buffer('edge_features',
                                torch.zeros(self.num_nodes, self.num_nodes, self.edge_feature_dim))
    
    def _get_present_node_indices(self, au_descriptions, acoustic_features):
        """根据当前样本的AU和声学特征，获取出现的节点索引"""
        present_indices = []
        
        # AU节点索引（0-15）
        for i, au_name in enumerate(self.node_names[:16]):
            if au_name in au_descriptions:
                present_indices.append(i)
        
        # 声学特征节点索引（16-27）
        for feature, value in acoustic_features.items():
            node_name = f"{feature} {value}"
            if node_name in self.node_names[16:]:
                idx = self.node_names.index(node_name)
                present_indices.append(idx)
        
        return present_indices
    
    def _get_visual_node_indices(self, au_descriptions):
        """获取视觉节点索引"""
        visual_indices = []
        for i, au_name in enumerate(self.node_names[:16]):
            if au_name in au_descriptions:
                visual_indices.append(i)
        return visual_indices
    
    def _get_acoustic_node_indices(self, acoustic_features):
        """获取声学节点索引"""
        acoustic_indices = []
        for feature, value in acoustic_features.items():
            node_name = f"{feature} {value}"
            if node_name in self.node_names[16:]:
                idx = self.node_names.index(node_name)
                acoustic_indices.append(idx)
        return acoustic_indices
    
    def _aggregate_subgraph_features(self, node_features, present_nodes):
        """
        聚合子图特征（原始版本，不使用mask）
        Args:
            node_features: [subgraph_nodes, seq_len, hidden_dim]
            present_nodes: List[int] - 出现的节点索引
        Returns:
            subgraph_feature: [seq_len, hidden_dim]
        """
        subgraph_nodes = node_features.shape[0]
        seq_len = node_features.shape[1]
        device = node_features.device
        
        aggregated_list = []
        for t in range(seq_len):
            token_features = node_features[:, t, :]  # [subgraph_nodes, hidden_dim]
            
            # 注意力聚合
            attn_scores = self.attn_out(torch.tanh(self.attn_hidden(token_features)))  # [subgraph_nodes, 1]
            attn_weights = F.softmax(attn_scores, dim=0)
            attn_agg = (token_features * attn_weights).sum(dim=0)  # [hidden_dim]
            
            # 门控聚合（可选）
            if self.use_gated_aggregation:
                gate_scores = torch.sigmoid(self.gate_out(torch.tanh(self.gate_hidden(token_features))))  # [subgraph_nodes, hidden_dim]
                gate_agg = (token_features * gate_scores).mean(dim=0)  # [hidden_dim]
                # 融合：注意力 + 门控
                combined = torch.cat([attn_agg, gate_agg], dim=-1)  # [2*hidden_dim]
            else:
                # 只使用注意力聚合
                combined = attn_agg  # [hidden_dim]
            
            # 图规模编码
            size_encoding = self.fusion_size_mlp(torch.tensor([[subgraph_nodes / self.num_nodes]], device=device))
            size_weight = torch.sigmoid(size_encoding).squeeze()  # 从[1, 1]变成标量或[1]，确保可以广播
            
            # 融合
            fused = self.readout_projector(combined)  # [hidden_dim]
            fused = fused * size_weight  # [hidden_dim] * 标量 = [hidden_dim]
            
            aggregated_list.append(fused)
        
        # 堆叠 [seq_len, hidden_dim]
        subgraph_feature = torch.stack(aggregated_list, dim=0)
        return subgraph_feature
    
    def _aggregate_subgraph_features_cls(self, node_features, mask):
        """
        聚合子图特征（CLS token版本，使用mask）
        修改：节点特征现在只有CLS token，不需要对每个token位置聚合
        Args:
            node_features: [max_nodes, hidden_dim] - 只有CLS token，可能包含padding节点
            mask: [max_nodes] - True表示真实节点，False表示padding节点
        Returns:
            subgraph_feature: [hidden_dim]
        """
        max_nodes, hidden_dim = node_features.shape
        device = node_features.device
        
        # 计算真实节点数量
        num_real_nodes = mask.sum().item()
        if num_real_nodes == 0:
            # 没有真实节点，返回零向量
            return torch.zeros(hidden_dim, device=device, dtype=node_features.dtype)
        
        # 使用mask过滤padding节点
        masked_features = node_features[mask]  # [num_real_nodes, hidden_dim]
        
        # 注意力聚合（只在真实节点上计算）
        attn_scores = self.attn_out(torch.tanh(self.attn_hidden(masked_features)))  # [num_real_nodes, 1]
        attn_weights = F.softmax(attn_scores, dim=0)
        attn_agg = (masked_features * attn_weights).sum(dim=0)  # [hidden_dim]
        
        # 门控聚合（可选，只在真实节点上计算）
        if self.use_gated_aggregation:
            gate_scores = torch.sigmoid(self.gate_out(torch.tanh(self.gate_hidden(masked_features))))  # [num_real_nodes, hidden_dim]
            gate_agg = (masked_features * gate_scores).mean(dim=0)  # [hidden_dim]
            # 融合：注意力 + 门控
            combined = torch.cat([attn_agg, gate_agg], dim=-1)  # [2*hidden_dim]
        else:
            # 只使用注意力聚合
            combined = attn_agg  # [hidden_dim]
        
        # 图规模编码（使用真实节点数量）
        size_encoding = self.fusion_size_mlp(torch.tensor([[num_real_nodes / self.num_nodes]], device=device))
        size_weight = torch.sigmoid(size_encoding).squeeze()
        
        # 融合
        fused = self.readout_projector(combined)  # [hidden_dim]
        fused = fused * size_weight  # [hidden_dim] * 标量 = [hidden_dim]
        
        return fused  # [hidden_dim]
    
    def _aggregate_subgraph_features_cls_batch(self, node_features, masks):
        """
        批处理版本的子图特征聚合（CLS token版本）
        Args:
            node_features: [batch_size, max_nodes, hidden_dim] - 只有CLS token，可能包含padding节点
            masks: [batch_size, max_nodes] - True表示真实节点，False表示padding节点
        Returns:
            subgraph_features: [batch_size, hidden_dim]
        """
        batch_size, max_nodes, hidden_dim = node_features.shape
        
        # 批处理聚合：对每个样本分别聚合（因为每个样本的mask不同，难以完全向量化）
        batch_features = []
        for i in range(batch_size):
            feature = self._aggregate_subgraph_features_cls(node_features[i], masks[i])
            batch_features.append(feature)
        
        return torch.stack(batch_features, dim=0)  # [batch_size, hidden_dim]
    
    def set_epoch(self, epoch):
        """设置当前epoch（用于专家预热和路由器warmup）"""
        self.current_epoch = epoch
    
    def forward(self, au_descriptions_list, acoustic_features_list, valence_labels=None,
                modality_features_dict=None, use_raw_for_router=False, h_a_raw=None, h_v_raw=None, h_t_raw=None,
                acoustic_desc_encoded=None, au_desc_encoded=None, all_desc_encoded=None):
        """
        前向传播（批处理版本，使用padding + mask）
        
        Args:
            au_descriptions_list: List[List[str]] - 每个样本的AU描述列表
            acoustic_features_list: List[Dict] - 每个样本的声学特征字典
            valence_labels: Optional[torch.Tensor] - 效价标签 [batch_size]，用于Russell损失计算
            modality_features_dict: Optional[Dict] - 原始模态特征字典，用于MoE协同专家
                {
                    'audio': [batch_size, seq_len, hidden_dim],  # 可选
                    'visual': [batch_size, seq_len, hidden_dim],  # 可选
                    'text': [batch_size, seq_len, hidden_dim]  # 可选
                }
            use_raw_for_router: bool - 是否使用原始特征作为路由器输入
            h_a_raw: Optional[torch.Tensor] - 原始音频特征 [batch_size, seq_len, hidden_dim]，用于Audio路由器
            h_v_raw: Optional[torch.Tensor] - 原始视频特征 [batch_size, seq_len, hidden_dim]，用于Video路由器
            h_t_raw: Optional[torch.Tensor] - 原始文本特征 [batch_size, seq_len, hidden_dim]，用于Text路由器
            acoustic_desc_encoded: Optional[torch.Tensor] - 声学描述编码 [batch_size, seq_len, hidden_dim]，用于专家预热阶段
            au_desc_encoded: Optional[torch.Tensor] - AU描述编码 [batch_size, seq_len, hidden_dim]，用于专家预热阶段
            all_desc_encoded: Optional[torch.Tensor] - 所有特征描述编码 [batch_size, seq_len, hidden_dim]，用于专家预热阶段
        
        Returns:
            dict: {
                'acoustic_features': [batch_size, 8, hidden_dim],
                'visual_features': [batch_size, 8, hidden_dim],
                'features': [batch_size, 8, hidden_dim],
                'interaction_results': {
                    'losses': {
                        'uni_a': scalar,
                        'uni_v': scalar,
                        'syn': scalar,
                        'red': scalar,
                        'total': scalar,
                        'total': scalar
                    }
                } (如果valence_labels不为None)
            }
        """
        batch_size = len(au_descriptions_list)
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        
        # 1. 收集所有样本的子图信息
        all_present_nodes = []
        all_node_features = []
        all_edge_features = []
        all_visual_node_indices = []  # 每个样本在子图中的视觉节点索引
        all_acoustic_node_indices = []  # 每个样本在子图中的声学节点索引
        all_original_node_indices = []  # 原始节点索引（用于后续提取）
        
        for i in range(batch_size):
            # 获取当前样本出现的节点索引
            present_nodes = self._get_present_node_indices(
                au_descriptions_list[i],
                acoustic_features_list[i]
            )
            
            all_present_nodes.append(present_nodes)
            all_original_node_indices.append(present_nodes)
            
            if not present_nodes:
                # 空子图，后续会处理
                all_node_features.append(None)
                all_edge_features.append(None)
                all_visual_node_indices.append([])
                all_acoustic_node_indices.append([])
                continue
            
            # 提取子图的节点特征和边特征
            # 修改：从一开始就只使用CLS token（位置0）作为节点特征
            # 这样更合理，因为节点特征应该是节点的整体语义表示，而不是token序列
            node_features = self.node_embeddings[present_nodes][:, 0, :]  # [subgraph_nodes, feature_dim] - 只使用CLS token
            edge_features = self.edge_features[present_nodes][:, present_nodes]  # [subgraph_nodes, subgraph_nodes, edge_feature_dim]
            
            all_node_features.append(node_features)
            all_edge_features.append(edge_features)
            
            # 记录视觉和声学节点在子图中的索引
            visual_nodes = self._get_visual_node_indices(au_descriptions_list[i])
            visual_nodes_in_subgraph = [present_nodes.index(n) for n in visual_nodes if n in present_nodes]
            all_visual_node_indices.append(visual_nodes_in_subgraph)
            
            acoustic_nodes = self._get_acoustic_node_indices(acoustic_features_list[i])
            acoustic_nodes_in_subgraph = [present_nodes.index(n) for n in acoustic_nodes if n in present_nodes]
            all_acoustic_node_indices.append(acoustic_nodes_in_subgraph)
        
        # 2. 检查节点数，判断是否需要padding
        node_counts = [len(nodes) if nodes else 0 for nodes in all_present_nodes]
        max_nodes = max(node_counts)
        min_nodes = min(node_counts)
        
        if max_nodes == 0:
            # 所有样本都是空的，直接返回零向量
            # 注意：空子图情况下不调用MoE，因为MoE需要图传播后的特征作为输入
            zero_feat = torch.zeros(batch_size, self.max_seq_len, self.hidden_dim, device=device, dtype=dtype)
            result = {
                'acoustic_features': zero_feat,
                'visual_features': zero_feat,
                'features': zero_feat
            }
            # 空子图情况下，不计算interaction loss（因为没有有效的图传播特征）
            # MoE应该在正常流程中（图传播之后）调用，而不是在空子图时调用
            return result
        
        # 3. 优化：如果所有样本的节点数都相同，跳过padding
        # 修改：节点特征现在是 [subgraph_nodes, feature_dim]（只有CLS token），不再是 [subgraph_nodes, seq_len, feature_dim]
        if min_nodes == max_nodes and min_nodes > 0:
            # 所有样本节点数相同，直接堆叠，无需padding
            batch_node_features = torch.stack(all_node_features, dim=0)  # [batch_size, num_nodes, feature_dim] - 只有CLS token
            batch_edge_features = torch.stack(all_edge_features, dim=0)  # [batch_size, num_nodes, num_nodes, edge_feature_dim]
            # 创建全True的mask（所有节点都是真实节点）
            batch_node_masks = torch.ones(batch_size, max_nodes, dtype=torch.bool, device=device)
        else:
            # 节点数不同，需要进行padding
            padded_node_features = []
            padded_edge_features = []
            node_masks = []  # [batch_size, max_nodes] - True表示真实节点，False表示padding
            
            for i in range(batch_size):
                if all_node_features[i] is None:
                    # 空子图：全部padding
                    padded_nodes = torch.zeros(max_nodes, self.feature_dim, device=device, dtype=dtype)  # 只有CLS token维度
                    padded_edges = torch.zeros(max_nodes, max_nodes, self.edge_feature_dim, device=device, dtype=dtype)
                    mask = torch.zeros(max_nodes, dtype=torch.bool, device=device)
                else:
                    num_nodes = all_node_features[i].shape[0]
                    # Padding节点特征（只有CLS token）
                    padded_nodes = torch.zeros(max_nodes, self.feature_dim, device=device, dtype=dtype)
                    padded_nodes[:num_nodes] = all_node_features[i]  # [num_nodes, feature_dim]
                    
                    # Padding边特征
                    padded_edges = torch.zeros(max_nodes, max_nodes, self.edge_feature_dim, device=device, dtype=dtype)
                    padded_edges[:num_nodes, :num_nodes] = all_edge_features[i]
                    
                    # 创建mask
                    mask = torch.zeros(max_nodes, dtype=torch.bool, device=device)
                    mask[:num_nodes] = True
                
                padded_node_features.append(padded_nodes)
                padded_edge_features.append(padded_edges)
                node_masks.append(mask)
            
            # 堆叠成批处理张量
            batch_node_features = torch.stack(padded_node_features, dim=0)  # [batch_size, max_nodes, feature_dim] - 只有CLS token
            batch_edge_features = torch.stack(padded_edge_features, dim=0)  # [batch_size, max_nodes, max_nodes, edge_feature_dim]
            batch_node_masks = torch.stack(node_masks, dim=0)  # [batch_size, max_nodes]
        
        # 4. 批处理GCN层（使用批处理版本的GCN层）
        batch_updated_features = self.gcn_layer(batch_node_features, batch_edge_features, batch_node_masks)  # [batch_size, max_nodes, hidden_dim] - 只有CLS token
        
        # 5. 使用mask聚合子图特征（批处理优化版本）
        # 修改：节点特征现在是 [batch_size, max_nodes, hidden_dim]（只有CLS token），不再是 [batch_size, max_nodes, seq_len, hidden_dim]
        # 优化：预先构建所有样本的视觉和声学mask，然后使用批处理聚合
        
        # 5.1 构建视觉和声学mask（批处理版本）
        visual_masks = torch.zeros(batch_size, max_nodes, dtype=torch.bool, device=device)  # [batch_size, max_nodes]
        acoustic_masks = torch.zeros(batch_size, max_nodes, dtype=torch.bool, device=device)  # [batch_size, max_nodes]
        
        for i in range(batch_size):
            # 构建视觉mask
            if all_visual_node_indices[i]:
                for idx in all_visual_node_indices[i]:
                    if idx < max_nodes:  # 确保索引有效
                        visual_masks[i, idx] = True
            
            # 构建声学mask
            if all_acoustic_node_indices[i]:
                for idx in all_acoustic_node_indices[i]:
                    if idx < max_nodes:  # 确保索引有效
                        acoustic_masks[i, idx] = True
        
        # 5.2 批处理聚合特征
        # batch_updated_features: [batch_size, max_nodes, hidden_dim]
        # batch_node_masks: [batch_size, max_nodes]
        # visual_masks: [batch_size, max_nodes]
        # acoustic_masks: [batch_size, max_nodes]
        
        full_features = self._aggregate_subgraph_features_cls_batch(
            batch_updated_features, batch_node_masks
        )  # [batch_size, hidden_dim]
        visual_features = self._aggregate_subgraph_features_cls_batch(
            batch_updated_features, visual_masks
        )  # [batch_size, hidden_dim]
        acoustic_features = self._aggregate_subgraph_features_cls_batch(
            batch_updated_features, acoustic_masks
        )  # [batch_size, hidden_dim]
        
        # 5.3 为了兼容MoE，扩展为 [batch_size, seq_len, hidden_dim]（复制CLS token）
        # 注意：这里只是复制CLS token，不进行融合
        # MoE的专家会处理这些子图特征，路由器会根据原始模态特征选择专家
        # 融合会在MoE之后进行（见第6步）
        full_features = full_features.unsqueeze(1).expand(-1, self.max_seq_len, -1)  # [batch_size, seq_len, hidden_dim]
        visual_features = visual_features.unsqueeze(1).expand(-1, self.max_seq_len, -1)  # [batch_size, seq_len, hidden_dim]
        acoustic_features = acoustic_features.unsqueeze(1).expand(-1, self.max_seq_len, -1)  # [batch_size, seq_len, hidden_dim]
        
        # 6. Interaction-Aware MoE特征增强和interaction loss计算
        interaction_results = None
        if self.use_psychology_moe and self.interaction_moe is not None:
            # 判断是否处于专家预热阶段（前几个epoch只训练专家，不进行特征增强）
            # 如果处于预热阶段，只计算interaction loss，不进行特征增强
            use_feature_enhancement = (self.current_epoch >= self.expert_warmup_epochs)
            is_expert_warmup = (self.current_epoch < self.expert_warmup_epochs)
            
            # 功能2: 专家预热阶段输入描述编码，预热后输入子图特征
            # 专家输入：预热阶段使用描述编码，预热后使用子图特征
            # 注意：描述编码已经在psygraph.py中被投影到128维（与子图特征维度一致）
            if is_expert_warmup and acoustic_desc_encoded is not None and au_desc_encoded is not None and all_desc_encoded is not None:
                # 预热阶段：使用描述编码作为专家输入（已投影到128维）
                z_a_expert = acoustic_desc_encoded  # [batch_size, seq_len, hidden_dim] - 声学描述编码（已投影）
                z_v_expert = au_desc_encoded        # [batch_size, seq_len, hidden_dim] - AU描述编码（已投影）
                z_expert = all_desc_encoded         # [batch_size, seq_len, hidden_dim] - 所有特征描述编码（已投影）
            else:
                # 预热后：使用子图特征作为专家输入
                z_a_expert = acoustic_features  # [batch_size, seq_len, hidden_dim] - 声学子图特征
                z_v_expert = visual_features     # [batch_size, seq_len, hidden_dim] - 视频子图特征
                z_expert = full_features         # [batch_size, seq_len, hidden_dim] - 完整子图特征
            
            # 调用Interaction-Aware MoE模块
            # 路由器输入：Audio路由器用h_a_raw，Video路由器用h_v_raw，Text路由器用h_t_raw
            interaction_results = self.interaction_moe(
                z_a=z_a_expert,  # [batch_size, seq_len, hidden_dim] - 预热阶段：描述编码，预热后：子图特征
                z_v=z_v_expert,  # [batch_size, seq_len, hidden_dim] - 预热阶段：描述编码，预热后：子图特征
                z=z_expert,      # [batch_size, seq_len, hidden_dim] - 预热阶段：描述编码，预热后：子图特征
                target=valence_labels,  # [batch_size] 或 None
                compute_interaction_loss=(valence_labels is not None),
                h_a_raw=h_a_raw,        # [batch_size, seq_len, hidden_dim] - 原始音频特征（用于Audio路由器）
                h_v_raw=h_v_raw,        # [batch_size, seq_len, hidden_dim] - 原始视频特征（用于Video路由器）
                h_t_raw=h_t_raw,        # [batch_size, seq_len, hidden_dim] - 原始文本特征（用于Text路由器）
                use_raw_for_router=use_raw_for_router,  # 是否使用原始特征作为路由器输入
                use_feature_enhancement=use_feature_enhancement  # 是否进行特征增强（专家预热阶段不增强）
            )
            
            # MoE增强后的特征融合逻辑
            # 核心思想：MoE的专家处理子图特征，路由器根据原始模态特征选择专家
            # 然后用增强后的embedding来增强原始模态特征
            if use_feature_enhancement:
                # interaction_results['enhanced_audio']: [batch_size, seq_len, embedding_dim] = [batch_size, seq_len, hidden_dim]
                # interaction_results['enhanced_video']: [batch_size, seq_len, embedding_dim] = [batch_size, seq_len, hidden_dim]
                # interaction_results['enhanced_text']: [batch_size, seq_len, embedding_dim] = [batch_size, seq_len, hidden_dim]
                # 这些是MoE专家在不同视图下产生的embedding，经过路由器加权后的结果
                
                # 6.1 用MoE增强后的embedding来增强原始模态特征
                # 如果提供了原始模态特征，进行融合；否则直接使用MoE增强后的特征
                if h_a_raw is not None and h_v_raw is not None and h_t_raw is not None:
                    # 原始模态特征：h_a_raw, h_v_raw, h_t_raw 都是 [batch_size, 8, hidden_dim]
                    # 其中8是transformer编码后的前8个token，聚集了主要的语义信息
                    # MoE增强后的embedding：enhanced_audio, enhanced_video, enhanced_text 都是 [batch_size, 8, hidden_dim]
                    # 这些embedding是MoE专家在不同视图下产生的，经过路由器加权后的结果
                    
                    # 可学习的融合权重（通过sigmoid确保在[0,1]范围内）
                    # 模型会自适应地学习融合程度：如果MoE增强有用，α会增大；如果原始信息更重要，α会减小
                    alpha_a = torch.sigmoid(self.fusion_alpha_audio)
                    alpha_v = torch.sigmoid(self.fusion_alpha_visual)
                    alpha_t = torch.sigmoid(self.fusion_alpha_text)
                    
                    # 残差连接：每个token位置 = 原始token + α * MoE增强后的embedding
                    # 这样每个token位置都融合了MoE增强后的embedding，同时保留了原始模态的语义信息
                    acoustic_features = h_a_raw + alpha_a * interaction_results['enhanced_audio']  # [batch_size, 8, hidden_dim]
                    visual_features = h_v_raw + alpha_v * interaction_results['enhanced_video']    # [batch_size, 8, hidden_dim]
                    full_features = h_t_raw + alpha_t * interaction_results['enhanced_text']       # [batch_size, 8, hidden_dim]
                else:
                    # 如果没有原始模态特征，直接使用MoE增强后的特征
                    acoustic_features = interaction_results['enhanced_audio']  # [batch_size, seq_len, hidden_dim]
                    visual_features = interaction_results['enhanced_video']    # [batch_size, seq_len, hidden_dim]
                    full_features = interaction_results['enhanced_text']       # [batch_size, seq_len, hidden_dim]
            else:
                # 专家预热阶段：使用原始子图特征，不进行增强
                # 但仍然计算interaction loss来训练专家
                # 如果有原始模态特征，也需要融合（但MoE没有增强，所以只是复制CLS token）
                if h_a_raw is not None and h_v_raw is not None and h_t_raw is not None:
                    # 专家预热阶段，MoE返回的是原始子图特征（复制CLS token）
                    # 这里也可以选择不融合，直接使用原始模态特征
                    # 但为了保持一致性，我们仍然进行融合（虽然子图特征只是CLS token的复制）
                    alpha_a = torch.sigmoid(self.fusion_alpha_audio)
                    alpha_v = torch.sigmoid(self.fusion_alpha_visual)
                    alpha_t = torch.sigmoid(self.fusion_alpha_text)
                    
                    acoustic_features = h_a_raw + alpha_a * acoustic_features  # [batch_size, 8, hidden_dim]
                    visual_features = h_v_raw + alpha_v * visual_features      # [batch_size, 8, hidden_dim]
                    full_features = h_t_raw + alpha_t * full_features          # [batch_size, 8, hidden_dim]
                else:
                    # 如果没有原始模态特征，保持原始子图特征不变
                    pass  # acoustic_features, visual_features, full_features保持不变
            
            # 转换interaction_losses为输出格式，同时保留路由权重和专家预测
            # 注意：interaction_losses['total'] 实际上是 interaction losses 的平均值，不是真正的总损失
            # 真正的总损失需要在train.py中计算：L_total = L_task + λ_int * interaction_losses['total']
            interaction_output = {}
            if 'interaction_losses' in interaction_results and interaction_results['interaction_losses']:
                interaction_losses = interaction_results['interaction_losses']
                interaction_output['losses'] = {
                    'uni_a': interaction_losses.get('uni_a', torch.tensor(0.0)),
                    'uni_v': interaction_losses.get('uni_v', torch.tensor(0.0)),
                    'syn': interaction_losses.get('syn', torch.tensor(0.0)),
                    'red': interaction_losses.get('red', torch.tensor(0.0)),
                    'total': interaction_losses.get('total', torch.tensor(0.0))  # 这是interaction losses的平均值，不是真正的总损失
                }
            
            # 保留路由权重和专家预测（用于分析和可视化）
            if 'audio_weights' in interaction_results:
                interaction_output['audio_weights'] = interaction_results['audio_weights']
            if 'video_weights' in interaction_results:
                interaction_output['video_weights'] = interaction_results['video_weights']
            if 'text_weights' in interaction_results:
                interaction_output['text_weights'] = interaction_results['text_weights']
            if 'expert_predictions' in interaction_results:
                interaction_output['expert_predictions'] = interaction_results['expert_predictions']
            
            interaction_results = interaction_output if interaction_output else None
        
        result = {
            'acoustic_features': acoustic_features,  # 使用增强后的特征
            'visual_features': visual_features,      # 使用增强后的特征
            'features': full_features                 # 使用增强后的特征
        }
        
        # 添加interaction_results（包含interaction loss信息）
        if interaction_results is not None:
            result['interaction_results'] = interaction_results
        
        # 添加present_nodes信息（用于可视化）
        result['present_nodes'] = all_present_nodes
        
        return result
    
