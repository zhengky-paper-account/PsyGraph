"""
Interaction-Aware Mixture of Experts (交互感知混合专家)

Corresponds to "interaction-aware mixture of experts" in Psy-Graph framework.
Employs independent audio and video, redundant, and synergistic interpretable experts 
to supervise feature learning.

设计要点：
1. 信息源严格定义：只有两个来源（声学子图节点集合A和视频子图节点集合V）
2. z_a = f(A), z_v = f(V)
3. 使用随机噪声替换缺失模态：z̃_a ~ N(0,I), z̃_v ~ N(0,I)
4. 四类专家：Uni-A, Uni-V, Syn, Red
5. 每个专家产生(n+1)个embeddings/predictions（n=2，所以是3个）
6. 每个被增强的模态有自己的路由器，聚合相关视图的专家embedding
7. 每个专家用自己的预测计算interaction loss

Loss公式（严格对应I²MoE论文）：
- UniA: L_uniA = ℓ(ŷ_uniA(z_a, z̃_v), T)
- UniV: L_uniV = ℓ(ŷ_uniV(z̃_a, z_v), T)
- Red: L_red = 0.5 * [ℓ(ŷ_red(z_a, z̃_v), T) + ℓ(ŷ_red(z̃_a, z_v), T)]
- Syn: L_syn = 0.5 * [ℓ(ŷ_syn(z_a, z_v), T) - ℓ(ŷ_syn(z_a, z̃_v), T) - ℓ(ŷ_syn(z̃_a, z_v), T)]
  或使用hinge: max(0, m + ℓ(z_a, z_v) - ℓ(z_a, z̃_v) - ℓ(z̃_a, z_v))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List
import math
import numpy as np

class InteractionExpert(nn.Module):
    """
    交互专家基类（按照I²MoE设计）
    
    修改后：使用描述编码作为输入
    - 输入：描述编码 [batch_size, seq_len, 768]（BERT编码维度）
    - 三种输入视图：
        - z: 所有特征描述编码
        - z_a: 声学特征描述编码
        - z_v: AU特征描述编码
    每个专家都产生三个embedding和prediction，只是损失函数不同
    """
    def __init__(self, input_dim, hidden_dim, embedding_dim, num_layers=2, dropout=0.1):
        """
        Args:
            input_dim: 输入维度 = 768（BERT编码维度）
            hidden_dim: 隐藏层维度
            embedding_dim: embedding输出维度
            num_layers: 网络层数
            dropout: Dropout比率
        """
        super(InteractionExpert, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        
        # 专家网络（输出embedding）
        # 第一层：768 -> hidden_dim（投影BERT编码到隐藏维度）
        layers = []
        in_dim = input_dim
        for i in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, embedding_dim))
        
        self.embedding_net = nn.Sequential(*layers)
        
        # 预测头（将embedding映射到标量预测）
        self.prediction_head = nn.Linear(embedding_dim, 1)
    
    def forward(self, z, return_embedding=False):
        """
        Args:
            z: [batch_size, seq_len, 768] - 描述编码（BERT编码）
            return_embedding: 是否同时返回embedding
        Returns:
            如果return_embedding=False: pred [batch_size] - 任务预测（标量）
            如果return_embedding=True: (embedding [batch_size, seq_len, embedding_dim], pred [batch_size])
        """
        # 使用描述编码
        x = z  # [batch_size, seq_len, 768]
        
        # 通过embedding网络（768 -> hidden_dim -> embedding_dim）
        embedding = self.embedding_net(x)  # [batch_size, seq_len, embedding_dim]
        
        # 通过预测头
        pred = self.prediction_head(embedding)  # [batch_size, seq_len, 1]
        pred = pred.mean(dim=1).squeeze(-1)  # [batch_size]
        
        if return_embedding:
            return embedding, pred
        else:
            return pred
    
    def forward_multiple(self, z_a, z_v, z=None):
        """
        产生三种输入视图的输出（使用描述编码）
        
        Args:
            z_a: [batch_size, seq_len, 768] - 声学特征描述编码
            z_v: [batch_size, seq_len, 768] - AU特征描述编码
            z: [batch_size, seq_len, 768] - 所有特征描述编码（可选，如果为None则使用z_a）
        Returns:
            embeddings: List of 3 embeddings, each [batch_size, seq_len, embedding_dim]:
                - embeddings[0]: z 所有特征描述编码
                - embeddings[1]: z_a 声学特征描述编码
                - embeddings[2]: z_v AU特征描述编码
            predictions: List of 3 predictions, each [batch_size]:
                - predictions[0]: z 所有特征描述编码
                - predictions[1]: z_a 声学特征描述编码
                - predictions[2]: z_v AU特征描述编码
        """
        embeddings = []
        predictions = []
        
        # 如果z为None，使用z_a作为完整特征
        if z is None:
            z = z_a
        
        # 1. 所有特征描述编码 z
        emb, pred = self.forward(z, return_embedding=True)
        embeddings.append(emb)
        predictions.append(pred)
        
        # 2. 声学特征描述编码 z_a
        emb, pred = self.forward(z_a, return_embedding=True)
        embeddings.append(emb)
        predictions.append(pred)
        
        # 3. AU特征描述编码 z_v
        emb, pred = self.forward(z_v, return_embedding=True)
        embeddings.append(emb)
        predictions.append(pred)
        
        return embeddings, predictions

class InteractionAwareMoE(nn.Module):
    """
    Interaction-Aware Mixture of Experts (交互感知混合专家)
    
    Corresponds to "interaction-aware mixture of experts" in Psy-Graph framework.
    Employs independent audio and video, redundant, and synergistic interpretable experts.
    
    四类专家：
    1. Uni-A (Uniqueness-A): 声学独立专家
    2. Uni-V (Uniqueness-V): 视频独立专家
    3. Syn (Synergy): 协同专家
    4. Red (Redundancy): 冗余专家
    
    模态增强：
    - 音频增强：用四个专家在音频单视图下的embedding，路由加权求和，再与原音频拼接
    - 视频增强：同理用视频单视图
    - 文本增强：用音频视频模态视图（完整输入）
    """
    def __init__(
        self,
        hidden_dim=128,
        expert_hidden_dim=256,
        embedding_dim=128,
        num_expert_layers=2,
        router_hidden_dim=256,
        num_router_layers=2,
        dropout=0.1,
        temperature=1.0,
        use_hinge_for_synergy=True,
        synergy_margin=1.0,
        use_prior_bias=True,
        prior_bias_weight=0.01
    ):
        """
        Args:
            hidden_dim: 输入特征维度（z_a和z_v的维度）
            expert_hidden_dim: 专家网络的隐藏层维度
            embedding_dim: 专家embedding输出维度
            num_expert_layers: 专家网络层数
            router_hidden_dim: 路由器隐藏层维度
            num_router_layers: 路由器层数
            dropout: Dropout比率
            temperature: 路由器温度参数的初始值（默认为1.0，会自动转换为可学习参数）
            use_hinge_for_synergy: 是否对synergy loss使用hinge（更稳定）
            synergy_margin: synergy hinge loss的margin
        
        Note:
            - 温度参数会自动转换为可学习参数（log_temperature_audio/video/text）
            - 三个路由器分别使用独立的可学习温度参数
            - 可以通过设置 self.learnable_temperature = False 来禁用可学习温度（使用固定温度）
            - 路由策略会在训练过程中动态调整，包括：
              1. Load Balancing Loss：鼓励专家使用平衡（权重0.01）
              2. 温度正则化：防止温度过大或过小（权重0.001）
            - 路由正则化损失会自动加入到interaction_losses['total']中
        """
        super(InteractionAwareMoE, self).__init__()
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        # 可学习的温度参数（为三个路由器分别设置，初始化为log(1/temperature)以便通过exp转换）
        # 使用log参数化确保温度始终为正数：temperature = exp(log_temperature)
        self.log_temperature_audio = nn.Parameter(torch.tensor(-math.log(temperature)))
        self.log_temperature_video = nn.Parameter(torch.tensor(-math.log(temperature)))
        self.log_temperature_text = nn.Parameter(torch.tensor(-math.log(temperature)))
        self.use_hinge_for_synergy = use_hinge_for_synergy
        self.synergy_margin = synergy_margin
        # 是否使用可学习温度（可以设置为False以保持固定温度）
        self.learnable_temperature = True
        # 是否使用先验偏好约束（引导路由器学习预期模式）
        self.use_prior_bias = use_prior_bias
        self.prior_bias_weight = prior_bias_weight
        
        # 定义先验上限约束（专家使用率上限）- 已废弃，现在使用总体比例约束
        # 专家索引：0=Uni-A, 1=Uni-V, 2=Syn, 3=Red
        # 目标总体专家使用率分布：[Uni-A=0.2, Uni-V=0.2, Syn=0.3, Red=0.3]
        self.target_expert_distribution = torch.tensor([0.2, 0.2, 0.3, 0.3], dtype=torch.float32)
        
        # 四类专家（使用描述编码作为输入，768维BERT编码）
        # input_dim = 768（BERT编码维度）
        self.uni_a_expert = InteractionExpert(
            input_dim=hidden_dim,  # 768（BERT编码维度）
            hidden_dim=expert_hidden_dim,
            embedding_dim=embedding_dim,
            num_layers=num_expert_layers,
            dropout=dropout
        )
        self.uni_v_expert = InteractionExpert(
            input_dim=hidden_dim,  # 768（BERT编码维度）
            hidden_dim=expert_hidden_dim,
            embedding_dim=embedding_dim,
            num_layers=num_expert_layers,
            dropout=dropout
        )
        self.syn_expert = InteractionExpert(
            input_dim=hidden_dim,  # 768（BERT编码维度）
            hidden_dim=expert_hidden_dim,
            embedding_dim=embedding_dim,
            num_layers=num_expert_layers+1,
            dropout=dropout
        )
        self.red_expert = InteractionExpert(
            input_dim=hidden_dim,  # 768（BERT编码维度）
            hidden_dim=expert_hidden_dim,
            embedding_dim=embedding_dim,
            num_layers=num_expert_layers+1,
            dropout=dropout
        )
        
        self.experts = nn.ModuleList([
            self.uni_a_expert,
            self.uni_v_expert,
            self.syn_expert,
            self.red_expert
        ])
        
        # 三个路由器（用于模态增强）
        # 所有路由器都输出4个值（可以使用所有四个专家）
        # 音频路由器：输入为声学特征描述编码（768维BERT编码），可以使用所有专家
        self.audio_router = self._build_router(router_hidden_dim, num_router_layers, dropout, input_dim=hidden_dim, num_experts=4)
        # 视频路由器：输入为AU特征描述编码（768维BERT编码），可以使用所有专家
        self.video_router = self._build_router(router_hidden_dim, num_router_layers, dropout, input_dim=hidden_dim, num_experts=4)
        # 文本路由器：输入为所有特征描述编码（768维BERT编码），可以使用所有专家
        self.text_router = self._build_router(router_hidden_dim, num_router_layers, dropout, input_dim=hidden_dim, num_experts=4)
        
        # 用于存储专家使用统计（分别统计三个路由器）
        self.expert_usage_count_audio = torch.zeros(4, dtype=torch.float)  # 音频路由器
        self.expert_usage_count_video = torch.zeros(4, dtype=torch.float)  # 视频路由器
        self.expert_usage_count_text = torch.zeros(4, dtype=torch.float)   # 文本路由器
        self.expert_usage_count = torch.zeros(4, dtype=torch.float)        # 平均统计（向后兼容）
    
    def _build_router(self, hidden_dim, num_layers, dropout, input_dim=None, num_experts=4):
        """
        构建路由器网络
        
        Args:
            hidden_dim: 路由器隐藏层维度
            num_layers: 路由器层数
            dropout: Dropout比率
            input_dim: 输入维度（如果为None，使用hidden_dim；用于区分单模态和双模态输入）
            num_experts: 输出专家数量（所有路由器都是4）
        """
        layers = []
        if input_dim is None:
            input_dim = self.hidden_dim  # 单模态路由器（Audio/Video）使用hidden_dim
        for i in range(num_layers - 1):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, num_experts))  # num_experts个专家
        return nn.Sequential(*layers)
    
    def _compute_routing_weights(self, z_input , router, temperature_type='audio', input_modality='both', allowed_experts=None):
        """
        计算路由权重（使用可学习的温度参数）
        
        Args:
            z_a: [batch_size, seq_len, hidden_dim] - 主输入特征（根据input_modality决定是音频/视频/文本特征）
            z_v: [batch_size, seq_len, hidden_dim] - 辅助输入特征（当input_modality='both'时使用，已废弃）
            router: 路由器网络
            temperature_type: 'audio', 'video', 或 'text'，指定使用哪个路由器的温度
            input_modality: 'audio', 'video', 或 'text'
                - 'audio': Audio路由器，使用z_a（音频特征h_a）
                - 'video': Video路由器，使用z_a（视频特征h_v）
                - 'text': Text路由器，使用z_a（文本特征h_t）
            allowed_experts: List[int] - 允许的专家索引，如果为None则使用所有专家（0-3）
                - 所有路由器：allowed_experts=None（所有专家都可以使用）
        Returns:
            weights: [batch_size, 4] - 4个专家的权重（禁用专家的权重为0）
        """
        if input_modality == 'audio':
            # Audio路由器：使用z_a（音频特征h_a）
            x = z_input  # [batch_size, seq_len, hidden_dim]
        elif input_modality == 'video':
            # Video路由器：使用z_a（视频特征h_v）
            x = z_input  # [batch_size, seq_len, hidden_dim]
        elif input_modality == 'text':
            # Text路由器：使用z_a（文本特征h_t）
            x = z_input  # [batch_size, seq_len, hidden_dim]
        
        # 对seq_len维度取平均
        x = x.mean(dim=1)  # [batch_size, hidden_dim] 或 [batch_size, 2*hidden_dim]
        
        # 路由器输出
        logits = router(x)  # [batch_size, num_experts] - num_experts可能是2或4
        
        # 获取对应的可学习温度参数（通过exp确保为正数）
        if self.learnable_temperature:
            if temperature_type == 'audio':
                temperature = torch.exp(self.log_temperature_audio)
            elif temperature_type == 'video':
                temperature = torch.exp(self.log_temperature_video)
            elif temperature_type == 'text':
                temperature = torch.exp(self.log_temperature_text)
            else:
                raise ValueError(f"Unknown temperature_type: {temperature_type}")
            # 限制温度范围在合理区间 [0.1, 10.0]
            temperature = torch.clamp(temperature, min=0.1, max=10.0)
        else:
            # 使用固定温度（向后兼容）
            temperature = 1.0
        
        # 温度缩放softmax（可学习的温度参数）
        weights_limited = F.softmax(logits / temperature, dim=-1)  # [batch_size, num_experts]
        
        # 如果指定了允许的专家，将权重映射到4个专家的位置
        if allowed_experts is not None:
            # 将有限权重映射到完整的4个专家位置
            weights = torch.zeros(z_input.shape[0], 4, device=z_input.device, dtype=weights_limited.dtype)  # [batch_size, 4]
            for i, expert_idx in enumerate(allowed_experts):
                weights[:, expert_idx] = weights_limited[:, i]  # 将第i个权重映射到expert_idx位置
        else:
            # Text路由器：不需要映射，直接使用
            weights = weights_limited  # [batch_size, 4]
        
        return weights
    
    def uniqueness_loss_single(self, anchor, pos, neg):
        """
        Triplet loss for uniqueness experts (按照I²MoE设计)
        """
        triplet_loss = nn.TripletMarginLoss(margin=1.0, p=2, eps=1e-7)
        # anchor, pos, neg都是[batch_size]的标量预测
        return triplet_loss(anchor.unsqueeze(1), pos.unsqueeze(1), neg.unsqueeze(1))
    
    def synergy_loss(self, anchor, negatives):
        """
        Synergy loss (按照I²MoE设计)
        anchor: [1, batch_size] - 完整输入的预测
        negatives: [2, batch_size] - 模态被替换的预测列表
        """
        total_syn_loss = 0
        anchor_normalized = F.normalize(anchor, p=2, dim=1)  # [1, batch_size]
        for negative in negatives:  # negative: [batch_size]
            negative_normalized = F.normalize(negative.unsqueeze(0), p=2, dim=1)  # [1, batch_size]
            cosine_sim = torch.sum(anchor_normalized * negative_normalized, dim=1)  # [batch_size]
            total_syn_loss += torch.mean(cosine_sim)
        total_syn_loss = total_syn_loss / len(negatives)
        return total_syn_loss  # Synergy loss (我们希望它接近0，即完整输入与噪声输入不相似)
    
    def redundancy_loss(self, anchor, positives):
        """
        Redundancy loss (按照I²MoE设计)
        anchor: [1, batch_size] - 完整输入的预测
        positives: [2, batch_size] - 模态被替换的预测列表
        """
        total_redundancy_loss = 0
        anchor_normalized = F.normalize(anchor, p=2, dim=1)  # [1, batch_size]
        for positive in positives:  # positive: [batch_size]
            positive_normalized = F.normalize(positive.unsqueeze(0), p=2, dim=1)  # [1, batch_size]
            cosine_sim = torch.sum(anchor_normalized * positive_normalized, dim=1)  # [batch_size]
            total_redundancy_loss += torch.mean(1 - cosine_sim)  # 1 - cosine_sim，我们希望它接近0，即相似
        total_redundancy_loss = total_redundancy_loss / len(positives)
        return total_redundancy_loss  # Redundancy loss
    
    def _compute_regression_loss(self, pred, target):
        """
        计算回归损失（MSE）
        
        Args:
            pred: [batch_size] - 预测值
            target: [batch_size] - 真实标签
        Returns:
            loss: 标量
        """
        return F.mse_loss(pred, target)
    
    def _compute_routing_regularization(self, audio_weights, video_weights, text_weights):
        """
        计算路由正则化损失
        包括：
        1. Load Balancing Loss：防止专家使用极端不均衡
           - 约束：每个专家的使用率 >= 10% 且 <= 50%（对所有路由器分别计算）
        2. 总体比例约束：引导总体平均专家使用率接近目标分布
           - 目标分布：[Uni-A=0.2, Uni-V=0.2, Syn=0.3, Red=0.3]
           - 使用MSE损失引导总体平均使用率接近目标分布
        3. 温度正则化：防止温度过大或过小
        
        Args:
            audio_weights: [batch_size, 4] - 音频路由权重
            video_weights: [batch_size, 4] - 视频路由权重
            text_weights: [batch_size, 4] - 文本路由权重
        Returns:
            regularization_loss: 标量正则化损失
        """
        regularization_loss = 0.0
        
        # 1. Load Balancing Loss: 用于所有路由器，防止专家使用极端不均衡
        # 约束：每个专家的使用率不小于10%，不超过50%
        def compute_router_balance_loss(weights):
            """
            计算Load Balancing Loss，防止专家使用极端不均衡
            约束：每个专家的使用率 >= 10% 且 <= 50%
            """
            avg_usage = weights.mean(dim=0)  # [4] - 平均使用率
            
            # 目标：防止极端不均衡（<10%或>50%）
            target_min = 0.10  # 最低使用率阈值（10%）
            target_max = 0.50  # 最高使用率阈值（50%）
            
            # 计算惩罚项：对超出范围的专家使用率进行惩罚
            under_usage_penalty = F.relu(target_min - avg_usage).sum()  # 使用率<10%的惩罚
            over_usage_penalty = F.relu(avg_usage - target_max).sum()   # 使用率>50%的惩罚
            
            # 总损失：防止极端不均衡
            return 0.5 * (under_usage_penalty + over_usage_penalty)
        
        # 对所有路由器分别计算Load Balancing Loss
        # Audio路由器：独立的Load Balancing Loss，约束其专家使用率在10%-50%之间
        audio_balance_loss = compute_router_balance_loss(audio_weights)
        # Video路由器：独立的Load Balancing Loss，约束其专家使用率在10%-50%之间
        video_balance_loss = compute_router_balance_loss(video_weights)
        # Text路由器：独立的Load Balancing Loss，约束其专家使用率在10%-50%之间
        text_balance_loss = compute_router_balance_loss(text_weights)
        # 使用较小的权重（0.005），三个路由器的Load Balancing Loss相加
        regularization_loss += 0.005 * (audio_balance_loss + video_balance_loss + text_balance_loss)
        
        # 2. 总体比例约束：引导三个路由器的平均专家使用率接近目标分布 [0.2, 0.2, 0.3, 0.3]
        # 注意：这是对所有路由器（Audio、Video、Text）的总体约束，不是针对单个路由器的
        # 计算所有路由器的平均专家使用率
        avg_audio_usage = audio_weights.mean(dim=0)  # [4] - Audio路由器的平均使用率
        avg_video_usage = video_weights.mean(dim=0)  # [4] - Video路由器的平均使用率
        avg_text_usage = text_weights.mean(dim=0)    # [4] - Text路由器的平均使用率
        overall_avg_usage = (avg_audio_usage + avg_video_usage + avg_text_usage) / 3  # [4] - 总体平均使用率
        
        # 目标分布：[Uni-A=0.2, Uni-V=0.2, Syn=0.3, Red=0.3]
        target_dist = self.target_expert_distribution.to(overall_avg_usage.device)  # [4]
        
        # 使用KL散度约束，引导总体分布接近目标分布
        # KL散度：KL(P||Q) = Σ P(i) * log(P(i) / Q(i))
        # 其中P是实际分布（overall_avg_usage），Q是目标分布（target_dist）
        # 注意：overall_avg_usage已经是归一化的（三个softmax归一化分布的平均值仍然是归一化的），target_dist也是归一化的 [0.2, 0.2, 0.3, 0.3]
        # F.kl_div(input, target, reduction='sum') 计算 KL(input || target)
        # 其中input应该是log_prob，target应该是prob
        overall_avg_usage_log = torch.log(overall_avg_usage + 1e-8)  # [4] - log概率，添加小值防止log(0)
        
        # KL散度：KL(overall_avg_usage || target_dist)
        kl_loss = F.kl_div(
            overall_avg_usage_log.unsqueeze(0),  # [1, 4] - log概率
            target_dist.unsqueeze(0),            # [1, 4] - 目标概率分布
            reduction='sum'                      # 求和
        )
        # 使用较大的权重，使总体比例约束更强
        regularization_loss += 1.0 * kl_loss
        
        # 3. 温度正则化：鼓励温度保持在合理范围
        if self.learnable_temperature:
            # 鼓励温度接近1.0（log_temperature接近0）
            temp_reg_audio = 0.002 * self.log_temperature_audio ** 2
            temp_reg_video = 0.002 * self.log_temperature_video ** 2
            temp_reg_text = 0.002 * self.log_temperature_text ** 2
            regularization_loss += temp_reg_audio + temp_reg_video + temp_reg_text
        
        return regularization_loss
    
    def _compute_interaction_losses(self, expert_predictions_list, target):
        """
        计算interaction losses（不使用噪声扰动，改用子图特征）
        每个专家使用相同的输入模式，但损失函数不同
        
        Args:
            expert_predictions_list: List[List], 每个专家3个prediction
                - predictions[i][0]: 完整子图特征 (z, z)
                - predictions[i][1]: 音频子图特征 (z_a, z_a)
                - predictions[i][2]: 视频子图特征 (z_v, z_v)
            target: [batch_size] - 真实标签（Valence）
        Returns:
            dict: {
                'uni_a': scalar,
                'uni_v': scalar,
                'syn': scalar,
                'red': scalar,
                'mean': scalar,  # Interaction losses的平均值（不是真正的总损失）
                'total': scalar  # 向后兼容，等同于mean
            }
        """
        losses = {}
        
        # Uni-A专家（第0个专家）：使用triplet loss
        # 独立音频专家学习"只能从音频模态和全模态获得的语义，不能通过视频模态获得"
        # 约束：y12 = y1 (完整特征与音频特征相似) 且 y12 ≠ y2 (完整特征与视频特征不相似)
        # 含义：完整特征包含音频独有的语义信息，但不包含视频独有的语义信息
        # anchor = outputs[0] (完整子图特征 y12), pos = outputs[1] (音频子图特征 y1), neg = outputs[2] (视频子图特征 y2)
        # 对应论文公式：L_uni-a = Triplet(ŷ₀⁽⁰⁾, ŷ₀⁽¹⁾, ŷ₀⁽²⁾)
        uni_a_outputs = expert_predictions_list[0]
        anchor = uni_a_outputs[0]  # [batch_size] - 完整子图特征 (z, z) = y12
        pos = uni_a_outputs[1]     # [batch_size] - 音频子图特征 (z_a, z_a) = y1（与音频相似）
        neg = uni_a_outputs[2]     # [batch_size] - 视频子图特征 (z_v, z_v) = y2（与视频不相似）
        losses['uni_a'] = self.uniqueness_loss_single(anchor, pos, neg)
        
        # Uni-V专家（第1个专家）：使用triplet loss
        # 独立视频专家学习"只能从视频模态和全模态获得的语义，不能通过音频模态获得"
        # 约束：y12 = y2 (完整特征与视频特征相似) 且 y12 ≠ y1 (完整特征与音频特征不相似)
        # 含义：完整特征包含视频独有的语义信息，但不包含音频独有的语义信息
        # anchor = outputs[0] (完整子图特征 y12), pos = outputs[2] (视频子图特征 y2), neg = outputs[1] (音频子图特征 y1)
        # 对应论文公式：L_uni-v = Triplet(ŷ₁⁽⁰⁾, ŷ₁⁽²⁾, ŷ₁⁽¹⁾)
        uni_v_outputs = expert_predictions_list[1]
        anchor = uni_v_outputs[0]  # [batch_size] - 完整子图特征 (z, z) = y12
        pos = uni_v_outputs[2]     # [batch_size] - 视频子图特征 (z_v, z_v) = y2（与视频相似）
        neg = uni_v_outputs[1]     # [batch_size] - 音频子图特征 (z_a, z_a) = y1（与音频不相似）
        losses['uni_v'] = self.uniqueness_loss_single(anchor, pos, neg)
        
        # Syn专家（第2个专家）：使用synergy loss
        # anchor = outputs[0] (完整子图特征), negatives = [outputs[1], outputs[2]] (音频/视频子图特征)
        syn_outputs = expert_predictions_list[2]
        anchor = syn_outputs[0]                    # [batch_size] - 完整子图特征 (z, z)
        negatives = torch.stack([syn_outputs[1], syn_outputs[2]], dim=0)  # [2, batch_size] - 音频/视频子图特征
        losses['syn'] = self.synergy_loss(anchor.unsqueeze(0), negatives)  # synergy_loss期望[1, batch_size]和[2, batch_size]
        
        # Red专家（第3个专家）：使用redundancy loss
        # anchor = outputs[0] (完整子图特征), positives = [outputs[1], outputs[2]] (音频/视频子图特征)
        red_outputs = expert_predictions_list[3]
        anchor = red_outputs[0]                    # [batch_size] - 完整子图特征 (z, z)
        positives = torch.stack([red_outputs[1], red_outputs[2]], dim=0)  # [2, batch_size] - 音频/视频子图特征
        losses['red'] = self.redundancy_loss(anchor.unsqueeze(0), positives)  # redundancy_loss期望[1, batch_size]和[2, batch_size]
        
        # Interaction losses的平均值（注意：这不是真正的总损失，真正的总损失需要在train.py中计算：L_total = L_task + λ_int * mean）
        # 根据I²MoE公式：L_total = L_task + λ_int * (1/E) * Σ_{i=1}^{E} L_int^i
        # 这里的mean就是 (1/E) * Σ_{i=1}^{E} L_int^i
        losses['mean'] = 0.25 * (
            losses['uni_a'] +
            losses['uni_v'] +
            losses['syn'] +
            losses['red']
        )
        # 为了向后兼容，也保留total字段（但明确它只是mean）
        losses['total'] = losses['mean']
        
        return losses
    
    def forward(self, z_a, z_v, z=None, target=None, compute_interaction_loss=True,
                h_a_raw=None, h_v_raw=None, h_t_raw=None, use_raw_for_router=False,
                use_feature_enhancement=True):
        """
        前向传播（使用描述编码）
        
        Args:
            z_a: [batch_size, seq_len, 768] - 声学特征描述编码（BERT编码）
            z_v: [batch_size, seq_len, 768] - AU特征描述编码（BERT编码）
            z: [batch_size, seq_len, 768] - 所有特征描述编码（BERT编码，用于专家输入，可选）
            target: [batch_size] - 真实标签（Valence），用于计算interaction loss
            compute_interaction_loss: 是否计算交互损失
            h_a_raw: [batch_size, seq_len, 768] - 声学特征描述编码（用于Audio路由器输入）
            h_v_raw: [batch_size, seq_len, 768] - AU特征描述编码（用于Video路由器输入）
            h_t_raw: [batch_size, seq_len, 768] - 所有特征描述编码（用于Text路由器输入）
            use_raw_for_router: 如果为True，使用h_*_raw作为路由器输入；否则使用z_a/z_v/z
            use_feature_enhancement: 如果为True，进行特征增强；如果为False（专家预热阶段），只计算interaction loss，返回原始特征
        Returns:
            dict: {
                'enhanced_audio': [batch_size, seq_len, embedding_dim] - 路由加权后的音频embedding（如果use_feature_enhancement=True）或原始特征（如果False）
                'enhanced_video': [batch_size, seq_len, embedding_dim] - 路由加权后的视频embedding（如果use_feature_enhancement=True）或原始特征（如果False）
                'enhanced_text': [batch_size, seq_len, embedding_dim] - 路由加权后的文本embedding（如果use_feature_enhancement=True）或原始特征（如果False）
                'audio_weights': [batch_size, 4] - 音频路由器权重（仅在use_feature_enhancement=True时计算）
                'video_weights': [batch_size, 4] - 视频路由器权重（仅在use_feature_enhancement=True时计算）
                'text_weights': [batch_size, 4] - 文本路由器权重（仅在use_feature_enhancement=True时计算）
                'interaction_losses': {
                    'uni_a': scalar,
                    'uni_v': scalar,
                    'syn': scalar,
                    'red': scalar,
                    'mean': scalar,  # Interaction losses的平均值（真正的总损失需要在train.py中计算：L_total = L_task + λ_int * mean）
                    'total': scalar  # 向后兼容，等同于mean
                } (如果compute_interaction_loss=True)
            }
        """
        batch_size, seq_len, _ = z_a.shape
        
        # 如果z为None，使用z_a作为备用
        if z is None:
            z = z_a  # 备用方案
        
        # 1. 每个专家产生3个embedding和预测（使用描述编码）
        # outputs[i][0]: (z, z) 所有特征描述编码
        # outputs[i][1]: (z_a, z_a) 声学特征描述编码
        # outputs[i][2]: (z_v, z_v) AU特征描述编码
        expert_embeddings_list = []  # List[List]: 每个专家3个embedding
        expert_predictions_list = []  # List[List]: 每个专家3个prediction
        
        for expert in self.experts:
            embeddings, predictions = expert.forward_multiple(z_a, z_v, z=z)
            expert_embeddings_list.append(embeddings)  # List of 3 embeddings
            expert_predictions_list.append(predictions)  # List of 3 predictions
        
        # 用于路由的embedding（所有特征描述编码视图 (z, z)）
        expert_embeddings_av = torch.stack([emb[0] for emb in expert_embeddings_list], dim=1)  # [batch_size, 4, seq_len, embedding_dim]
        # 用于路由的embedding（声学特征描述编码视图 (z_a, z_a)）
        expert_embeddings_a = torch.stack([emb[1] for emb in expert_embeddings_list], dim=1)    # [batch_size, 4, seq_len, embedding_dim]
        # 用于路由的embedding（AU特征描述编码视图 (z_v, z_v)）
        expert_embeddings_v = torch.stack([emb[2] for emb in expert_embeddings_list], dim=1)    # [batch_size, 4, seq_len, embedding_dim]
        
        # 2. 计算路由权重和进行特征增强（仅在use_feature_enhancement=True时）
        if use_feature_enhancement:
            # 路由器输入：
            # Audio路由器：声学特征描述编码
            # Video路由器：AU特征描述编码
            # Text路由器：所有特征描述编码
            if use_raw_for_router:
                # 使用h_*_raw作为路由器输入
                router_input_a = h_a_raw if h_a_raw is not None else z_a  # [batch_size, seq_len, 768]
                router_input_v = h_v_raw if h_v_raw is not None else z_v  # [batch_size, seq_len, 768]
                router_input_t = h_t_raw if h_t_raw is not None else z   # [batch_size, seq_len, 768]
            else:
                # 使用z_a/z_v/z作为路由器输入
                router_input_a = z_a  # [batch_size, seq_len, 768] - 声学特征描述编码
                router_input_v = z_v  # [batch_size, seq_len, 768] - AU特征描述编码
                router_input_t = z if z is not None else z_a  # [batch_size, seq_len, 768] - 所有特征描述编码
            
            # 计算路由权重：所有路由器都可以使用所有四个专家
            # 专家索引：0=Uni-A, 1=Uni-V, 2=Syn, 3=Red
            # Audio路由器：输入router_input_a（音频特征），可以使用所有专家
            audio_weights = self._compute_routing_weights(
                router_input_a, self.audio_router, 
                temperature_type='audio', input_modality='audio',
                allowed_experts=None  # 所有专家
            )  # [batch_size, 4]
            
            # Video路由器：输入router_input_v（视频特征），可以使用所有专家
            video_weights = self._compute_routing_weights(
                router_input_v, self.video_router,
                temperature_type='video', input_modality='video',
                allowed_experts=None  # 所有专家
            )  # [batch_size, 4]
            
            # Text路由器：输入router_input_t（文本特征），可以使用所有专家
            text_weights = self._compute_routing_weights(
                router_input_t, self.text_router,
                temperature_type='text', input_modality='text',
                allowed_experts=None  # 所有专家
            )  # [batch_size, 4]
        
            # 3. 模态增强（只返回路由加权后的embedding，不拼接原始特征）
            # 所有路由器都可以使用所有四个专家，让模型自动学习最佳专家组合
            # - Audio增强使用expert_embeddings_a：所有专家在声学特征描述编码视图(z_a, z_a)下的embedding
            # - Video增强使用expert_embeddings_v：所有专家在AU特征描述编码视图(z_v, z_v)下的embedding
            # - Text增强使用expert_embeddings_av：所有专家在所有特征描述编码视图(z, z)下的embedding
            # 音频增强：用四个专家在声学特征描述编码视图下的embedding，路由加权求和
            audio_weights_expanded = audio_weights.unsqueeze(-1).unsqueeze(-1)  # [batch_size, 4, 1, 1]
            enhanced_audio = (expert_embeddings_a * audio_weights_expanded).sum(dim=1)  # [batch_size, seq_len, embedding_dim]
            # 注意：expert_embeddings_a[0] = Uni-A在声学特征描述编码视图下的embedding
            #      expert_embeddings_a[1] = Uni-V在声学特征描述编码视图下的embedding
            
            # 视频增强：用四个专家在AU特征描述编码视图下的embedding，路由加权求和
            video_weights_expanded = video_weights.unsqueeze(-1).unsqueeze(-1)  # [batch_size, 4, 1, 1]
            enhanced_video = (expert_embeddings_v * video_weights_expanded).sum(dim=1)  # [batch_size, seq_len, embedding_dim]
            # 注意：expert_embeddings_v[0] = Uni-A在AU特征描述编码视图下的embedding
            #      expert_embeddings_v[1] = Uni-V在AU特征描述编码视图下的embedding
            
            # 文本增强：用四个专家在所有特征描述编码视图下的embedding，路由加权求和
            text_weights_expanded = text_weights.unsqueeze(-1).unsqueeze(-1)  # [batch_size, 4, 1, 1]
            enhanced_text = (expert_embeddings_av * text_weights_expanded).sum(dim=1)  # [batch_size, seq_len, embedding_dim]
            
            # 4. 更新专家使用统计（分别统计三个路由器）
            with torch.no_grad():
                # 检查权重是否有NaN/Inf
                if torch.isnan(audio_weights).any() or torch.isinf(audio_weights).any():
                    print(f"  Audio权重包含NaN/Inf: {torch.isnan(audio_weights).sum().item()} NaN, {torch.isinf(audio_weights).sum().item()} Inf")
                if torch.isnan(video_weights).any() or torch.isinf(video_weights).any():
                    print(f"  Video权重包含NaN/Inf: {torch.isnan(video_weights).sum().item()} NaN, {torch.isinf(video_weights).sum().item()} Inf")
                if torch.isnan(text_weights).any() or torch.isinf(text_weights).any():
                    print(f"  Text权重包含NaN/Inf: {torch.isnan(text_weights).sum().item()} NaN, {torch.isinf(text_weights).sum().item()} Inf")
                
                # 分别统计三个路由器的使用情况（过滤NaN/Inf）
                audio_weights_clean = torch.where(
                    torch.isnan(audio_weights) | torch.isinf(audio_weights),
                    torch.zeros_like(audio_weights),
                    audio_weights
                )
                video_weights_clean = torch.where(
                    torch.isnan(video_weights) | torch.isinf(video_weights),
                    torch.zeros_like(video_weights),
                    video_weights
                )
                text_weights_clean = torch.where(
                    torch.isnan(text_weights) | torch.isinf(text_weights),
                    torch.zeros_like(text_weights),
                    text_weights
                )
                
                # 计算每个batch的统计增量
                audio_increment = audio_weights_clean.sum(dim=0).cpu()  # [4]
                video_increment = video_weights_clean.sum(dim=0).cpu()  # [4]
                text_increment = text_weights_clean.sum(dim=0).cpu()    # [4]
                
                # 更新统计（确保是in-place操作，避免创建新tensor）
                self.expert_usage_count_audio += audio_increment  # [4]
                self.expert_usage_count_video += video_increment  # [4]
                self.expert_usage_count_text += text_increment    # [4]
                
                # 平均统计（向后兼容）
                avg_weights = (audio_weights_clean + video_weights_clean + text_weights_clean) / 3  # [batch_size, 4]
                avg_increment = avg_weights.sum(dim=0).cpu()  # [4]
                self.expert_usage_count += avg_increment  # [4]
            
            # 5. 计算路由平衡损失（Load Balancing Loss）和温度正则化
            routing_regularization = self._compute_routing_regularization(
                audio_weights, video_weights, text_weights
            )
        else:
            # 专家预热阶段：只计算interaction loss，不进行特征增强
            # 返回原始特征，不进行路由加权
            enhanced_audio = z_a
            enhanced_video = z_v
            enhanced_text = z if z is not None else z_a
            audio_weights = None
            video_weights = None
            text_weights = None
            routing_regularization = None
        
        # 6. 计算interaction losses（如果需要）
        interaction_losses = {}
        if compute_interaction_loss and target is not None:
            interaction_losses = self._compute_interaction_losses(expert_predictions_list, target)
            # 将路由正则化加入到mean损失中（注意：这是interaction losses的平均值，不是真正的总损失）
            # 仅在特征增强阶段加入路由正则化（预热阶段routing_regularization为None）
            if interaction_losses and 'mean' in interaction_losses and routing_regularization is not None:
                interaction_losses['mean'] = interaction_losses['mean'] + routing_regularization
                # 同步更新total（向后兼容）
                interaction_losses['total'] = interaction_losses['mean']
            elif interaction_losses and 'mean' in interaction_losses:
                # 预热阶段：只返回interaction loss，不加入路由正则化
                interaction_losses['total'] = interaction_losses['mean']
        
        result = {
            'enhanced_audio': enhanced_audio,
            'enhanced_video': enhanced_video,
            'enhanced_text': enhanced_text,
            'interaction_losses': interaction_losses
        }
        
        # 仅在特征增强阶段返回路由权重（用于监控和分析）
        if use_feature_enhancement:
            result['audio_weights'] = audio_weights
            result['video_weights'] = video_weights
            result['text_weights'] = text_weights
        
        # 返回专家预测（用于分析）
        if expert_predictions_list:
            result['expert_predictions'] = expert_predictions_list
        
        return result
    
    def get_expert_usage_stats(self):
        """获取专家使用统计（包含三个路由器的分别统计）"""
        expert_names = ['Uni-A', 'Uni-V', 'Syn', 'Red']
        
        # 计算三个路由器的使用频率
        def calc_freq(count):
            # 确保count是tensor类型
            if not isinstance(count, torch.Tensor):
                count = torch.tensor(count, dtype=torch.float)
            # 确保count在CPU上
            count = count.cpu() if count.is_cuda else count
            # 检查count是否有NaN/Inf
            if torch.isnan(count).any() or torch.isinf(count).any():
                print(f"  统计count包含NaN/Inf: {torch.isnan(count).sum().item()} NaN, {torch.isinf(count).sum().item()} Inf")
                count = torch.where(
                    torch.isnan(count) | torch.isinf(count),
                    torch.zeros_like(count),
                    count
                )
            total = count.sum().item()
            if total > 0:
                freq = (count / total).numpy()
                # 检查结果是否有NaN/Inf
                if np.isnan(freq).any() or np.isinf(freq).any():
                    print(f"  计算出的频率包含NaN/Inf")
                    freq = np.nan_to_num(freq, nan=0.0, posinf=0.0, neginf=0.0)
                return freq
            else:
                # 如果total为0，返回零数组
                return np.zeros(4, dtype=np.float32)
        
        # 音频路由器统计
        # 确保统计是tensor类型，并且是CPU上的
        count_audio = self.expert_usage_count_audio if isinstance(self.expert_usage_count_audio, torch.Tensor) else torch.tensor(self.expert_usage_count_audio, dtype=torch.float)
        count_audio = count_audio.cpu() if count_audio.is_cuda else count_audio
        total_usage_audio = count_audio.sum().item()
        usage_freq_audio = calc_freq(count_audio)
        
        # 视频路由器统计
        count_video = self.expert_usage_count_video if isinstance(self.expert_usage_count_video, torch.Tensor) else torch.tensor(self.expert_usage_count_video, dtype=torch.float)
        count_video = count_video.cpu() if count_video.is_cuda else count_video
        total_usage_video = count_video.sum().item()
        usage_freq_video = calc_freq(count_video)
        
        # 文本路由器统计
        count_text = self.expert_usage_count_text if isinstance(self.expert_usage_count_text, torch.Tensor) else torch.tensor(self.expert_usage_count_text, dtype=torch.float)
        count_text = count_text.cpu() if count_text.is_cuda else count_text
        total_usage_text = count_text.sum().item()
        usage_freq_text = calc_freq(count_text)
        
        # 平均统计（向后兼容）
        count_avg = self.expert_usage_count if isinstance(self.expert_usage_count, torch.Tensor) else torch.tensor(self.expert_usage_count, dtype=torch.float)
        count_avg = count_avg.cpu() if count_avg.is_cuda else count_avg
        total_usage = count_avg.sum().item()
        usage_frequency = calc_freq(count_avg)
        
        return {
            'expert_names': expert_names,
            # 平均统计（向后兼容）
            'usage_count': count_avg.numpy(),
            'usage_frequency': usage_frequency,
            'total_usage': total_usage,
            # 三个路由器的分别统计
            'audio': {
                'usage_count': count_audio.numpy(),
                'usage_frequency': usage_freq_audio,
                'total_usage': total_usage_audio
            },
            'video': {
                'usage_count': count_video.numpy(),
                'usage_frequency': usage_freq_video,
                'total_usage': total_usage_video
            },
            'text': {
                'usage_count': count_text.numpy(),
                'usage_frequency': usage_freq_text,
                'total_usage': total_usage_text
            }
        }
    
    def reset_usage_stats(self):
        """Reset usage statistics"""
        self.expert_usage_count_audio.zero_()
        self.expert_usage_count_video.zero_()
        self.expert_usage_count_text.zero_()
        self.expert_usage_count.zero_()
