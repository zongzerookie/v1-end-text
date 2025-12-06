import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel, RobertaPreTrainedModel


class GatedFusion(nn.Module):
    def __init__(self, hidden_size, visual_dim=0, dropout_prob=0.1):
        super().__init__()
        self.use_visual = visual_dim > 0
        if self.use_visual:
            self.visual_proj = nn.Linear(visual_dim, hidden_size)

        input_dim = hidden_size * 2
        if self.use_visual:
            input_dim += hidden_size

        self.gate_net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )
        nn.init.constant_(self.gate_net[-2].bias, -2.0)
        self.dropout = nn.Dropout(dropout_prob)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, h_global, h_graph, h_visual=None):
        features = [h_global, h_graph]
        if self.use_visual and h_visual is not None:
            h_visual_proj = self.visual_proj(h_visual)
            features.append(h_visual_proj)

        combined = torch.cat(features, dim=-1)
        g = self.gate_net(combined)

        weighted_sum = (1 - g) * h_global + g * h_graph
        if self.use_visual and h_visual is not None:
            weighted_sum = weighted_sum + 0.1 * h_visual_proj

        return self.layer_norm(weighted_sum)


class NodeFeatureInitializer(nn.Module):
    """
    使用 Hard Alignment (Mask) 从 RoBERTa 序列中提取节点特征
    """

    def __init__(self, hidden_size, max_nodes=32):
        super().__init__()
        self.max_nodes = max_nodes
        # 移除 learnable queries
        # 增加一个 LayerNorm 使特征分布更稳定
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, sequence_output, node_to_token_mask=None):
        """
        sequence_output: [Batch, Seq_Len, Hidden]
        node_to_token_mask: [Batch, Max_Nodes, Seq_Len] (由 aux_methods 生成)
        """
        if node_to_token_mask is None:
            # Fallback (极少情况): 如果没有 mask，说明对齐失败
            # 使用简单的 Max Pooling over time 作为 dummy feature
            # 或者返回零向量
            batch_size = sequence_output.size(0)
            return torch.zeros(batch_size, self.max_nodes, sequence_output.size(2), device=sequence_output.device)

        # Masked Average Pooling
        # [B, N, S] x [B, S, H] -> [B, N, H]
        node_feats = torch.bmm(node_to_token_mask, sequence_output)

        # 归一化 (除以每个节点对应的 token 数量)
        # sum_mask: [B, N, 1]
        sum_mask = node_to_token_mask.sum(dim=2, keepdim=True)
        # 避免除零
        sum_mask = torch.clamp(sum_mask, min=1e-9)

        node_feats = node_feats / sum_mask

        return self.layer_norm(node_feats)


class RelationalGraphLayer(nn.Module):
    """
    向量化优化的 GNN 层，移除 Python 循环以大幅提升速度
    """

    def __init__(self, hidden_size, num_relations=7):
        super().__init__()
        self.num_relations = num_relations
        self.hidden_size = hidden_size

        # 使用单个 Linear 变换所有关系，通过 chunk 分割，比 ModuleList 更快
        self.w_rel = nn.Linear(hidden_size, hidden_size * num_relations)
        self.att_linear = nn.Linear(2 * hidden_size, 1)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x, edge_index, edge_type):
        """
        全矩阵运算实现，避免循环
        """
        batch_size, num_nodes, hidden = x.size()
        device = x.device

        # 1. 预计算所有节点在所有关系下的变换
        # [B, N, H] -> [B, N, R*H] -> [B, N, R, H] -> [B, R, N, H]
        x_trans_all = self.w_rel(x).view(batch_size, num_nodes, self.num_relations, hidden).transpose(1, 2)

        # 2. 构建稠密邻接矩阵 (Batch Adjacency)
        # 这是一个稀疏转稠密的过程，对于小图(N=32)非常高效
        # adj: [B, R, N, N]
        adj = torch.zeros(batch_size, self.num_relations, num_nodes, num_nodes, device=device)

        # 展平 batch 索引以利用高级索引赋值
        # 我们需要构造 batch_idx, rel_idx, src_idx, tgt_idx
        # edge_index: [B, 2, E], edge_type: [B, E]

        # 创建 Batch 索引掩码 [0, 0...0, 1, 1...1, ...]
        num_edges = edge_index.size(2)
        batch_idx = torch.arange(batch_size, device=device).view(-1, 1).expand(-1, num_edges).flatten()

        # 展平其他索引
        src_idx = edge_index[:, 0, :].flatten()
        tgt_idx = edge_index[:, 1, :].flatten()
        rel_idx = edge_type.flatten()

        # 过滤掉 padding 边 (假设 src=0, tgt=0, type=0 是 padding，或者依靠 mask)
        # 这里简单假设 padding 边的 type 为 0 且 src/tgt 可能越界或为0
        # 只要保证索引不越界即可，padding 的边会在后续被 mask 掉
        valid_mask = (src_idx < num_nodes) & (tgt_idx < num_nodes) & (rel_idx < self.num_relations)

        # 填充邻接矩阵 (1.0 表示有边)
        adj[batch_idx[valid_mask], rel_idx[valid_mask], src_idx[valid_mask], tgt_idx[valid_mask]] = 1.0

        # 3. 计算注意力系数 (Vectorized GAT)
        # Source: [B, R, N, 1, H], Target: [B, R, 1, N, H]
        # Pair: [B, R, N, N, 2H]
        x_src = x_trans_all.unsqueeze(3).expand(-1, -1, -1, num_nodes, -1)
        x_tgt = x.unsqueeze(1).unsqueeze(1).expand(-1, self.num_relations, num_nodes, -1, -1)

        # 为了节省显存，我们不显式构造 Pair，而是分块计算
        # Attn = LeakyReLU(W * [h_i || h_j])
        #      = LeakyReLU(W_1 h_i + W_2 h_j)
        # 这里简化为直接拼接送入 Linear
        attn_logits = self.att_linear(torch.cat([x_src, x_tgt], dim=-1)).squeeze(-1)  # [B, R, N, N]

        # Mask 掉不存在的边
        # adj 为 0 的位置设为 -inf
        attn_logits = attn_logits.masked_fill(adj == 0, -1e9)

        # Sigmoid 作为门控 (AdaLoGN 风格) 或 Softmax (GAT 风格)
        # 之前代码用了 sigmoid+mask，这里保持一致
        alpha = torch.sigmoid(attn_logits) * adj  # [B, R, N, N]

        # 4. 聚合消息
        # Msg = Alpha * Source_Transformed
        # [B, R, N, N] * [B, R, N, 1, H] (broadcast) -> Sum over Source (dim 2)
        # Result: [B, R, N, H]
        aggr_msg = torch.matmul(alpha.transpose(2, 3), x_trans_all)

        # 5. 合并所有关系的消息
        # Sum over R: [B, N, H]
        out = aggr_msg.sum(dim=1)

        return F.relu(x + out)


class RobertaAdaLoGN(RobertaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config)
        self.node_init = NodeFeatureInitializer(config.hidden_size, max_nodes=32)
        self.pivot_proj = nn.Linear(1, config.hidden_size)

        self.gnn_layers = nn.ModuleList([
            RelationalGraphLayer(config.hidden_size, num_relations=7),
            RelationalGraphLayer(config.hidden_size, num_relations=7)
        ])

        self.fusion = GatedFusion(config.hidden_size, visual_dim=0)

        self.classifier = nn.Sequential(
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.num_labels)
        )
        self.init_weights()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None,
                inputs_embeds=None, labels=None, graph_data=None, visual_feats=None):
        num_choices = 1
        # 自动展平维度 [Batch, Options, Seq] -> [Batch*Options, Seq]
        if input_ids.dim() == 3:
            batch_size, num_choices, seq_len = input_ids.shape
            input_ids = input_ids.view(-1, seq_len)
            if attention_mask is not None: attention_mask = attention_mask.view(-1, seq_len)
            if token_type_ids is not None: token_type_ids = token_type_ids.view(-1, seq_len)
            if position_ids is not None: position_ids = position_ids.view(-1, seq_len)

            if graph_data is not None:
                new_graph_data = {}
                for k, v in graph_data.items():
                    if v is not None:
                        # 展平图数据 [Batch, Options, ...] -> [Batch*Options, ...]
                        new_graph_data[k] = v.view(-1, *v.shape[2:])
                    else:
                        new_graph_data[k] = None
                graph_data = new_graph_data
        else:
            batch_size = input_ids.shape[0]

        outputs = self.roberta(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
                               position_ids=position_ids, head_mask=head_mask, inputs_embeds=inputs_embeds)
        sequence_output = outputs[0]
        h_global = outputs[1]

        if graph_data is not None:
            edge_index = graph_data['edge_index']
            edge_type = graph_data['edge_type']
            pivot_vals = graph_data['pivot_features']

            nt_mask = graph_data.get('node_to_token_mask', None)  # <--- 获取掩码

            # Init Nodes with Mask
            h_nodes = self.node_init(sequence_output, nt_mask)  # <--- 传入

            h_pivot = self.pivot_proj(pivot_vals)
            h_nodes = h_nodes + h_pivot

            for gnn in self.gnn_layers:
                h_nodes = gnn(h_nodes, edge_index, edge_type)

            scores = torch.bmm(h_nodes, h_global.unsqueeze(2))
            alphas = F.softmax(scores, dim=1)
            h_graph = torch.sum(h_nodes * alphas, dim=1)
        else:
            h_graph = torch.zeros_like(h_global)

        h_final = self.fusion(h_global, h_graph, h_visual=visual_feats)
        logits = self.classifier(h_final)

        if num_choices > 1:
            if self.num_labels == 1:
                reshaped_logits = logits.view(batch_size, num_choices)
            else:
                reshaped_logits = logits.view(batch_size, num_choices, self.num_labels)
        else:
            reshaped_logits = logits

        outputs = (reshaped_logits,) + outputs[2:]

        if labels is not None:
            if num_choices > 1 and self.num_labels == 1:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(reshaped_logits, labels)
            elif self.num_labels == 1:
                loss_fct = nn.MSELoss()
                loss = loss_fct(reshaped_logits.view(-1), labels.view(-1))
            else:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(reshaped_logits.view(-1, self.num_labels), labels.view(-1))
            outputs = (loss,) + outputs

        return outputs