import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel, RobertaPreTrainedModel


class GatedFusion(nn.Module):
    """
    双流门控融合层：根据信息量自动平衡全局语义和局部逻辑
    """

    def __init__(self, hidden_size, visual_dim=0, dropout_prob=0.1):
        super().__init__()
        # 如果有视觉特征，先投影到 hidden_size
        self.use_visual = visual_dim > 0
        if self.use_visual:
            self.visual_proj = nn.Linear(visual_dim, hidden_size)

        # 门控网络：输入是 [Global; Graph] (如果加入视觉则更宽)
        input_dim = hidden_size * 2
        if self.use_visual:
            input_dim += hidden_size

        self.gate_net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()  # 输出 0~1 的系数 g
        )

        self.dropout = nn.Dropout(dropout_prob)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, h_global, h_graph, h_visual=None):
        """
        h_global: [Batch, Hidden] (RoBERTa CLS)
        h_graph:  [Batch, Hidden] (GNN Output)
        h_visual: [Batch, Visual_Dim] (Optional)
        """
        # 1. 准备特征
        features = [h_global, h_graph]

        if self.use_visual and h_visual is not None:
            h_visual_proj = self.visual_proj(h_visual)
            features.append(h_visual_proj)

        # 2. 拼接用于计算门控
        combined = torch.cat(features, dim=-1)

        # 3. 计算门控系数 g (倾向于Graph的程度)
        g = self.gate_net(combined)

        # 4. 融合 (Residual-like)
        weighted_sum = (1 - g) * h_global + g * h_graph

        if self.use_visual and h_visual is not None:
            # 视觉信息作为补充上下文
            weighted_sum = weighted_sum + 0.1 * h_visual_proj

        return self.layer_norm(weighted_sum)


class NodeFeatureInitializer(nn.Module):
    """
    将 RoBERTa 的 Token 序列特征 映射到 图节点特征
    使用 Attention Pooling: Nodes Query 关注 Sequence Keys
    """

    def __init__(self, hidden_size, max_nodes=32):
        super().__init__()
        self.max_nodes = max_nodes
        # 可学习的节点查询向量，代表“图节点”的语义槽位
        self.node_queries = nn.Parameter(torch.randn(1, max_nodes, hidden_size))
        self.attention = nn.MultiheadAttention(hidden_size, num_heads=4, batch_first=True)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, sequence_output, attention_mask=None):
        """
        sequence_output: [Batch, Seq_Len, Hidden]
        """
        batch_size = sequence_output.size(0)
        # 扩展 queries 到 batch 维度
        queries = self.node_queries.repeat(batch_size, 1, 1)

        # Key Padding Mask (Torch MultiheadAttention: True for Pad)
        if attention_mask is not None:
            key_padding_mask = (attention_mask == 0)
        else:
            key_padding_mask = None

        # Attention Pooling
        nodes_feat, _ = self.attention(
            query=queries,
            key=sequence_output,
            value=sequence_output,
            key_padding_mask=key_padding_mask
        )

        return self.layer_norm(nodes_feat)  # [Batch, Max_Nodes, Hidden]


class RelationalGraphLayer(nn.Module):
    """
    简化的 AdaLoGN 逻辑传递层 (GAT + Relation Type Bias)
    """

    def __init__(self, hidden_size, num_relations=7):
        super().__init__()
        self.num_relations = num_relations
        self.hidden_size = hidden_size

        # 针对不同关系的变换矩阵
        self.w_rel = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_relations)])

        # 注意力机制
        self.att_linear = nn.Linear(2 * hidden_size, 1)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x, edge_index, edge_type):
        """
        x: [Batch, Num_Nodes, Hidden]
        edge_index: [Batch, 2, Num_Edges]
        edge_type: [Batch, Num_Edges]
        """
        batch_size, num_nodes, _ = x.size()
        next_x_list = []

        for b in range(batch_size):
            nodes = x[b]  # [N, H]
            edges = edge_index[b]  # [2, E]
            types = edge_type[b]  # [E]

            aggr_msg = torch.zeros_like(nodes)

            # 简化版消息传递
            for r in range(self.num_relations):
                mask = (types == r)
                if not mask.any():
                    continue

                src_indices = edges[0][mask]
                tgt_indices = edges[1][mask]

                # 边界检查
                valid_mask = (src_indices < num_nodes) & (tgt_indices < num_nodes)
                if not valid_mask.any(): continue
                src_indices = src_indices[valid_mask]
                tgt_indices = tgt_indices[valid_mask]

                # 1. 变换 Source 节点特征
                src_feats = nodes[src_indices]
                transformed_src = self.w_rel[r](src_feats)

                # 2. 计算 Attention
                tgt_feats = nodes[tgt_indices]
                att_input = torch.cat([transformed_src, tgt_feats], dim=-1)
                alpha = self.leaky_relu(self.att_linear(att_input))
                alpha = torch.sigmoid(alpha)

                weighted_msg = alpha * transformed_src

                # 3. 聚合
                aggr_msg.index_add_(0, tgt_indices, weighted_msg)

            next_x_list.append(aggr_msg)

        next_x = torch.stack(next_x_list, dim=0)
        return F.relu(x + next_x)


class RobertaAdaLoGN(RobertaPreTrainedModel):
    """
    AdaLoGN 改进版 ISAAQ 主干模型
    支持 TF 和 MC 任务
    """

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels

        # 1. Backbone
        self.roberta = RobertaModel(config)

        # 2. Node Initialization
        self.node_init = NodeFeatureInitializer(config.hidden_size, max_nodes=32)

        # 3. Pivot Feature Embedding
        self.pivot_proj = nn.Linear(1, config.hidden_size)

        # 4. GNN Layers
        self.gnn_layers = nn.ModuleList([
            RelationalGraphLayer(config.hidden_size, num_relations=7),
            RelationalGraphLayer(config.hidden_size, num_relations=7)
        ])

        # 5. Dual-Stream Fusion
        self.fusion = GatedFusion(config.hidden_size, visual_dim=0)

        # 6. Classifier Head
        self.classifier = nn.Sequential(
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.num_labels)
        )

        self.init_weights()

    def forward(
            self,
            input_ids=None,
            attention_mask=None,
            token_type_ids=None,
            position_ids=None,
            head_mask=None,
            inputs_embeds=None,
            labels=None,
            graph_data=None,
            visual_feats=None
    ):
        # ======================================================
        # 1. 维度处理: [Batch, Choices, Seq] -> [Batch*Choices, Seq]
        # ======================================================
        num_choices = 1
        if input_ids.dim() == 3:
            batch_size, num_choices, seq_len = input_ids.shape
            input_ids = input_ids.view(-1, seq_len)
            if attention_mask is not None:
                attention_mask = attention_mask.view(-1, seq_len)
            if token_type_ids is not None:
                token_type_ids = token_type_ids.view(-1, seq_len)
            if position_ids is not None:
                position_ids = position_ids.view(-1, seq_len)

            # 同样展平 Graph Data
            if graph_data is not None:
                new_graph_data = {}
                for k, v in graph_data.items():
                    if v is not None:
                        # 假设 v 的形状是 [Batch, Choices, ...]
                        # 我们将其展平为 [Batch*Choices, ...]
                        new_graph_data[k] = v.view(-1, *v.shape[2:])
                    else:
                        new_graph_data[k] = None
                graph_data = new_graph_data
        else:
            batch_size = input_ids.shape[0]

        # ======================================================
        # 2. 前向传播
        # ======================================================
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
        )
        sequence_output = outputs[0]  # [Batch*N, Seq, Hidden]
        h_global = outputs[1]  # [Batch*N, Hidden] (Pooler Output)

        # --- Graph Branch ---
        if graph_data is not None:
            edge_index = graph_data['edge_index']
            edge_type = graph_data['edge_type']
            pivot_vals = graph_data['pivot_features']

            # Init Nodes
            h_nodes = self.node_init(sequence_output, attention_mask)
            h_pivot = self.pivot_proj(pivot_vals)
            h_nodes = h_nodes + h_pivot

            # Reasoning
            for gnn in self.gnn_layers:
                h_nodes = gnn(h_nodes, edge_index, edge_type)

            # Pooling (Global Attention)
            scores = torch.bmm(h_nodes, h_global.unsqueeze(2))
            alphas = F.softmax(scores, dim=1)
            h_graph = torch.sum(h_nodes * alphas, dim=1)
        else:
            h_graph = torch.zeros_like(h_global)

        # --- Fusion ---
        h_final = self.fusion(h_global, h_graph, h_visual=visual_feats)

        # --- Classification ---
        logits = self.classifier(h_final)  # [Batch*N, Num_Labels]

        # ======================================================
        # 3. 维度恢复与 Loss 计算
        # ======================================================
        if num_choices > 1:
            # MC Task (Ranking): logits [B*N, 1] -> [B, N]
            if self.num_labels == 1:
                reshaped_logits = logits.view(batch_size, num_choices)
            else:
                reshaped_logits = logits.view(batch_size, num_choices, self.num_labels)
        else:
            reshaped_logits = logits

        outputs = (reshaped_logits,) + outputs[2:]

        if labels is not None:
            if num_choices > 1 and self.num_labels == 1:
                # Multiple Choice Ranking (NDQ_MC)
                # Labels are indices [Batch], Logits are [Batch, Num_Choices]
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(reshaped_logits, labels)
            elif self.num_labels == 1:
                # Regression
                loss_fct = nn.MSELoss()
                loss = loss_fct(reshaped_logits.view(-1), labels.view(-1))
            else:
                # Classification (TF_SC)
                # Labels [Batch], Logits [Batch, Num_Labels]
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(reshaped_logits.view(-1, self.num_labels), labels.view(-1))

            outputs = (loss,) + outputs

        return outputs