# model.py
import torch
import torch.nn as nn

class LightGCNEncoder(nn.Module):
    """
    [cite_start]LightGCN 图编码器：实现论文 3.3.2 节的线性传播 [cite: 70, 834]
    """
    def __init__(self, n_layers=3):
        super(LightGCNEncoder, self).__init__()
        self.n_layers = n_layers

    def forward(self, user_emb, item_emb, adj_tensor):
        all_emb = torch.cat([user_emb, item_emb])
        embs = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(adj_tensor, all_emb)
            embs.append(all_emb)
        # [cite_start]论文 3.3.2: 最终嵌入由各层平均构成 [cite: 72, 836]
        return torch.stack(embs, dim=1).mean(dim=1)

class FedMGMPModel(nn.Module):
    """
    [cite_start]Fed-MGMP 核心模型：实现多头注意力自适应融合 [cite: 75, 839]
    """
    def __init__(self, args):
        super(FedMGMPModel, self).__init__()
        self.num_users = args['num_users']
        self.num_items = args['num_items']
        self.embed_dim = args['embed_dim']
        
        # [cite_start]1. ID 嵌入 [cite: 69, 833]
        self.user_embedding = nn.Embedding(self.num_users, self.embed_dim)
        self.item_embedding = nn.Embedding(self.num_items, self.embed_dim)
        
        # [cite_start]2. 结构分支 (LightGCN) [cite: 68, 832]
        self.gcn_encoder = LightGCNEncoder(n_layers=args['gcn_layers'])
        
        # [cite_start]3. 语义分支 (BERT MLP) [cite: 66, 830]
        self.text_mlp = nn.Sequential(
            nn.Linear(args['bert_dim'], self.embed_dim),
            nn.ReLU(),
            nn.Dropout(0.2), # 优化建议：加入 Dropout 防止过拟合
            nn.Linear(self.embed_dim, self.embed_dim)
        )
        
        # [cite_start]4. 多头注意力融合层 [cite: 75, 839]
        # [cite_start]论文 3.3.3: 引入多头自注意力机制进行自适应融合 [cite: 75, 839]
        self.num_heads = 2
        self.attention = nn.MultiheadAttention(embed_dim=self.embed_dim, num_heads=self.num_heads, batch_first=True)
        self.layer_norm = nn.LayerNorm(self.embed_dim)
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

    def forward(self, adj_tensor, raw_text_embs):
        # A. 结构特征提取
        all_gcn = self.gcn_encoder(self.user_embedding.weight, self.item_embedding.weight, adj_tensor)
        u_gcn, i_gcn = torch.split(all_gcn, [self.num_users, self.num_items])
        
        # [cite_start]B. 语义特征提取 (对应论文公式 3.3.1) [cite: 65, 829]
        text_feat = self.text_mlp(raw_text_embs)
        
        # [cite_start]C. 多头注意力融合 (对应论文公式 3.3.3) [cite: 77-81, 841-845]
        # 将两种特征堆叠作为注意力输入: [Batch, Seq_Len=2, Dim]
        stacked_features = torch.stack([u_gcn, text_feat], dim=1) 
        attn_output, _ = self.attention(stacked_features, stacked_features, stacked_features)
        
        # [cite_start]残差连接与归一化 [cite: 81, 845]
        # 取平均或首位作为最终画像 u*
        final_user_emb = self.layer_norm(attn_output.mean(dim=1) + u_gcn)
        
        return final_user_emb, i_gcn, torch.tensor(0.5).to(u_gcn.device) # 兼容返回

    def predict_score(self, u_embs, i_embs, u_idx, i_idx):
        """
        [cite_start]实现预测函数，计算画像与项目向量内积 [cite: 49, 222, 813]
        修复之前的 AttributeError
        """
        return torch.sum(u_embs[u_idx] * i_embs[i_idx], dim=-1)