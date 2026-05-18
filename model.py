import torch
import torch.nn as nn
import torch.nn.functional as F


class LightGCNEncoder(nn.Module):
    """LightGCN encoder for user-item collaborative signals."""

    def __init__(self, n_layers=3):
        super().__init__()
        self.n_layers = n_layers

    def forward(self, user_emb, item_emb, adj_tensor):
        all_emb = torch.cat([user_emb, item_emb], dim=0)
        embs = [all_emb]

        if adj_tensor.is_sparse and not adj_tensor.is_coalesced():
            adj_tensor = adj_tensor.coalesce()

        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(adj_tensor, all_emb)
            embs.append(all_emb)

        return torch.stack(embs, dim=1).mean(dim=1)


class FedMGMPModel(nn.Module):
    """
    Federated multimodal recommendation model.

    The optimized fusion path keeps the original graph + semantic idea, but
    adds a learnable gate, residual self-attention, output normalization, and
    bounded rating prediction for more stable local client updates.
    """

    def __init__(self, args):
        super().__init__()
        self.num_users = args["num_users"]
        self.num_items = args["num_items"]
        self.embed_dim = args["embed_dim"]
        self.dropout_p = args.get("dropout", 0.2)

        self.user_embedding = nn.Embedding(self.num_users, self.embed_dim)
        self.item_embedding = nn.Embedding(self.num_items, self.embed_dim)
        self.user_bias = nn.Embedding(self.num_users, 1)
        self.item_bias = nn.Embedding(self.num_items, 1)

        self.gcn_encoder = LightGCNEncoder(n_layers=args["gcn_layers"])

        self.text_encoder = nn.Sequential(
            nn.LayerNorm(args["bert_dim"]),
            nn.Linear(args["bert_dim"], self.embed_dim * 2),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.embed_dim * 2, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
        )

        self.fusion_gate = nn.Sequential(
            nn.Linear(self.embed_dim * 4, self.embed_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.embed_dim, 1),
        )

        num_heads = args.get("fusion_heads", 4)
        if self.embed_dim % num_heads != 0:
            num_heads = 1

        self.attention = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            dropout=self.dropout_p,
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(self.embed_dim)
        self.output_norm = nn.LayerNorm(self.embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 2),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.embed_dim * 2, self.embed_dim),
            nn.Dropout(self.dropout_p),
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, adj_tensor, raw_text_embs):
        all_gcn = self.gcn_encoder(
            self.user_embedding.weight,
            self.item_embedding.weight,
            adj_tensor,
        )
        user_graph, item_graph = torch.split(all_gcn, [self.num_users, self.num_items])
        user_graph = F.normalize(user_graph, dim=-1)
        item_graph = F.normalize(item_graph, dim=-1)

        user_text = F.normalize(self.text_encoder(raw_text_embs), dim=-1)
        gate_features = torch.cat(
            [
                user_graph,
                user_text,
                user_graph * user_text,
                torch.abs(user_graph - user_text),
            ],
            dim=-1,
        )
        graph_alpha = torch.sigmoid(self.fusion_gate(gate_features))
        gated_user = graph_alpha * user_graph + (1.0 - graph_alpha) * user_text

        fusion_tokens = torch.stack([gated_user, user_graph, user_text], dim=1)
        attn_output, _ = self.attention(
            fusion_tokens,
            fusion_tokens,
            fusion_tokens,
            need_weights=False,
        )
        fused_user = self.fusion_norm(gated_user + attn_output[:, 0, :])
        fused_user = self.output_norm(fused_user + self.ffn(fused_user))
        fused_user = F.normalize(fused_user, dim=-1)

        return fused_user, item_graph, graph_alpha.squeeze(-1)

    def predict_score(self, user_embs, item_embs, user_idx, item_idx):
        user_idx = torch.as_tensor(user_idx, dtype=torch.long, device=user_embs.device)
        item_idx = torch.as_tensor(item_idx, dtype=torch.long, device=item_embs.device)

        raw_score = torch.sum(user_embs[user_idx] * item_embs[item_idx], dim=-1)
        raw_score = raw_score + self.user_bias(user_idx).squeeze(-1)
        raw_score = raw_score + self.item_bias(item_idx).squeeze(-1)

        return 1.0 + 4.0 * torch.sigmoid(raw_score)
