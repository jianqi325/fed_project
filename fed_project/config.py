import torch

# 全局配置字典
ARGS = {
    # --- 数据维度配置 ---
    'num_users': 100,
    'num_items': 300,
    'embed_dim': 64,
    'bert_dim': 768,
    'gcn_layers': 3,

    # --- 联邦训练配置 ---
    'rounds': 10,
    'clients_per_round': 5,
    
    # --- MAML 元学习配置 ---
    'inner_steps': 1,
    'inner_lr': 0.01,
    'outer_lr': 0.001,
    
    # --- 服务器配置 ---
    'server_lr': 0.1,
    
    # --- 差分隐私 (DP) 配置 ---
    'dp_clip': 1.0,
    'dp_sigma': 0.01,
    
    # --- 硬件配置 ---
    'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
}