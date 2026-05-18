import torch


ARGS = {
    # Data
    "num_users": 100,
    "num_items": 300,
    "num_topics": 5,
    "zipf_alpha": 1.5,
    "min_interactions": 2,
    "max_interactions": 50,
    "bert_dim": 768,

    # Model
    "embed_dim": 64,
    "gcn_layers": 3,
    "fusion_heads": 4,
    "dropout": 0.2,
    "weight_decay": 1e-4,

    # Federated training
    "rounds": 10,
    "clients_per_round": 5,
    "inner_steps": 1,
    "inner_lr": 0.01,
    "outer_lr": 0.001,
    "server_lr": 0.1,

    # Differential privacy
    "dp_clip": 1.0,
    "dp_sigma": 0.01,

    # Evaluation and runtime
    "eval_k": 10,
    "seed": 2026,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}
