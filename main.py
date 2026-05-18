import math
import random

import numpy as np
import torch

from config import ARGS
from data_loader import generate_synthetic_data
from fed_system import FederatedClient, FederatedServer
from model import FedMGMPModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mean(values):
    return float(np.mean(values)) if values else 0.0


def evaluate_global_model(model, adj_tensor, text_embs, meta_dataset, args, k=None):
    """Evaluate Recall@K and NDCG@K for cold-start and active users."""
    model.eval()
    k = k or args.get("eval_k", 10)
    k = min(k, args["num_items"])

    cold_results = {"recall": [], "ndcg": []}
    active_results = {"recall": [], "ndcg": []}

    with torch.no_grad():
        user_embs, item_embs, _ = model(adj_tensor, text_embs)

        for user_id, data in meta_dataset.items():
            true_items = [item_id for item_id, _ in data["query"]]
            if not true_items:
                continue

            user_vec = user_embs[user_id]
            scores = torch.matmul(item_embs, user_vec)

            seen_items = [item_id for item_id, _ in data["support"]]
            if seen_items:
                scores[torch.tensor(seen_items, dtype=torch.long, device=scores.device)] = -torch.inf

            _, top_indices = torch.topk(scores, k)
            pred_items = top_indices.cpu().tolist()

            hits = len(set(true_items) & set(pred_items))
            recall = hits / len(true_items)

            dcg = 0.0
            for rank, item_id in enumerate(pred_items):
                if item_id in true_items:
                    dcg += 1.0 / math.log2(rank + 2)

            idcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(len(true_items), k)))
            ndcg = dcg / idcg if idcg > 0 else 0.0

            bucket = cold_results if len(data["support"]) < 5 else active_results
            bucket["recall"].append(recall)
            bucket["ndcg"].append(ndcg)

    cold_rec, cold_ndcg = _mean(cold_results["recall"]), _mean(cold_results["ndcg"])
    active_rec, active_ndcg = _mean(active_results["recall"]), _mean(active_results["ndcg"])

    all_recalls = cold_results["recall"] + active_results["recall"]
    all_ndcgs = cold_results["ndcg"] + active_results["ndcg"]
    total_rec, total_ndcg = _mean(all_recalls), _mean(all_ndcgs)

    print("-" * 58)
    print("Grouped evaluation: cold-start users vs. active users")
    print(
        f"  Cold users  (N={len(cold_results['recall']):3d}): "
        f"NDCG@{k}={cold_ndcg:.4f}, Recall@{k}={cold_rec:.4f}"
    )
    print(
        f"  Active users(N={len(active_results['recall']):3d}): "
        f"NDCG@{k}={active_ndcg:.4f}, Recall@{k}={active_rec:.4f}"
    )
    print("-" * 58)

    return total_rec, total_ndcg


def run_single_experiment(exp_name, dataset_pack, custom_args=None, seed_offset=0):
    run_args = ARGS.copy()
    if custom_args:
        run_args.update(custom_args)

    set_seed(run_args["seed"] + seed_offset)
    meta_dataset, adj_tensor, text_embs = dataset_pack

    if "w/o Text" in exp_name:
        text_embs = torch.zeros_like(text_embs)

    print(f"\n>>> Experiment: {exp_name} (dp_sigma={run_args.get('dp_sigma', 0.0)}) <<<")
    server = FederatedServer(FedMGMPModel, run_args)

    for round_id in range(run_args["rounds"]):
        selected_ids = np.random.choice(
            run_args["num_users"],
            min(run_args["clients_per_round"], run_args["num_users"]),
            replace=False,
        )
        client_grads = []
        round_losses = []

        for client_id in selected_ids:
            client = FederatedClient(
                int(client_id),
                meta_dataset[int(client_id)],
                FedMGMPModel,
                run_args,
            )
            grads, loss = client.train_epoch(
                server.global_model.state_dict(),
                adj_tensor,
                text_embs,
            )
            if grads:
                client_grads.append(grads)
                round_losses.append(loss)

        aggregated = server.aggregate(client_grads)
        mean_loss = _mean(round_losses)
        print(
            f"  Round {round_id + 1:02d}/{run_args['rounds']}: "
            f"clients={aggregated}, query_loss={mean_loss:.4f}"
        )

    recall, ndcg = evaluate_global_model(
        server.global_model,
        adj_tensor,
        text_embs,
        meta_dataset,
        run_args,
    )

    with torch.no_grad():
        _, _, alphas = server.global_model(adj_tensor, text_embs)
        avg_alpha = float(alphas.mean().cpu())

    return recall, ndcg, avg_alpha


def run_comprehensive_evaluation():
    set_seed(ARGS["seed"])
    print("=" * 72)
    print("Fed-MGMP federated multimodal recommendation evaluation")
    print(f"Device: {ARGS['device']}")
    print("=" * 72)

    dataset_pack = generate_synthetic_data(ARGS)
    results = []

    experiments = [
        ("Fed-MGMP (Full)", {"dp_sigma": 0.0}),
        ("w/o Text (Graph Only)", {"dp_sigma": 0.0}),
        ("DP-Fed (Sigma=0.5)", {"dp_sigma": 0.5}),
        ("DP-Fed (Sigma=1.0)", {"dp_sigma": 1.0}),
        ("DP-Fed (Sigma=2.0)", {"dp_sigma": 2.0}),
    ]

    for idx, (name, custom_args) in enumerate(experiments):
        recall, ndcg, alpha = run_single_experiment(
            name,
            dataset_pack,
            custom_args,
            seed_offset=idx,
        )
        results.append([name, custom_args["dp_sigma"], ndcg, recall, alpha])

    print("\n" + "=" * 82)
    print(f"{'Experiment':<24} | {'Sigma':<6} | {'NDCG@10':<10} | {'Recall@10':<10} | {'Graph alpha':<11}")
    print("-" * 82)
    for name, sigma, ndcg, recall, alpha in results:
        print(f"{name:<24} | {sigma:<6.1f} | {ndcg:<10.4f} | {recall:<10.4f} | {alpha:<11.4f}")
    print("-" * 82)
    print("Graph alpha is the learned average weight assigned to the LightGCN branch.")


if __name__ == "__main__":
    run_comprehensive_evaluation()
