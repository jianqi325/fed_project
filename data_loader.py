import numpy as np
import scipy.sparse as sp
import torch


def _rating_for_topic(user_topic, item_topic, rng):
    if item_topic == user_topic:
        return int(rng.integers(4, 6))
    return int(rng.integers(1, 4))


def generate_synthetic_data(args):
    """
    Generate a Zipfian synthetic recommendation dataset.

    Each user has a latent topic, item preferences are topic-biased, and user
    text embeddings are simulated as noisy topic centroids. Interactions are
    kept unique so every user can have a meaningful support/query split.
    """
    seed = args.get("seed")
    rng = np.random.default_rng(seed)
    device = args["device"]
    num_users = args["num_users"]
    num_items = args["num_items"]
    num_topics = args.get("num_topics", 5)

    print(
        f">>> Generating Zipfian synthetic data "
        f"(users={num_users}, items={num_items}, seed={seed}) <<<"
    )

    user_topics = rng.integers(0, num_topics, size=num_users)
    item_topics = rng.integers(0, num_topics, size=num_items)

    topic_centroids = torch.randn(num_topics, args["bert_dim"], device=device)
    user_text_embs = torch.zeros(num_users, args["bert_dim"], device=device)
    for user_id, topic_id in enumerate(user_topics):
        noise = torch.randn(args["bert_dim"], device=device) * 0.2
        user_text_embs[user_id] = topic_centroids[topic_id] + noise

    degrees = rng.zipf(args.get("zipf_alpha", 1.5), size=num_users)
    degrees = degrees + args.get("min_interactions", 2)
    degrees = np.clip(
        degrees,
        args.get("min_interactions", 2),
        min(args.get("max_interactions", 50), num_items),
    )

    print(
        f"Interaction degree preview: min={degrees.min()}, "
        f"max={degrees.max()}, mean={degrees.mean():.2f}"
    )

    meta_dataset = {}
    all_interactions = []
    all_items = np.arange(num_items)

    for user_id in range(num_users):
        user_topic = user_topics[user_id]
        same_topic_items = np.where(item_topics == user_topic)[0]
        other_topic_items = np.where(item_topics != user_topic)[0]
        target_count = int(degrees[user_id])

        interactions = {}
        attempts = 0
        max_attempts = max(target_count * 20, 100)

        while len(interactions) < target_count and attempts < max_attempts:
            attempts += 1
            prefer_same_topic = rng.random() < 0.8 and len(same_topic_items) > 0
            pool = same_topic_items if prefer_same_topic else other_topic_items
            if len(pool) == 0:
                pool = all_items
            item_id = int(rng.choice(pool))
            interactions[item_id] = _rating_for_topic(user_topic, item_topics[item_id], rng)

        if len(interactions) < args.get("min_interactions", 2):
            remaining = [item for item in all_items if item not in interactions]
            needed = args.get("min_interactions", 2) - len(interactions)
            for item_id in rng.choice(remaining, size=needed, replace=False):
                item_id = int(item_id)
                interactions[item_id] = _rating_for_topic(
                    user_topic,
                    item_topics[item_id],
                    rng,
                )

        user_interactions = list(interactions.items())
        rng.shuffle(user_interactions)
        split_idx = max(1, int(len(user_interactions) * 0.5))
        split_idx = min(split_idx, len(user_interactions) - 1)

        meta_dataset[user_id] = {
            "support": user_interactions[:split_idx],
            "query": user_interactions[split_idx:],
        }
        all_interactions.extend((user_id, item_id) for item_id, _ in user_interactions)

    rows = [user_id for user_id, _ in all_interactions]
    cols = [item_id for _, item_id in all_interactions]
    values = np.ones(len(all_interactions), dtype=np.float32)

    rating_matrix = sp.coo_matrix((values, (rows, cols)), shape=(num_users, num_items))
    adj_mat = sp.dok_matrix((num_users + num_items, num_users + num_items), dtype=np.float32)
    adj_mat = adj_mat.tolil()
    rating_matrix = rating_matrix.tolil()
    adj_mat[:num_users, num_users:] = rating_matrix
    adj_mat[num_users:, :num_users] = rating_matrix.T

    rowsum = np.array(adj_mat.sum(1))
    rowsum[rowsum == 0] = 1e-8
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    norm_adj = adj_mat.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

    indices = torch.from_numpy(np.vstack((norm_adj.row, norm_adj.col)).astype(np.int64))
    edge_values = torch.from_numpy(norm_adj.data.astype(np.float32))
    sparse_checks_enabled = torch.sparse.check_sparse_tensor_invariants.is_enabled()
    if not sparse_checks_enabled:
        torch.sparse.check_sparse_tensor_invariants.disable()

    adj_tensor = torch.sparse_coo_tensor(
        indices,
        edge_values,
        torch.Size(norm_adj.shape),
        device=device,
    ).coalesce()

    if sparse_checks_enabled:
        torch.sparse.check_sparse_tensor_invariants.enable()

    return meta_dataset, adj_tensor, user_text_embs
