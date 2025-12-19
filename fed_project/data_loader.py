import torch
import numpy as np
import scipy.sparse as sp

def generate_synthetic_data(args):
    """
    生成符合'幂律分布(Power-Law)'的模拟数据
    模拟真实社交网络的 Scale-Free 特性：大部分是冷启动用户，少部分是活跃用户。
    """
    print(f">>> 正在生成长尾分布模拟数据 (Users={args['num_users']}, Items={args['num_items']}) <<<")
    
    device = args['device']
    num_users = args['num_users']
    num_items = args['num_items']
    num_topics = 5 
    
    # 1. 兴趣簇 (Latent Interests)
    user_topics = np.random.randint(0, num_topics, num_users)
    item_topics = np.random.randint(0, num_topics, num_items)
    
    # 2. 文本模态 (模拟语义聚类)
    topic_centroids = torch.randn(num_topics, args['bert_dim']).to(device)
    user_text_embs = torch.zeros(num_users, args['bert_dim']).to(device)
    for u in range(num_users):
        topic_id = user_topics[u]
        noise = torch.randn(args['bert_dim']).to(device) * 0.2
        user_text_embs[u] = topic_centroids[topic_id] + noise

    # 3. 生成交互 (基于 Zipf 定律模拟长尾分布)
    # a参数越大，长尾越显著（尾巴越长，头部越集中）
    # 这里的 +2 是为了保证最少有 2 个交互 (1个Support, 1个Query)
    degrees = np.random.zipf(a=1.5, size=num_users) + 2
    # 截断一下，防止爆内存（虽然 zipf 偶尔会产生极大值）
    degrees = np.clip(degrees, 2, 50)
    
    print(f"交互分布预览: Min={degrees.min()}, Max={degrees.max()}, Mean={degrees.mean():.2f}")
    
    meta_dataset = {}
    all_interactions = [] 
    
    for u in range(num_users):
        u_topic = user_topics[u]
        n_inter = degrees[u] # 使用长尾分布生成的度
        
        # 话题匹配逻辑
        same_topic_items = np.where(item_topics == u_topic)[0]
        other_topic_items = np.where(item_topics != u_topic)[0]
        
        interactions = []
        for _ in range(n_inter):
            # 80% 选同类，20% 选异类
            if np.random.rand() < 0.8 and len(same_topic_items) > 0:
                item_id = np.random.choice(same_topic_items)
            else:
                item_id = np.random.choice(other_topic_items)
            
            # 评分逻辑
            if item_topics[item_id] == u_topic:
                rating = np.random.randint(4, 6)
            else:
                rating = np.random.randint(1, 4)
                
            interactions.append((item_id, rating))
            all_interactions.append((u, item_id))
        
        interactions = list(set(interactions))
        
        # MAML 划分: 保证至少有 1 个 Support
        split_idx = max(1, int(len(interactions) * 0.5))
        meta_dataset[u] = {
            'support': interactions[:split_idx],
            'query': interactions[split_idx:]
        }

    # 4. 构建图结构
    rows = [p[0] for p in all_interactions]
    cols = [p[1] for p in all_interactions]
    
    R = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(num_users, num_items))
    adj_mat = sp.dok_matrix((num_users + num_items, num_users + num_items), dtype=np.float32)
    adj_mat = adj_mat.tolil()
    R = R.tolil()
    adj_mat[:num_users, num_users:] = R
    adj_mat[num_users:, :num_users] = R.T
    
    rowsum = np.array(adj_mat.sum(1))
    rowsum[rowsum == 0] = 1e-8
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    norm_adj = adj_mat.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)
    
    coo = norm_adj.tocoo()
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    values = torch.from_numpy(coo.data.astype(np.float32))
    shape = torch.Size(coo.shape)
    adj_tensor = torch.sparse_coo_tensor(indices, values, shape, device=device)
    
    return meta_dataset, adj_tensor, user_text_embs