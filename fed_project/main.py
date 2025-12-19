import numpy as np
import torch
import math
import copy
import matplotlib.pyplot as plt

# 从自定义模块中导入，确保你的模块文件名正确
from config import ARGS
from data_loader import generate_synthetic_data
from model import FedMGMPModel
from fed_system import FederatedClient, FederatedServer

# ==========================================
# 1. 评估函数：分组评估 (冷启动 vs 活跃用户)
# ==========================================
def evaluate_global_model(model, adj_tensor, text_embs, meta_dataset, k=10):
    """
    依照论文 5.2 节要求，分别评估冷启动用户和活跃用户的推荐性能 [cite: 479-481]
    """
    model.eval()
    device = ARGS['device']
    
    # 定义两组容器，用于存储 Recall 和 NDCG
    cold_results = {'recall': [], 'ndcg': []}   # 冷启动组: 本地交互(Support) < 5 
    active_results = {'recall': [], 'ndcg': []} # 活跃组: 本地交互(Support) >= 5
    
    with torch.no_grad():
        # 获取融合后的用户画像和物品向量
        u_embs, i_embs, _ = model(adj_tensor, text_embs)
        
        for u_id, data in meta_dataset.items():
            # 获取 Ground Truth (查询集)
            true_items = [x[0] for x in data['query']]
            if len(true_items) == 0: continue
            
            # 判定是否为冷启动用户 [cite: 182, 244, 868]
            is_cold = len(data['support']) < 5 
            
            # 计算 Top-K 推荐
            u_vec = u_embs[u_id]
            scores = torch.matmul(i_embs, u_vec) 
            _, top_indices = torch.topk(scores, k)
            pred_items = top_indices.cpu().tolist()
            
            # 计算 Recall@K [cite: 109, 249, 463, 874]
            hits = len(set(true_items) & set(pred_items))
            recall = hits / len(true_items)
            
            # 计算 NDCG@K [cite: 109, 248, 463, 874]
            dcg, idcg = 0.0, 0.0
            for i, item_id in enumerate(pred_items):
                if item_id in true_items:
                    dcg += 1.0 / math.log2(i + 2)
            for i in range(min(len(true_items), k)):
                idcg += 1.0 / math.log2(i + 2)
            ndcg = dcg / idcg if idcg > 0 else 0
            
            # 归类存储
            if is_cold:
                cold_results['recall'].append(recall)
                cold_results['ndcg'].append(ndcg)
            else:
                active_results['recall'].append(recall)
                active_results['ndcg'].append(ndcg)
            
    # 计算统计均值
    def get_mean(res_dict):
        r = np.mean(res_dict['recall']) if res_dict['recall'] else 0
        n = np.mean(res_dict['ndcg']) if res_dict['ndcg'] else 0
        return r, n

    cold_rec, cold_ndcg = get_mean(cold_results)
    active_rec, active_ndcg = get_mean(active_results)
    
    # 汇总总体指标
    total_rec = np.mean(cold_results['recall'] + active_results['recall'])
    total_ndcg = np.mean(cold_results['ndcg'] + active_results['ndcg'])

    # 打印详细分组报告 [cite: 268]
    print("\n" + "-"*50)
    print(f"用户分组评估报表 (Cold-Start vs Active Analysis):")
    print(f"  [冷启动用户] (N={len(cold_results['recall'])}): NDCG={cold_ndcg:.4f}, Recall={cold_rec:.4f}")
    print(f"  [活跃用户]   (N={len(active_results['recall'])}): NDCG={active_ndcg:.4f}, Recall={active_rec:.4f}")
    print("-" * 50)
    
    return total_rec, total_ndcg

# ==========================================
# 2. 单次实验运行器
# ==========================================
def run_single_experiment(exp_name, dataset_pack, custom_args=None):
    """
    运行单次联邦训练任务，支持消融实验和 DP 配置 [cite: 112, 175, 471, 877]
    """
    run_args = ARGS.copy()
    if custom_args:
        run_args.update(custom_args)
    
    meta_dataset, adj_tensor, text_embs = dataset_pack
    
    # 消融实验逻辑：移除文本分支 [cite: 112, 475]
    if "w/o Text" in exp_name:
        text_embs = torch.zeros_like(text_embs)
        print(f">>> [消融实验] 屏蔽文本特征进行训练...")

    print(f"\n>>> 实验启动: {exp_name} (Sigma={run_args.get('dp_sigma', 0.0)}) <<<")
    
    # 初始化服务器端全局模型
    server = FederatedServer(FedMGMPModel, run_args)
    
    # 联邦训练循环 [cite: 51, 815]
    for r in range(run_args['rounds']):
        selected_ids = np.random.choice(run_args['num_users'], run_args['clients_per_round'], replace=False)
        client_grads = []
        
        for client_id in selected_ids:
            # 实例化客户端执行 MAML (Inner/Outer Loop) 与 DP (Clipping/Noise) [cite: 104, 105, 403, 404, 868, 869]
            client = FederatedClient(client_id, meta_dataset[client_id], FedMGMPModel, run_args)
            grads, loss = client.train_epoch(server.global_model.state_dict(), adj_tensor, text_embs)
            if grads:
                client_grads.append(grads)
        
        # 服务器端执行 FedAvg 聚合更新全局参数 [cite: 100, 239, 408, 864]
        server.aggregate(client_grads)
        print(".", end="", flush=True) # 打印训练进度点
    
    print(" Done!")
    
    # 评估最终模型效果
    recall, ndcg = evaluate_global_model(server.global_model, adj_tensor, text_embs, meta_dataset)
    
    # 提取门控权重 Alpha，分析模态偏好 
    with torch.no_grad():
        _, _, alphas = server.global_model(adj_tensor, text_embs)
        avg_alpha = alphas.mean().item()
        
    return recall, ndcg, avg_alpha

# ==========================================
# 3. 主流程：执行综合实验 (RQ1 & RQ3)
# ==========================================
def run_comprehensive_evaluation():
    """
    按照论文规划执行消融实验 (RQ1) 和 隐私-效用权衡实验 (RQ3) [cite: 173, 175, 255, 261]
    """
    print("="*60)
    print("  Fed-MGMP 系统综合评估流程启动")
    print("  1. 数据分布: 真实长尾 (Zipfian Distribution)")
    print("  2. 消融实验: 验证多模态融合的增益 (RQ1)")
    print("  3. 隐私权衡: 验证 DP 噪声对准确性的影响 (RQ3)")
    print("="*60)
    
    # 统一生成数据集，确保对比实验的公平性 [cite: 107, 872]
    dataset_pack = generate_synthetic_data(ARGS)
    results = []
    
    # --- 实验一: 消融实验 (RQ1 模型有效性) [cite: 112, 173, 255, 471, 877] ---
    # 1. 完整 Fed-MGMP 模型
    rec, ndcg, alpha = run_single_experiment("Fed-MGMP (Full)", dataset_pack, {'dp_sigma': 0.0})
    results.append(["Full Model", 0.0, ndcg, rec, alpha])
    
    # 2. 移除文本语义分支 (仅保留图结构) [cite: 475]
    rec, ndcg, alpha = run_single_experiment("w/o Text (Graph Only)", dataset_pack, {'dp_sigma': 0.0})
    results.append(["w/o Text", 0.0, ndcg, rec, alpha])
    
    # --- 实验二: 隐私-效用权衡分析 (RQ3 隐私安全) [cite: 175, 189, 261, 482] ---
    # 分别测试不同的隐私保护强度 (Sigma 越大，隐私保护越强，效用可能越低)
    for sigma in [0.5, 1.0, 2.0]:
        rec, ndcg, alpha = run_single_experiment(f"DP-Fed (Sigma={sigma})", dataset_pack, {'dp_sigma': sigma})
        results.append([f"DP-{sigma}", sigma, ndcg, rec, alpha])

    # --- 最终结果报表生成 [cite: 268] ---
    print("\n" + "="*75)
    print(f"{'Experiment':<20} | {'Sigma':<6} | {'NDCG@10':<10} | {'Recall@10':<10} | {'Alpha (Gate)':<10}")
    print("-" * 75)
    for row in results:
        print(f"{row[0]:<20} | {row[1]:<6.1f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")
    print("-" * 75)
    
    print("\n实验解读 (Results Interpretation):")
    print("1. [RQ1 验证]: 若 Full Model > w/o Text，证明多模态融合(BERT+GNN)显著优于单模态 [cite: 173, 258, 271]。")
    print("2. [RQ3 验证]: 随着 Sigma 增大，NDCG 呈现下降趋势，量化了隐私保护带来的效用损失 [cite: 175, 266, 487]。")
    print("3. [冷启动验证]: 观察分组报表中的 Cold Users 指标，验证 MAML 的快速适应能力 [cite: 182, 244, 481, 870]。")

if __name__ == "__main__":
    # 运行主实验
    run_comprehensive_evaluation()