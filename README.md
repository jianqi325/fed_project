# Fed Project: Fed-MGMP 联邦多模态推荐实验

这个项目实现了一个轻量级的联邦推荐实验框架，用合成数据模拟“用户-物品交互图 + 用户语义文本特征”的多模态推荐场景，并比较完整模型、去文本消融模型、差分隐私噪声强度变化下的推荐效果。

## 主要改动

- 优化模型融合层：在 LightGCN 图结构分支和语义文本分支之间加入可学习门控，并用残差自注意力完成融合。
- 稳定训练目标：输出向量做归一化，评分预测映射到 1-5 分区间，减少本地客户端训练发散风险。
- 提升训练效率：客户端 support/query 阶段改为批量计算，不再对每一条交互重复执行完整前向传播。
- 增强可解释性：模型返回 `Graph alpha`，表示融合时平均分配给图结构分支的权重。
- 整理工程结构：代码放在仓库根目录，新增 README、依赖文件和 Git 忽略规则。

## 项目结构

```text
.
├── config.py        # 全局配置
├── data_loader.py   # 合成联邦推荐数据生成
├── fed_system.py    # 联邦客户端与服务器聚合逻辑
├── main.py          # 综合实验入口
├── model.py         # Fed-MGMP 模型定义
├── plot_utils.py    # 论文图表绘制辅助脚本
├── requirements.txt # Python 依赖
└── README.md
```

## 环境安装

建议使用 Python 3.10 或更新版本。

```bash
pip install -r requirements.txt
```

如果需要 GPU，请按 PyTorch 官网说明安装匹配 CUDA 版本的 `torch`。

## 运行实验

```bash
python main.py
```

脚本会依次运行：

1. `Fed-MGMP (Full)`：完整多模态模型。
2. `w/o Text (Graph Only)`：去掉文本语义分支的消融实验。
3. `DP-Fed`：不同 `dp_sigma` 下的隐私-效果权衡实验。

输出指标包含：

- `Recall@10`：真实 query 物品被 Top-10 推荐命中的比例。
- `NDCG@10`：考虑排序位置的推荐质量。
- `Graph alpha`：模型融合时对 LightGCN 图结构分支的平均权重。

## 绘图

```bash
python plot_utils.py
```

会生成：

- `exp_ablation.png`
- `exp_privacy.png`

## 可调参数

主要参数位于 `config.py`：

- `num_users`、`num_items`：合成数据规模。
- `embed_dim`、`gcn_layers`、`fusion_heads`：模型结构。
- `rounds`、`clients_per_round`：联邦训练轮数和每轮客户端数量。
- `dp_clip`、`dp_sigma`：差分隐私梯度裁剪和噪声强度。
- `seed`：随机种子，便于复现实验。

## 说明

当前数据集为合成数据，适合课程项目、论文方法验证和联邦推荐流程演示。若要接入真实数据，需要将 `data_loader.py` 替换为真实交互记录、文本嵌入和图结构构建逻辑。
