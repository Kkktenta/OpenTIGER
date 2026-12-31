# OpenTIGER

**End-to-End Generative Recommendation with RQ-VAE Semantic IDs, Trie-Constrained Beam Search, and DPO Alignment**

OpenTIGER 是一个基于 **PyTorch** 从 0 到 1 实现的端到端生成式推荐系统项目，完整复现并进阶拓展了 Google **TIGER**（*Recommender Systems with Generative Retrieval*, NeurIPS 2023）路线，并结合 **Trie 前缀树约束解码** 与 **DPO（Direct Preference Optimization）难负样本偏好对齐**，面向 **Kaggle (T4×2)** 算力环境进行了轻量化工程设计。

---

## 系统架构（Architecture）

```mermaid
flowchart LR
    A["Item Metadata\n(Title / Brand / Cat / Price / Desc)"] --> B["Frozen BGE-base-en-v1.5\n768-d Semantic Emb"]
    B --> C["RQ-VAE (3-Level, K=256)\n+ K-Means Init & EMA/Sinkhorn\n+ Collision Disambiguation (c4)"]
    C --> D["Unique 4-Token Semantic ID\n(c1, c2, c3, c4)"]
    D --> E["TIGER Seq2Seq Transformer\n(SFT Next-Item Generation)"]
    E --> F["Trie-Constrained Beam Search\n(100% Valid In-Catalog Items)"]
    E --> G["Hard Negative Mining\n(Top-K Non-Target Predictions)"]
    G --> H["DPO Preference Alignment\n(SFT + DPO Fine-Tuning)"]
    H --> F
```

---

## 核心特性（Highlights）

- **严格公平的评测体系**：采用 **Leave-One-Out** 时序切分 + **全库排序（Full-Ranking）**评测（拒绝采样 100 负样本的虚高指标），同步监控 `Recall@5/10`、`NDCG@5/10` 及**低频/冷启动物品子集（`freq ≤ 5`）**表现。
- **防坍塌 RQ-VAE 语义离散化**：3 级残差量化（`K=256, d=32`），集成 **K-Means 首 Batch 初始化** + **EMA / Sinkhorn-Knopp** 防止码本坍塌（目标利用率 `> 90%`），并通过第 4 位冲突消歧码保证全库商品 Semantic ID 全局唯一。
- **100% 合法的 Trie 约束解码**：离线构建全库商品 4 层前缀树（Trie），在 Beam Search 每一步动态屏蔽非法 token logits（置为 $-\infty$），彻底消除生成式推荐的“幻觉商品”问题。
- **前沿 DPO 偏好对齐（OneRec / DPO4Rec 路线）**：利用 Stage 4 模型的 Trie Beam Search 挖掘高分难负样本（Hard Negatives），通过 DPO + SFT 联合微调进一步拉升排序精度。

---

## 项目路线图（6-Stage Roadmap）

> 详细执行文档：[Week 1 任务清单（Stage 1 & Stage 2）](docs/week1_plan.md) ｜ [Week 2 任务清单（Stage 3：RQ-VAE）](docs/week2_plan.md)

- [x] **Stage 1：数据预处理 + BGE 文本语义向量抽取**
  - Amazon Reviews 5-core (`Beauty` / `Sports`) 严格 Leave-One-Out 切分（`max_len = 20`）
  - 冻结 `BAAI/bge-base-en-v1.5` 抽取 768 维商品语义向量并沉淀为 Kaggle Private Dataset
- [x] **Stage 2：强 Baseline 搭建与统一全库评测**
  - 实现统一全库排序评测器 `train/evaluator.py`（含冷启动分桶）
  - 实现并跑通 `GRU4Rec`、`SASRec` 基准指标
- [ ] **Stage 3：RQ-VAE 语义 ID 离散化**
  - 3 级残差量化 + K-Means 初始化 + EMA/Sinkhorn 防坍塌 + 第 4 位冲突消歧
  - 语义前缀可视化验证（同前缀 = 同类目/相似语义）
- [ ] **Stage 4：TIGER 生成式召回 + Trie 约束 Beam Search**
  - 分层独立词表（~1030 tokens）+ 轻量 Seq2Seq Transformer（4E4D, ~5M–10M 参数）
  - 手写 4 层 Trie 前缀树约束 Beam Search（`beam_size = 10 / 20 / 50`）
- [ ] **Stage 5：DPO 偏好对齐微调**
  - 基于 Beam Search 构造难负样本偏好对 `(history, y_winner, y_loser)`
  - 冻结 Reference Model 进行 $\mathcal{L}_{\text{DPO}} + \lambda \mathcal{L}_{\text{SFT}}$ 微调
- [ ] **Stage 6：系统消融实验与复盘沉淀**
  - 产出主效果对比、冷启动专项、RQ-VAE 消融、Trie 解码消融 4 张完整实验表，并拓展至 `Sports` 验证泛化性

---

## 仓库目录结构（Repository Structure）

```text
OpenTIGER/
├── docs/                 # 周计划、设计文档与实验笔记
│   └── week1_plan.md     # 第一周详细任务清单（Stage 1 & 2）
├── data/                 # 数据预处理、BGE 向量抽取与 Dataset 定义
│   ├── preprocess_amazon.py
│   ├── extract_text_emb.py
│   └── dataset.py
├── rqvae/                # RQ-VAE 模型、训练与 Semantic ID 生成
│   ├── model.py
│   ├── train_rqvae.py
│   └── generate_codes.py
├── models/               # 推荐模型与解码器
│   ├── gru4rec.py
│   ├── sasrec.py
│   ├── tiger.py
│   └── trie_beam_search.py
├── train/                # 统一评测器与各阶段训练入口
│   ├── evaluator.py
│   ├── train_baseline.py
│   ├── train_sft.py
│   └── train_dpo.py
└── notebooks/            # Kaggle (T4×2) 一键运行脚本
```

---

## 数据集与评测规范（Datasets & Evaluation）

| 数据集                                  | 交互规模（参考）                             | 切分方式      | 评测方式     | 核心指标               |
| :-------------------------------------- | :------------------------------------------- | :------------ | :----------- | :--------------------- |
| **Amazon Beauty (5-core)**              | ~22K Users / ~12K Items / ~198K Interactions | Leave-One-Out | Full-Ranking | Recall@5/10, NDCG@5/10 |
| **Amazon Sports (5-core)** *(泛化验证)* | ~35K Users / ~18K Items / ~296K Interactions | Leave-One-Out | Full-Ranking | Recall@5/10, NDCG@5/10 |

- **历史序列截断**：`max_len = 20`
- **冷启动/长尾子集**：严格依据 **训练集（Train）** 商品出现频次划分（如 `freq ≤ 5`）

---

## 环境配置（Environment）

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 环境与依赖（Python >= 3.10, PyTorch >= 2.0，支持本地开发与 Kaggle T4×2）：

```bash
# 1. 初始化并同步环境（已有 pyproject.toml 时）
uv sync

# 2. 从零安装核心依赖（非打包脚本模式）
uv init --no-package --python 3.12
uv add torch transformers sentence-transformers scikit-learn numpy pandas tqdm pyyaml
```

> **Kaggle Notebook 提示**：Kaggle 默认已预装 PyTorch，如需使用 `uv` 快速补充依赖可执行：
> ```bash
> pip install -q uv && uv pip install --system sentence-transformers pyyaml
> ```

---

## 实验结果（Experiments — Updating）

### 1. 主效果对比（Amazon Beauty, Full-Ranking）

| Model                    | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |
| :----------------------- | :------: | :-------: | :----: | :-----: |
| GRU4Rec (`d=64, dp=0.2`) |  0.0394  |  0.0623   | 0.0255 | 0.0329  |
| SASRec (`d=128, dp=0.5`) |  0.0579  |  0.0866   | 0.0333 | 0.0425  |
| TIGER (SFT)              |    -     |     -     |   -    |    -    |
| **TIGER + DPO (Ours)**   |    -     |     -     |   -    |    -    |

### 2. 冷启动 / 长尾商品专项（Train `freq ≤ 5`, `n = 6,197`）

| Model                    | Cold Recall@5 | Cold Recall@10 | Cold NDCG@5 | Cold NDCG@10 |
| :----------------------- | :-----------: | :------------: | :---------: | :----------: |
| GRU4Rec (`d=64, dp=0.2`) |    0.0056     |     0.0102     |   0.0033    |    0.0047    |
| SASRec (`d=128, dp=0.5`) |    0.0216     |     0.0344     |   0.0123    |    0.0165    |
| TIGER (SFT)              |       -       |       -        |      -      |      -       |
| **TIGER + DPO (Ours)**   |       -       |       -        |      -      |      -       |

### 3. RQ-VAE 消融实验（防码本坍塌）

| Variant                        | Codebook Utilization (L1/L2/L3) | Collision Rate | TIGER Recall@10 | TIGER NDCG@10 |
| :----------------------------- | :-----------------------------: | :------------: | :-------------: | :-----------: |
| Vanilla RQ-VAE                 |                -                |       -        |        -        |       -       |
| + K-Means Init                 |                -                |       -        |        -        |       -       |
| **+ K-Means + EMA / Sinkhorn** |                -                |       -        |        -        |       -       |

### 4. 解码策略消融与耗时分析

| Decoding Strategy            | Beam Size | Valid Item Rate | Recall@10 | NDCG@10 | Latency (ms/query) |
| :--------------------------- | :-------: | :-------------: | :-------: | :-----: | :----------------: |
| Unconstrained Beam Search    |    20     |        -        |     -     |    -    |         -          |
| Trie-Constrained Beam Search |    10     |      100%       |     -     |    -    |         -          |
| Trie-Constrained Beam Search |    20     |      100%       |     -     |    -    |         -          |
| Trie-Constrained Beam Search |    50     |      100%       |     -     |    -    |         -          |

---

## 参考论文（References）

- **TIGER**: *Recommender Systems with Generative Retrieval* (Rajput et al., NeurIPS 2023)
- **RQ-VAE**: *Autoregressive Image Generation using Residual Quantization* (Lee et al., CVPR 2022)
- **SASRec**: *Self-Attentive Sequential Recommendation* (Kang & McAuley, ICDM 2018)
- **GRU4Rec**: *Session-based Recommendations with Recurrent Neural Networks* (Hidasi et al., ICLR 2016)
- **DPO**: *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (Rafailov et al., NeurIPS 2023)
