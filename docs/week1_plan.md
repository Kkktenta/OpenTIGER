# Week 1 任务清单：数据底座、语义特征抽取与强 Baseline（Stage 1 & Stage 2）

> **周期**：Day 1 – Day 7（约 7 天）  
> **硬件环境**：本地开发 + Kaggle Notebook（T4 × 2）  
> **核心目标**：跑通 Amazon Beauty 5-core 的严格 Leave-One-Out 数据管线、完成全库商品 BGE 语义向量抽取并沉淀为 Kaggle Private Dataset，最后在同一套全库排序评测框架下产出 **GRU4Rec** 与 **SASRec** 的基准指标（含冷启动/低频商品子集）。

---

## 一、本周核心里程碑（Deliverables）

- [x] **M1（数据契约就绪）**：完成 Amazon Beauty 5-core 清洗、ID 映射与严格 Leave-One-Out 切分，零数据泄露。
- [x] **M2（语义特征沉淀）**：使用冻结的 `BAAI/bge-base-en-v1.5` 抽取全库商品 768 维语义向量，打包上传为 Kaggle Private Dataset 供后续 Stage 3–5 复用。
- [x] **M3（统一评测基建）**：实现全库排序评测脚本 `train/evaluator.py`，支持全局及低频/冷启动子集的 `Recall@5/10`、`NDCG@5/10`。
- [x] **M4（强 Baseline 对齐）**：完成 `GRU4Rec` 与 `SASRec` 训练与评测，将基准成绩填入 `README.md` 实验表。

---

## 二、数据格式契约（供 Stage 1–5 统一复用）

为避免后续模块反复改格式，第一周即锁定以下中间产物路径与字段规范（建议统一存放在 `data/processed/beauty/` 并同步至 Kaggle Dataset）：

| 文件名                           | 格式 / Shape                                                      | 说明                                                                           |
| :------------------------------- | :---------------------------------------------------------------- | :----------------------------------------------------------------------------- |
| `item2id.json` / `id2item.json`  | `{asin: int}`                                                     | 商品 ID 映射，**从 `1` 开始编号，`0` 永久保留给 `PAD`**                        |
| `user2id.json`                   | `{reviewerID: int}`                                               | 用户 ID 映射，从 `1` 开始                                                      |
| `item_meta.json`                 | `{item_id: {title, brand, categories, price, description, text}}` | 清洗后的商品元数据及拼接好的完整文本                                           |
| `interactions.pkl`（或 `.json`） | `{train, val, test}`                                              | 按用户组织的时序交互序列（严格 Leave-One-Out）                                 |
| `item_freq.json`                 | `{item_id: count}`                                                | **仅统计 `train` 集**中的商品出现频次，用于冷启动/长尾分桶                     |
| `item_text_emb.npy`              | `float32`, `[N_items + 1, 768]`                                   | 第 0 行为全 0（对应 `PAD`），第 `i` 行对应 `item_id = i` 的 L2 归一化 BGE 向量 |

---

## 三、每日执行拆解（Day 1 – Day 7）

### Day 1：项目骨架搭建 + 数据获取与探索
**目标**：初始化仓库目录结构，跑通 Amazon Beauty 5-core 数据下载与基本统计校验。

- [x] 建立基础目录结构：`data/`、`rqvae/`、`models/`、`train/`、`notebooks/`、`configs/`。
- [x] 使用 `uv` 初始化项目环境（`pyproject.toml` + `uv.lock`），添加核心依赖：`torch`, `transformers`, `sentence-transformers`, `scikit-learn`, `numpy`, `pandas`, `tqdm`, `pyyaml`。
- [x] 下载 **Amazon Reviews 2014 5-core `Beauty`** 交互数据（`reviews_Beauty_5.json.gz`）和元数据（`meta_Beauty.json.gz`）。
- [x] 写一份简短的 EDA 脚本或在 Kaggle Notebook 中核对数据规模：
  - 用户数（约 22,363）、商品数（约 12,101）、交互数（约 198,502）；
  - 元数据缺失率（`title` / `brand` / `categories` / `price` / `description` 的缺失情况）；
  - 用户序列长度分布（最小、中位数、P95、最大长度）。

**验收标准**：能在本地或 Kaggle 顺利读取原始交互与元数据，并输出上述统计报告。

---

### Day 2：时序切分与文本构造（`data/preprocess_amazon.py`）
**目标**：实现可复现的预处理脚本，产出干净的 Leave-One-Out 数据集与商品语义文本。

- [x] **交互排序与去重**：按 `(user, timestamp)` 升序排序（同一时间戳保持稳定排序或去重），过滤交互长度 `< 3` 的异常用户（5-core 理论上均 `>= 5`，仍需做断言检查）。
- [x] **严格 Leave-One-Out 切分**：
  - 设某用户完整序列为 $[i_1, i_2, \dots, i_T]$：
  - `Train`：$[i_1, \dots, i_{T-2}]$（训练时使用滑动窗口或自回归 next-item 监督）
  - `Val`：历史 $[i_1, \dots, i_{T-2}]$（截断最近 `max_len = 20`） $\rightarrow$ 目标 $i_{T-1}$
  - `Test`：历史 $[i_1, \dots, i_{T-1}]$（截断最近 `max_len = 20`） $\rightarrow$ 目标 $i_T$
- [x] **统计训练集物品频次**：**仅用 `Train` 里的交互**统计每个商品的频次，保存为 `item_freq.json`，并统计低频子集占比（如 `freq <= 5`、`freq == 0` 的纯冷启动物品数）。
- [x] **拼接商品语义文本**：按统一模板清洗缺失值（缺失字段用 `"Unknown"` 或省略），截断过长描述（例如 `description` 截断至前 200 词，避免挤占 BGE 512 token 上限）：
  ```text
  Title: {title}; Brand: {brand}; Category: {categories}; Price: {price}; Description: {desc}
  ```
- [x] **编写数据完整性单元测试（Sanity Check）**：
  - 确认 `Val` 和 `Test` 的 target 从未出现在各自的输入历史中（除非用户本身重复购买，需明确记录比例）；
  - 确认所有交互中的 `item_id` 都能在 `item_meta.json` 中找到；
  - 确认 `item_id` 连续覆盖 `1..N_items`，`0` 为 `PAD`。

**验收标准**：运行 `python data/preprocess_amazon.py --dataset beauty` 无报错，所有产物与 Sanity Check 全部通过。

---

### Day 3：BGE 语义向量离线抽取 + Kaggle Dataset 沉淀（`data/extract_text_emb.py`）
**目标**：在 Kaggle T4 上一次性抽取全库商品 768 维语义向量，并做语义近邻人工抽查。

- [x] 编写 `data/extract_text_emb.py`：
  - 加载冻结模型 `BAAI/bge-base-en-v1.5`；
  - 开启 `fp16` / `bf16` 推理、`batch_size = 128`、`max_length = 256`（或 `512`），`normalize_embeddings=True`；
  - 构造 `[N_items + 1, 768]` 的 `float32` 矩阵（第 0 行为全 0），保存为 `item_text_emb.npy`。
- [x] **语义质量 Sanity Check**：随机抽 5 个商品，计算余弦相似度 Top-5 近邻并打印标题与类目，肉眼验证向量质量（确保不是全 NaN、塌缩或错位）。
- [x] **上传 Kaggle Private Dataset**：将 `data/processed/beauty/` 下所有文件打包上传为 Kaggle Private Dataset（例如 `opentiger-beauty-processed`），后续所有 Kaggle Notebook 直接挂载 `/kaggle/input/opentiger-beauty-processed`。

**验收标准**：Kaggle T4 约 3–5 分钟跑完，Top-5 语义近邻合理，Private Dataset 创建完成并可在新 Notebook 中读取。

---

### Day 4：统一全库评测框架（`train/evaluator.py`）与 DataLoader
**目标**：在写任何模型之前，先锁死评测口径，保证 Baseline 与后续 TIGER/DPO 完全公平对比。

- [x] 实现 `train/evaluator.py`：
  - **评测模式**：严格 **Full-Ranking（全库排序）**，对 `1..N_items` 全部候选商品打分排序，严禁采样 100 个负样本；
  - **指标计算**：`Recall@5`、`Recall@10`、`NDCG@5`、`NDCG@10`；
  - **是否过滤历史交互**：明确并与论文对齐（推荐同时提供开关 `filter_history=False/True`，并在文档中固定默认口径，建议与 TIGER / SASRec 标准评测保持一致）；
  - **分桶子集统计**：加载 `item_freq.json`，自动按目标商品的训练集频次输出分桶指标：
    - `All`（全量测试集）
    - `Cold / Tail (freq <= 5)`（低频/冷启动子集，**核心面试亮点指标**）
    - `Warm (freq > 5)`（高频子集）
- [x] 实现通用序列数据集类 `data/dataset.py`（支持左/右 padding、因果 mask 所需长度、`max_len = 20`）。
- [x] 编写 `evaluator.py` 单元测试：构造人工 logits（例如正确答案排第 1、第 5、第 11 位），验证 `Recall@K` 与 `NDCG@K` 数值精确无误。

**验收标准**：`evaluator.py` 单元测试全部通过，接口清晰，后续模型只需传入 `[B, N_items]` 打分矩阵或 Top-K 预测列表即可评测。

---

### Day 5：实现并跑通 Baseline 1 —— `GRU4Rec`
**目标**：跑通端到端训练、验证、早停（Early Stopping）、Checkpoint 保存与测试集评测全流程。

- [x] 实现 `models/gru4rec.py`：
  - `Item Embedding (N_items + 1, d_model, padding_idx=0)` + `Dropout` + `GRU(d_model, d_model, num_layers=1/2)`；
  - 输出层：与 Item Embedding 权重共享（weight tying）做全库内积打分，使用标准 **Full-Softmax CrossEntropyLoss**（T4 上 1.2 万商品直接全库 Softmax 速度很快且效果远优于采样 BPR）。
- [x] 实现通用 Baseline 训练脚本 `train/train_baseline.py`：
  - 支持 `--model gru4rec|sasrec`、`--seed`、`--lr`、`--max_len 20`、`--batch_size 256`；
  - 每轮在 `Val` 上跑 Full-Ranking，按 `NDCG@10` 保存最优权重并启用 Early Stopping（patience = 10）；
  - 训练结束后加载最优权重在 `Test` 上输出全量 + 冷启动子集指标。
- [x] 在 Kaggle T4 上完成 `GRU4Rec` 完整训练并记录日志。

**验收标准**：`GRU4Rec` 训练收敛正常（Loss 稳定下降，Val NDCG@10 明显高于随机基线），Test 全量及冷启动指标记录入档。

---

### Day 6：实现并跑通 Baseline 2 —— `SASRec`
**目标**：实现强序列推荐 Baseline `SASRec`，对齐论文合理量级。

- [x] 实现 `models/sasrec.py`：
  - `Item Embedding` + `Learnable Positional Embedding (max_len=20)` + `LayerNorm` + `Dropout`；
  - 2 层 Causal Transformer Encoder（`d_model=64` 或 `128`, `n_heads=2` 或 `4`, `dropout=0.2~0.5`），注意严格加 **Causal Attention Mask** 与 **Padding Mask**；
  - 训练方式：建议使用 **Full-Softmax CrossEntropyLoss**（或与标准 BCE 对比），对每个非 padding 位置预测下一个商品（All-position supervision，避免只监督最后一位导致欠拟合）。
- [x] 在 Kaggle T4 上运行 `SASRec`，做少量关键超参验证（`d_model ∈ {64, 128}`、`dropout ∈ {0.2, 0.5}`、`lr=1e-3`、`weight_decay`）。
- [x] 核对指标合理性：
  - Amazon Beauty 5-core（Full-Ranking）下，`SASRec` 的 `Recall@10` 通常在 **0.055 – 0.085**、`NDCG@10` 通常在 **0.030 – 0.048** 区间（视 Loss 形式与超参略有浮动）；
  - 确认 `SASRec` 整体优于 `GRU4Rec`，且在 `freq <= 5` 低频子集上表现明显偏弱（这正是后续 TIGER 语义 ID 发挥优势的核心对比点）。

**验收标准**：`SASRec` 跑出稳定、可复现的强基准指标，结果显著合理且无数据泄露迹象。

---

### Day 7：复盘、代码整理与 Week 2 衔接准备
**目标**：固化第一周成果，清理临时代码，确保一切可一键复现。

- [ ] *(可选，延后至 Stage 6 统一沉淀)* 整理 Kaggle Notebook 一键运行脚本放入 `notebooks/`。
- [x] 将 `GRU4Rec` 与 `SASRec` 的最终测试集结果（全局 + 冷启动子集）填入 `README.md` 的实验结果表。
- [x] 固定随机种子（`seed=42`），检查 Git 提交历史与 `.gitignore`（切勿将原始大数据集、`.npy` 向量或 `.pt` 权重提交进 Git 仓库）。
- [x] **Week 2 预热**：完成 W&B + YAML + `rich` 工程化升级，准备进入 Stage 3（RQ-VAE 语义 ID 离散化）。

---

## 四、第一周高频防踩坑清单（Pitfalls）

1. **严禁数据泄露**：`item_freq.json` 只能统计 `Train` 集；`Val` 只能用于早停与调参，**绝不能**把 `Val` 的结果当最终指标或用 `Test` 挑超参。
2. **Padding 与 Causal Mask 方向一致**：SASRec 中若使用左 padding 或右 padding，Position Embedding 和取最后一个有效 token 的索引逻辑必须完全一致，否则指标会暴跌。
3. **PAD 位置不要参与 Loss 和打分**：计算全库 logits 时，把第 0 列（`PAD`）的 logit 置为 `-inf`，避免模型预测出 `0`。
4. **Kaggle 磁盘与会话管理**：单次 Kaggle Session 结束后本地文件会清空，务必在运行完 Stage 1 后立刻通过 `Output -> New Dataset` 固化为 Private Dataset。

---

## 五、Week 1 实验记录表（已完成）

> 数据集：`Amazon Beauty 5-core` | 切分：`Leave-One-Out` | 评测：`Full-Ranking` | `max_len = 20` | `seed = 42`

| Model   | Loss | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | Cold Recall@10 (`freq≤5`) | Cold NDCG@10 (`freq≤5`) | 备注                                       |
| :------ | :--- | :------: | :-------: | :----: | :-----: | :-----------------------: | :---------------------: | :----------------------------------------- |
| GRU4Rec | CE   |  0.0394  |  0.0623   | 0.0255 | 0.0329  |          0.0102           |         0.0047          | `d=64, L=1, dp=0.2, wd=0.01`               |
| SASRec  | CE   |  0.0540  |  0.0816   | 0.0322 | 0.0411  |          0.0200           |         0.0101          | `d=64, L=2, h=2, dp=0.2, wd=0.01`          |
| SASRec  | CE   |  0.0559  |  0.0846   | 0.0325 | 0.0418  |          0.0332           |         0.0160          | `d=64, L=2, h=2, dp=0.5, wd=0.01`          |
| SASRec  | CE   |  0.0541  |  0.0808   | 0.0312 | 0.0399  |          0.0274           |         0.0131          | `d=128, L=2, h=2, dp=0.2`（过拟合）        |
| **SASRec** | **CE** | **0.0579** | **0.0866** | **0.0333** | **0.0425** | **0.0344** | **0.0165** | **`d=128, L=2, h=2, dp=0.5`（最优强基准）** |
