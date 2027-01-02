# Week 2 任务清单：RQ-VAE 语义 ID 离散化（Stage 3）

> **周期**：Day 8 – Day 13（约 6 天）  
> **硬件环境**：本地 Mac（MPS）+ Kaggle Notebook（T4 × 2）  
> **核心目标**：将 Stage 1 抽取的 12,101 个 768 维 BGE 商品语义向量，通过 **3 级残差量化自编码器（RQ-VAE）** 离散化为层次化、全局唯一的 4 位 **Semantic ID `(c1, c2, c3, c4)`**；重点攻克 **防码本坍塌（利用率 > 90%）** 与 **冲突消歧** 两大面试核心难点，并产出 RQ-VAE 消融实验数据与语义前缀可视化样例。

---

## 一、本周核心里程碑（Deliverables）

- [x] **M1（RQ-VAE 核心架构与单测）**：实现 `rqvae/model.py`（Encoder MLP、3 级 Residual Vector Quantizer、Decoder MLP、Straight-Through Estimator、Commitment Loss），通过 `test/test_rqvae.py` 单元测试。
- [x] **M2（攻克防码本坍塌）**：实现 **K-Means 残差逐级初始化** + **EMA 更新 / Sinkhorn-Knopp 均匀分配**，在 W&B 实时监控每级码本利用率（目标 **L1 / L2 / L3 均 > 90%**）。
- [ ] **M3（RQ-VAE 消融实验）**：对比 `Vanilla` vs `+ K-Means` vs `+ K-Means + EMA / Sinkhorn` 三组变体，记录利用率、3-tuple 碰撞率与重构 MSE（为 README 表 3 奠基）。
- [ ] **M4（全局唯一 Semantic ID + 语义可视化）**：实现 `rqvae/generate_codes.py` 完成第 4 位冲突消歧，产出 `semantic_ids.json`（100% 唯一），并打印共享前缀 `(c1, c2)` 商品样例验证语义层次质量。

---

## 二、下游数据契约（供 Stage 4 TIGER & Trie 树无缝对接）

本周产出统一存放在 `data/processed/beauty/`（并在周末同步更新至 Kaggle Private Dataset）：

| 文件名                      | 格式 / Shape                       | 说明                                                                                          |
| :-------------------------- | :--------------------------------- | :-------------------------------------------------------------------------------------------- |
| `semantic_ids.json`         | `{str(item_id): [c1, c2, c3, c4]}` | 全库 12,101 个商品的全局唯一 4 位语义 ID（`c1,c2,c3 ∈ [0,255]`，`c4 ∈ [0,255]` 为冲突消歧码） |
| `rqvae_stats.json`          | `dict`                             | 每级码本利用率、3-tuple 碰撞率、最大碰撞簇大小、重构 MSE（用于 README 表 3）                  |
| `checkpoints/rqvae_best.pt` | PyTorch `state_dict`               | 最优 RQ-VAE 模型权重（`.gitignore` 忽略，本地与 Kaggle 留存）                                 |

---

## 三、核心数学与架构速览（动手前先吃透）

1. **Encoder / Decoder 结构（对齐 TIGER 原论文）**：
   - **Encoder MLP**：`768 -> 512 -> 256 -> 128 -> 32`（每层 `Linear + LayerNorm/BatchNorm + ReLU/SiLU`，最后一层纯 `Linear` 输出 32 维隐向量 $z$）
   - **Decoder MLP**：`32 -> 128 -> 256 -> 512 -> 768`（对称结构，重构输入 BGE 语义向量 $\hat{x}$）
2. **3 级残差量化（Residual Quantization，$L=3, K=256, d=32$）**：
   - 令初始残差 $r_0 = z$；
   - 对第 $l \in \{0, 1, 2\}$ 级，在码本 $E_l \in \mathbb{R}^{256 \times 32}$ 中找最近邻：
     $$c_l = \arg\min_{k} \|r_l - e_{l,k}\|_2^2, \quad q_l = e_{l, c_l}, \quad r_{l+1} = r_l - q_l$$
   - 最终量化表示：$\hat{z} = q_0 + q_1 + q_2$（粗粒度类目 → 细粒度品牌/功能 → 残差细节！）。
3. **Straight-Through Estimator（梯度直通）+ 联合损失**：
   - 离散 `argmin` 不可导，前向用 $\hat{z}$，反向把 Decoder 的梯度直接透传给 Encoder：
     $$\hat{z}_{\text{st}} = z + \text{sg}(\hat{z} - z)$$
   - 总损失（$\beta = 0.25$）：
     $$\mathcal{L} = \underbrace{\|x - \hat{x}\|_2^2}_{\mathcal{L}_{\text{recon}}} + \sum_{l=0}^{2} \Big(\underbrace{\|\text{sg}(r_l) - q_l\|_2^2}_{\mathcal{L}_{\text{codebook}} \text{ (EMA 时省略)}} + \beta \underbrace{\|r_l - \text{sg}(q_l)\|_2^2}_{\mathcal{L}_{\text{commit}}}\Big)$$

---

## 四、每日执行拆解（Day 8 – Day 13）

### Day 8：实现 RQ-VAE 主体架构（`rqvae/model.py`）与单元测试
**目标**：写出结构清晰、可配置开关的 `VectorQuantizer`、`ResidualQuantizer` 与 `RQVAE`，用 `pytest` 验证张量形状与梯度直通。

- [x] 实现 `Encoder`（`768 -> 512 -> 256 -> 128 -> 32`）与 `Decoder`（`32 -> 128 -> 256 -> 512 -> 768`）。
- [x] 实现单级量化器 `VectorQuantizer(num_embed=256, embed_dim=32, beta=0.25)`：
  - 使用高效欧氏距离公式 $\|r - e\|_2^2 = \|r\|_2^2 + \|e\|_2^2 - 2 r e^\top$（避免广播 `[B, K, D]` 爆显存）；
  - 实现 Straight-Through Estimator（`z_q = z + (z_q - z).detach()`）与 Commitment Loss。
- [x] 实现 3 级串联 `ResidualQuantizer` 与完整 `RQVAE`（提供 `forward(x)` 返回 `(x_hat, recon_loss, vq_loss, indices)` 以及 `get_codes(x)` 推理接口）。
- [x] 编写 `test/test_rqvae.py` 并通过 `uv run pytest -v`：
  - 验证输出 shape：`x_hat: [B, 768]`、`indices: [B, 3]` 且值域严格在 `[0, 255]`；
  - 验证梯度直通：`loss.backward()` 后 Encoder 第一层参数梯度非空且无 `NaN`。

**验收标准**：`uv run pytest -v` 全部通过（含 Week 1 的 6 条测试 + 新增 RQ-VAE 测试）。

---

### Day 9：攻克面试硬难点 1 —— 防码本坍塌（K-Means 初始化 + EMA / Sinkhorn）
**目标**：在 `rqvae/model.py` 中以可开关参数的形式集成防坍塌核心策略，为 Stage 6 消融实验做好准备。

- [x] **K-Means 逐级残差初始化（`init_codebook_with_kmeans(z)`）**：
  - 在第 1 个 Epoch 的首 Batch（或全库 12,101 向量过一次 Encoder 得到的 $z$）上：
    - 第 0 级：对 $r_0 = z$ 跑 `sklearn.cluster.KMeans(n_clusters=256)`，把聚类中心直接赋给码本 $E_0$，算出残差 $r_1 = r_0 - q_0$；
    - 第 1 级：对 $r_1$ 跑 K-Means 初始化 $E_1$，算出 $r_2 = r_1 - q_1$；
    - 第 2 级：对 $r_2$ 跑 K-Means 初始化 $E_2$。
- [x] **EMA 码本更新（`quant_mode="ema"`, `decay=0.99`）+ 死码复活（Dead Code Reset）**：
  - 用滑动平均统计每个码字的命中次数 `cluster_size` 与向量和 `embed_sum`，平滑更新码本中心；
  - 对长期未被命中的死码字（如使用次数 `< 1.0`），用当前 Batch 中随机样本重置，彻底杜绝码本僵死。
- [x] **Sinkhorn-Knopp 均匀分配（`quant_mode="sinkhorn"`, 可选对比）**：
  - 在计算距离矩阵后，对 `-dist / eps` 做 3 步 Sinkhorn 行列交替归一化（双随机矩阵），强制每个 Batch 均匀覆盖码本，防止“马太效应”坍塌。
- [x] 在 `test/test_rqvae.py` 补测 K-Means 初始化与 EMA / Sinkhorn 前向无报错、无 NaN。

**验收标准**：三种模式（`vanilla` / `ema` / `sinkhorn`）及 `use_kmeans_init: true/false` 均可按 YAML 配置自由切换且单测全绿。

---

### Day 10：搭建 RQ-VAE 训练引擎（`rqvae/train_rqvae.py` + `configs/rqvae.yaml`）
**目标**：沿用 Week 1 的「YAML 配置 + W&B + `rich`」工程体系，跑通 RQ-VAE 训练与核心健康指标监控。

- [x] 准备 `configs/rqvae.yaml`（`num_quantizers=3, num_embed=256, embed_dim=32, beta=0.25, batch_size=256, lr=1e-3, epochs=300~500`）。
- [x] 编写 `rqvae/train_rqvae.py`：
  - **关键防坑**：加载 `item_text_emb.npy` 后取 **`emb[1:]`**（`[12101, 768]`），**绝对不要把第 0 行全 0 的 PAD 向量喂进 RQ-VAE！**
  - 每隔若干 Epoch（如每 10 轮）对全库 12,101 个商品做一次无梯度推理，计算并向 W&B 上报 5 个核心健康指标：
    1. `train/recon_loss`、`train/vq_loss`、`train/total_loss`
    2. **每级码本利用率**：`codebook/util_L1`、`util_L2`、`util_L3`（全库去重使用的码字数 `/ 256`）
    3. **3-tuple 碰撞率（Collision Rate）**：`1 - (唯一 (c1, c2, c3) 数量 / 12101)`（目标尽可能低，例如 `< 10%`）
    4. **最大碰撞桶大小（Max Bucket Size）**：单个 `(c1, c2, c3)` 下最多挤了多少件商品（必须 `< 256`，否则第 4 位 `c4` 会溢出词表！）
  - 按综合指标（低碰撞率 + 高利用率 + 低重构 MSE）保存最优权重至 `checkpoints/rqvae_best.pt`。

**验收标准**：训练脚本在本地 Mac MPS / Kaggle T4 上 1–2 分钟跑完，W&B 曲线清晰可见。

---

### Day 11：执行 3 组 RQ-VAE 消融实验（产出 README 表 3 关键数据）
**目标**：用铁打的对照实验证明防坍塌策略的有效性，同时挑出最优码本供 Stage 4 使用。

- [ ] **实验 A（Vanilla RQ-VAE）**：`use_kmeans_init=false, quant_mode=vanilla`
  - 观察现象：大概率出现严重码本坍塌（L1/L2/L3 利用率偏低、大量商品挤在少数码字里、碰撞率飙升）。
- [ ] **实验 B（+ K-Means Init）**：`use_kmeans_init=true, quant_mode=vanilla`
  - 观察现象：初始利用率大幅改善，但训练中后期可能缓慢退化。
- [ ] **实验 C（+ K-Means + EMA / Sinkhorn，主力方案）**：`use_kmeans_init=true, quant_mode=ema`（并可对比 `sinkhorn`）
  - 目标达成：**L1 / L2 / L3 利用率均 > 90%**、碰撞率显著下降、重构 MSE 低且稳定。
- [ ] 将 3 组实验的利用率、碰撞率、重构 MSE 记录到下方实验表与 `results/rqvae_ablation.json`。

**验收标准**：实验 C 的每级码本利用率 `> 90%`，碰撞率合理（如 `< 5%~15%`），最大碰撞桶远小于 `256`。

---

### Day 12：攻克面试硬难点 2 —— 冲突消歧与语义质量可视化（`rqvae/generate_codes.py`）
**目标**：生成全库 100% 唯一的 4 位 Semantic ID，并用可视化样例证明学到了真正的商品语义层次。

- [ ] 编写 `rqvae/generate_codes.py`：
  - 加载最优 `checkpoints/rqvae_best.pt` 与 `item_text_emb.npy[1:]`；
  - 推理得到所有 12,101 个商品的 3 元组 `(c1, c2, c3)`；
  - **第 4 位冲突消歧（Collision Disambiguation）**：
    - 维护计数器 `prefix_counter[(c1, c2, c3)]`；
    - 首次出现分配 `c4 = 0`，第 2 个碰撞商品分配 `c4 = 1`，以此类推；
    - **强断言校验**：
      - `len(semantic_ids) == 12101`
      - 所有 4 元组 **100% 全局唯一**（`len(set(tuple(v) for v in semantic_ids.values())) == 12101`）
      - 所有 `c4 < 256`（保证适配 Stage 4 的分层词表 `Level 3: 768~1023`！）
  - 保存 `data/processed/beauty/semantic_ids.json` 与 `data/processed/beauty/rqvae_stats.json`。
- [ ] **语义层次质量可视化（README 亮点素材）**：
  - 按前缀 `(c1, c2)` 分组，随机抽查 5 个包含 5~15 件商品的语义簇，打印同组商品的 `title`、`brand`、`categories`；
  - 肉眼验证 **“同 `c1` = 大类相近（如护发/彩妆/美甲），同 `(c1, c2)` = 细分类目或同品牌系列高度一致”**；
  - 挑选 2 组最直观的样例记录下来，准备放进 `README.md`！

**验收标准**：`semantic_ids.json` 100% 唯一、无越界，同前缀商品语义高度聚簇。

---

### Day 13：Week 2 复盘、数据同步与 Stage 4 衔接准备
**目标**：固化 Stage 3 全部产出，为下周 TIGER + Trie Beam Search 做好万全准备。

- [ ] 更新 Kaggle Private Dataset `opentiger-beauty-processed`（新增 `semantic_ids.json` 和 `rqvae_stats.json`）。
- [ ] 回填 `README.md` 表 3（RQ-VAE 消融的利用率与碰撞率列）以及精选的语义 ID 前缀样例，勾选 Roadmap 中 Stage 3。
- [ ] 跑一遍全量 `uv run pytest -v`，提交并推送 Week 2 代码到 GitHub。
- [ ] **Week 3 预热**：梳理 Stage 4 分层词表偏移规则（`L0: +0, L1: +256, L2: +512, L3: +768` + 特殊 token `PAD/BOS/EOS`）与 4 层 Trie 树数据结构。

---

## 五、Week 2 高频防踩坑清单（Pitfalls）

1. **严禁把 `item_text_emb.npy[0]`（PAD 全 0 向量）喂进 RQ-VAE**：否则这个全 0 离群点会单独霸占一个聚类中心，破坏码本分布；一定要切片 `emb[1:]`，推理回填时下标 `+1` 还原回 `1..12101`。
2. **欧氏距离计算别用三维广播 `(r[:, None, :] - e[None, :, :]).pow(2)`**：大 Batch 时显存暴涨，用展开公式 `r^2 + e^2 - 2 r e^T`（再 `clamp(min=0.0)` 防浮点微小负数）又快又省显存。
3. **K-Means 必须在“残差”上逐级跑，不能三级都对同一个 $z$ 跑**：第 1 级拟合 $z$，第 2 级必须拟合 $z - q_0$，第 3 级拟合 $z - q_0 - q_1$，否则三级码本学成一模一样！
4. **不要在 `eval()` 模式下更新 EMA 码本**：EMA 统计量更新必须包在 `if self.training:` + `with torch.no_grad():` 里，推理阶段严禁修改码本。
5. **警惕 `c4 >= 256` 溢出**：若碰撞率过高导致某个 `(c1, c2, c3)` 挤了超过 256 件商品，第 4 位会超出 `0~255` 范围，说明 RQ-VAE 坍塌了，必须调大 `epochs` / 检查 K-Means + EMA / 调小 `beta` 或微调 `lr` 直到最大碰撞桶远小于 256。

---

## 六、Week 2 RQ-VAE 消融实验记录表（完成后回填）

> 数据集：`Amazon Beauty (12,101 items, BGE 768-d)` | `L = 3, K = 256, d = 32`

| Variant                       | Util L1 | Util L2 | Util L3 | Collision Rate (3-tuple) | Max Bucket Size | Recon MSE | 备注 |
| :---------------------------- | :-----: | :-----: | :-----: | :----------------------: | :-------------: | :-------: | :--- |
| Vanilla RQ-VAE                |    -    |    -    |    -    |            -             |        -        |     -     | TBD  |
| + K-Means Init                |    -    |    -    |    -    |            -             |        -        |     -     | TBD  |
| **+ K-Means + EMA**           |    -    |    -    |    -    |            -             |        -        |     -     | TBD  |
| + K-Means + Sinkhorn *(可选)* |    -    |    -    |    -    |            -             |        -        |     -     | TBD  |
