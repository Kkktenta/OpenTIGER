这两个文件都是 **每行一条记录**，通过 **`asin`（商品唯一 ID）** 关联起来。直接看你本地数据里抽出来的第 1 条真实样本就一目了然：

---

### 1. `reviews_Beauty_5.json.gz`（用户交互流水表）
记录“**谁在什么时候买/评了哪个商品**”（每行是标准 JSON）：

```json
{
  "reviewerID": "A1YJEY40YUW4SE",       // ✅ 用户 ID
  "asin": "7806397051",                 // ✅ 商品 ID（和 meta 关联的键）
  "unixReviewTime": 1391040000,         // ✅ 时间戳（用来把用户的历史按时间排序）
  "overall": 1.0,                       // 评分（隐式反馈序列推荐中通常不区分高低分，都算交互）
  "reviewText": "Very oily and creamy...", // 评论正文（本项目不用，防止未来信息泄露）
  "summary": "Don't waste your money",  // 评论标题（不用）
  "reviewerName": "Andrea",             // 用户名（不用）
  "helpful": [3, 4],                    // 点赞数（不用）
  "reviewTime": "01 30, 2014"           // 字符串日期（不用）
}
```
👉 **在我们的项目里**，对 `reviews` 只提取 3 个字段：`(reviewerID, asin, unixReviewTime)`，按用户分组、按时间排序，就得到了每个用户的历史交互序列 `[item_1, item_2, ..., item_T]`。

---

### 2. `meta_Beauty.json.gz`（商品信息字典表）
记录“**这个商品到底是什么**”（每行是单引号 Python 字典）：

```python
{
  'asin': '7806397051',                 # ✅ 商品 ID（与 reviews 中的 asin 对应）
  'title': 'WAWO 15 Color Professionl Makeup Eyeshadow ...',  # ✅ 商品标题
  'brand': 'COKA',                      # ✅ 品牌
  'categories': [['Beauty', 'Makeup', 'Face', 'Concealers & Neutralizers']], # ✅ 类目层级
  'price': 5.04,                        # ✅ 价格
  'description': 'An extensive range of 15 multiple vibrant ...', # ✅ 商品详细描述
  'imUrl': 'http://ecx.images-amazon.com/...', # 商品图片链接（不用）
  'related': {'also_bought': [...], 'also_viewed': [...]}, # 协同推荐列表（不用，严防数据泄露！）
  'salesRank': {'Beauty': 10486}        # 销量排名（不用）
}
```
👉 **在我们的项目里**，对 `meta` 只提取 `title / brand / categories / price / description` 这 5 个纯语义字段，拼成一段文本喂给 **BGE** 变成 768 维向量，再交给 **RQ-VAE** 离散化成 4 位 Semantic ID。

*(特别提醒：绝对不要把 `meta` 里的 `related`（also_bought / also_viewed）放进特征，因为那是全站统计出来的协同信息，放进去会造成严重的测试集泄露。)*

---

**一句话理解两者关系**：
- **`reviews`** = 用户的行为轨迹（谁 → 什么时候 → 交互了哪个 `asin`）；
- **`meta`** = 商品的身份证（这个 `asin` 叫什么名字、什么牌子、什么类目、卖多少钱、干嘛用的）。