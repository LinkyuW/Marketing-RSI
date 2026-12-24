# 天禧 AI 11 月小红书真实数据本地采集与导出规范（可直接喂给本地 AI）

> **用途**：将本文件与同目录的 `local_xhs_bundle.py` 一起交给本地电脑上的 AI / 脚本执行。  
> 采集完成后，只需将生成的 **`xhs_nov_2026_voc.jsonl`** 和 **`xhs_nov_2026_hit_flop_notes.jsonl`** 发回给云端 `Marketing-RSI` 即可直接入库评测与对比测试。

---

## 一、采集目标与范围（2026 年 11 月）

- **时间窗口**：`2026-11-01T00:00:00Z` ~ `2026-11-30T23:59:59Z`（北京时间 `2026-11-01 08:00` ~ `2026-12-01 07:59`，如笔记只显示 `11-xx` 默认按 `2026-11-xx` 补齐）。
- **产品标识（固定）**：`product_id = "lenovo_tianxi_ai_2026"`。
- **采集渠道 1 — 天禧 AI / 联想官方小红书号（`channel: "account_comment"`）**：
  - 打开联想 / 天禧 AI 官方小红书账号主页，筛选 **2026 年 11 月**发布的笔记（建议 **3~10 篇**）。
  - 抓取每篇笔记正文摘要（可作为背景）以及评论区的**高赞评论 + 高频追问评论**（建议每篇 Top **15~30 条**，总计 **40~120 条**）。
  - 重点关注评论：老款机型/非元启能不能用、内存占用/耗电/弹窗抱怨、双11 Token/能量值规则咨询、飞书/AI 妙记实测反馈。
- **采集渠道 2 — 关键词搜索真实用户笔记与热评（`channel: "search_note"`）**：
  - 依次搜索关键词：`天禧AI`、`联想天禧4.5`、`AI元启`、`天禧AI 卸载`、`天禧AI 飞书`。
  - 筛选 **2026 年 11 月**的真实用户分享/避坑/吐槽笔记（建议 **10~20 篇**）及其高赞评论（建议累计 **30~80 条**）。
- **采集渠道 3 — 历史爆款 / 低互动（或翻车）对照笔记样本（用于 `xhs_nov_2026_hit_flop_notes.jsonl`）**：
  - **爆款样本（`label: "hit"`，建议 3~5 篇）**：11 月高赞/高收藏/高正向评论的「天禧 AI / 联想 AI PC」种草笔记。
  - **翻车/低互动样本（`label: "flop"`，建议 3~5 篇）**：11 月互动极低，或虽然有曝光但评论区集中吐槽“广告感重 / 没写清仅限元启 / 误导权益 / 后台弹窗”的笔记。

---

## 二、安全与脱敏要求（必守）

1. **严禁回传任何敏感凭据**：输出 JSONL 中**绝对禁止**包含 `Cookie`、`web_session`、`a1`、`x-s`、`Authorization`、账号手机号、个人主页微信号等隐私字段。
2. **URL 必须剥离追踪参数**：所有 `source_url` 必须清洗为裸链接格式 `https://www.xiaohongshu.com/explore/<note_id>`（去掉 `?xsec_token=...`、`?xsec_source=...` 等 query 参数）。
3. **只写可核验的真实抓取内容**：如果某篇评论时间无法确定是否在 11 月，标注真实抓到的发布时间或明确跳过，不编造不存在的 `note_id`。

---

## 三、输出文件格式契约（严格 JSONL：每行一个合法 JSON）

### 文件 1：`xhs_nov_2026_voc.jsonl`（对应 `CrawledVOCItem`）

每行字段要求（**禁止额外未定义字段**）：

```json
{
  "item_id": "XHS-NOV-0001",
  "product_id": "lenovo_tianxi_ai_2026",
  "channel": "account_comment",
  "note_id": "673a1b2c000000001a02xxxx",
  "text": "2024款非元启小新能安装天禧4.5吗？官网好像写仅支持元启版",
  "likes": 86,
  "published_at_utc": "2026-11-18T11:20:00Z",
  "source_url": "https://www.xiaohongshu.com/explore/673a1b2c000000001a02xxxx"
}
```

字段约束：
- `item_id`：字符串，全局唯一 ID（如 `XHS-NOV-0001`）。
- `product_id`：固定 `"lenovo_tianxi_ai_2026"`。
- `channel`：仅允许 `"account_comment"` 或 `"search_note"`。
- `note_id`：真实小红书笔记 ID（24 位 hex 或官方 note_id）。
- `text`：评论或笔记正文本体（`1~4000` 字；若为搜索笔记本身，建议拼接 `【标题】正文摘要`）。
- `likes`：整数 `>= 0`（点赞数）。
- `published_at_utc`：ISO-8601 UTC 时间字符串（如 `"2026-11-18T11:20:00Z"`）。
- `source_url`：已去参的 `https://www.xiaohongshu.com/explore/<note_id>` 或 `null`。

---

### 文件 2：`xhs_nov_2026_hit_flop_notes.jsonl`（对应 `ImportedNoteItem`）

每行字段要求（**禁止额外未定义字段**）：

```json
{
  "note_id": "673a1b2c000000001a02xxxx",
  "product_id": "lenovo_tianxi_ai_2026",
  "label": "hit",
  "title": "出差带ThinkBook连飞书做周报真的救命",
  "content": "（真实笔记完整正文……）",
  "tags": ["天禧AI", "联想AIPC", "打工人效率"],
  "likes": 1240,
  "collects": 680,
  "comments": 95,
  "human_diagnosis": "前3行用高铁出差场景痛点切入，末尾补齐仅限AI元启机型前提，评论区无打脸吐槽。"
}
```

字段约束：
- `label`：仅允许 `"hit"` 或 `"flop"`。
- `title`：`1~200` 字；`content`：`1~6000` 字；`tags`：字符串数组；`likes`/`collects`/`comments`：非负整数；`human_diagnosis`：不超过 `500` 字（简述为何爆/为何翻车）。

---

## 四、给本地 AI 的执行提示词（可直接整段复制发给你的本地 AI）

```text
请帮我采集 2026 年 11 月小红书上关于「联想天禧 AI」的真实公开数据（我已经在本机浏览器登录小红书 / 或可用本地 MediaCrawler / Playwright 连接已登录会话）。

请严格遵守同目录下的 `LOCAL_XHS_COLLECTION_SPEC.md`：
1. 采集两类渠道（时间限 2026-11-01 ~ 2026-11-30）：
   - 官方账号（channel="account_comment"）：天禧 AI / 联想官方号 11 月笔记及其高赞/典型评论 40~120 条；
   - 关键词搜索（channel="search_note"）：搜索「天禧AI」「联想天禧4.5」「AI元启」「天禧AI 卸载」「天禧AI 飞书」，采集 11 月笔记及热评 30~80 条；
   - 另外挑出 3~5 篇 11 月高赞爆款笔记（label="hit"）和 3~5 篇低互动/被评论区质疑的笔记（label="flop"），总结每篇的 `human_diagnosis`。
2. 调用 `python local_xhs_bundle.py convert --input <你的原始导出.json/jsonl> --out-dir ./output` 自动完成 11 月时间窗口过滤、URL 脱敏（去除 xsec_token）、去噪去重，并生成 `xhs_nov_2026_voc.jsonl` 和 `xhs_nov_2026_hit_flop_notes.jsonl`。
3. 再运行 `python local_xhs_bundle.py validate --voc ./output/xhs_nov_2026_voc.jsonl --notes ./output/xhs_nov_2026_hit_flop_notes.jsonl`，确认输出全部 `passed: true` 且不含任何 cookie/token。
4. 完成后把 `xhs_nov_2026_voc.jsonl` 和 `xhs_nov_2026_hit_flop_notes.jsonl` 交付给我。
```
