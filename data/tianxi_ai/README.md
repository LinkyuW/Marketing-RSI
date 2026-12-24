# 天禧 AI 示例数据说明与本地小红书 11 月数据导入指南

## 目录文件说明

- `tianxi_ai_4.5_feishu_spec.md`：基于联想官方使用手册、驱动下载中心（2026-11-19）及 2026 年 10–11 月天禧 AI 4.5 公开资料整理的**准确功能与营销合规文档**。
- `nov_2026_public_voc_sample.jsonl`：2026 年 11 月真实公开网页社区（联想官方社区、驱动中心、什么值得买、雷科技）的用户反馈样本（已按 `CrawledVOCItem` Schema 格式化，可直接通过 `LocalExportFileConnector` 或 `POST /api/v1/products/lenovo_tianxi_ai_2026/snapshots/ingest` 导入）。

## 为什么这里没有直接附带抓取的小红书原帖/评论？

远程容器中的受控浏览器仅提供只读视图，不支持人工扫码登录或绕过认证墙。访问 `https://www.xiaohongshu.com/search_result?keyword=天禧AI` 会触发「登录后查看搜索结果」登录弹窗，因此系统严格遵守边界规范，**不伪造任何小红书 Note ID 或评论内容**。

## 如何在你本机登录后导入 11 月小红书官方账号与 VOC 数据

在你自己的本地电脑上使用已登录的小红书浏览器会话（例如 **MediaCrawler** 或 **Playwright** 脚本）采集 11 月官方账号笔记评论与关键词搜索笔记后，导出为 JSONL（每行一个 JSON 对象），保存为例如 `data/tianxi_ai/xhs_nov_2026_export.jsonl`，字段格式如下：

```json
{
  "item_id": "XHS-202611-001",
  "product_id": "lenovo_tianxi_ai_2026",
  "channel": "account_comment",
  "note_id": "<真实小红书note_id>",
  "text": "<用户真实评论正文>",
  "likes": 42,
  "published_at_utc": "2026-11-18T11:20:00Z",
  "source_url": "https://www.xiaohongshu.com/explore/<真实note_id>"
}
```

> `channel` 取值为 `"account_comment"`（官方账号评论区）或 `"search_note"`（关键词搜索笔记/热评）。

### 方式一：通过 `Watchlist` + `mediacrawler_export` 一键拉取

```bash
curl -X PUT http://localhost:8000/api/v1/products/lenovo_tianxi_ai_2026/watchlist \
  -H "Content-Type: application/json" \
  -d '{
    "official_account_id": "<联想/天禧AI官方小红书号ID>",
    "search_keywords": ["天禧AI", "联想天禧4.5", "AI元启"],
    "connector_type": "mediacrawler_export",
    "export_path": "data/tianxi_ai/xhs_nov_2026_export.jsonl",
    "cron_expr": "0 2 * * *",
    "enabled": true
  }'

curl -X POST http://localhost:8000/api/v1/products/lenovo_tianxi_ai_2026/watchlist/run
```

### 方式二：直接通过 `snapshots/ingest` 推送增量快照

```bash
python3 - <<'PY'
import json, urllib.request
items = [json.loads(line) for line in open("data/tianxi_ai/xhs_nov_2026_export.jsonl", encoding="utf-8") if line.strip()]
req = urllib.request.Request(
    "http://localhost:8000/api/v1/products/lenovo_tianxi_ai_2026/snapshots/ingest",
    data=json.dumps({"items": items, "mine_backfire_cases": True}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
print(urllib.request.urlopen(req).read().decode("utf-8"))
PY
```
