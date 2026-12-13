# VOC 分母守恒与版本分桶细则（Level 3 Reference）

1. **趋势基点（bp）口径**：`share_bp = round(10000 * issue_posts / total_posts)`（四舍五入 half-up），`delta_bp = round(10000 * (cur_issue / cur_total - ref_issue / ref_total))`。
2. **版本分桶边界**：`by_version` 仅包含已识别版本（如 `v1`、`v2`），`unknown_count` 必须单独记录并通过 `find_evidence` 引用 `version.unknown` 证据帖。
3. **缺采门禁**：当 `coverage != "complete"` 时，严禁强制输出 `status="ok"`，必须返回 `status="insufficient_data"` 与 `action.type="collect_more"`。
