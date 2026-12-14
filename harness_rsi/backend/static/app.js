let lastReceiptId = null;
let selectedJobId = null;
let activeEventSource = null;

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const text = await res.text();
  let data = null;
  try { data = JSON.parse(text); } catch { data = text; }
  if (!res.ok) throw new Error(data?.detail || res.statusText);
  return data;
}

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

async function loadStatus() {
  const ready = await api("/readyz");
  const comps = ready.harness_components || 8;
  const skillsCnt = ready.skills_count ?? 0;
  const mcpEp = ready.mcp_endpoint || "/mcp";
  document.getElementById("status-line").textContent =
    `Dataset: ${ready.dataset_id} · Provider: ${ready.provider} · ${comps}-Component · Stable: ${ready.stable_version_id}` +
    (ready.canary_version_id ? ` · Canary: ${ready.canary_version_id} (${ready.canary_weight}%)` : "") +
    ` · Skills: ${skillsCnt} · MCP: ${mcpEp}`;
}

// 1. Multi-Agent Orchestrator, 3-Tier Memory, Dynamic Skills & 4D Judge
async function sendChat(msg) {
  const out = document.getElementById("chat-output");
  out.textContent = "三路意图识别 · 动态 Skills 注入 · 混合 RAG & Multi-Agent 并行执行中...";
  try {
    const res = await api("/api/v1/orchestrate", {
      method: "POST",
      body: JSON.stringify({ query: msg, session_id: "console-session", user_id: "console-operator" }),
    });
    lastReceiptId = res.receipt_id;
    document.getElementById("judge-btn").disabled = false;
    const guards = (res.guardrail_interventions || []).map((g) => `${g.rule}:${g.action}(recovered=${g.recovered})`).join(", ") || "无";
    const cites = (res.citations || []).map((c) => `- [${c.id}] (${c.source || c.kind}) ${c.title || ""}`).join("\n");
    const intent = res.intent || {};
    const mem = res.memory_context || {};
    const specLine = res.spec_revision ? `\n[ProductSpec] ${res.product_id || "-"} @ ${res.spec_revision} (compliance=${res.compliance_report?.passed})` : "";
    out.textContent =
      `${res.answer}\n\n` +
      `[Intent] ${intent.intent}${intent.is_compound ? " + " + intent.secondary_intent + " (复合并行)" : ""} (conf=${intent.confidence}, escalated=${res.escalated})` +
      specLine + "\n" +
      `[Subagents] ${(res.subagents_used || []).join(" | ")} · [Skills] ${(res.skills_injected || []).join(", ") || "默认"}\n` +
      `[Memory] Redis=${mem.redis_backend} (working=${(mem.working_memory || []).length}, episodic=${(mem.episodic_memory || []).length}, profile=${(mem.user_profile || []).length})\n` +
      `[Receipt] ${res.receipt_id} | Version: ${res.version_id} (${res.route_bucket}) | Guardrails: ${guards}\n` +
      (cites ? `[Citations]\n${cites}` : "");
    document.getElementById("feedback-box").hidden = false;
    await refreshReceipts();
  } catch (err) {
    out.textContent = `请求失败: ${err.message}`;
  }
}

document.getElementById("judge-btn").addEventListener("click", async () => {
  if (!lastReceiptId) return;
  const out = document.getElementById("chat-output");
  try {
    const score = await api("/api/v1/judge/evaluate", {
      method: "POST",
      body: JSON.stringify({ receipt_id: lastReceiptId }),
    });
    out.textContent +=
      `\n\n[LLM-as-Judge 4D] overall=${score.overall_score}/5.0 (passed=${score.passed}) ` +
      `| rel=${score.relevance}, acc=${score.accuracy}, comp=${score.completeness}, help=${score.helpfulness}\n` +
      `[Suggestions] ${(score.suggestions || []).join("；")}`;
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("chat-send").addEventListener("click", () => {
  const val = document.getElementById("chat-input").value.trim();
  if (val) sendChat(val);
});
document.querySelectorAll(".btn.chip").forEach((b) => {
  b.addEventListener("click", () => {
    document.getElementById("chat-input").value = b.dataset.q;
    sendChat(b.dataset.q);
  });
});

document.getElementById("fb-submit").addEventListener("click", async () => {
  if (!lastReceiptId) return;
  try {
    await api("/api/v1/feedback", {
      method: "POST",
      body: JSON.stringify({
        receipt_id: lastReceiptId,
        category: document.getElementById("fb-category").value,
        issue: document.getElementById("fb-issue").value.trim(),
        correction: document.getElementById("fb-correction").value.trim(),
      }),
    });
    document.getElementById("fb-issue").value = "";
    document.getElementById("fb-correction").value = "";
    await refreshFeedback();
  } catch (err) {
    alert(err.message);
  }
});

async function refreshReceipts() {
  const data = await api("/api/v1/receipts?limit=15");
  const el = document.getElementById("receipts-list");
  if (!data.items.length) { el.textContent = "暂无回执"; return; }
  el.innerHTML = data.items.map((r) => `
    <div class="item-card">
      <span class="badge ${r.p0_error ? "danger" : "ok"}">${escapeHtml(r.version_id)} (${escapeHtml(r.route_bucket)})</span>
      <strong>${escapeHtml(String(r.receipt_id).slice(0, 12))}</strong> · ${escapeHtml(r.endpoint)} · ${Number(r.total_tokens || 0)} tok
      <div style="color:#94a3b8;font-size:0.8rem">status=${escapeHtml(r.status)}, guardrails=${Number(r.guardrail_interventions || 0)}, p0=${Boolean(r.p0_error)}</div>
    </div>
  `).join("");
}
document.getElementById("refresh-receipts").addEventListener("click", refreshReceipts);

// 2. Harness Registry, Diff & AAIF Skills Progressive Disclosure
async function refreshHarnesses() {
  const data = await api("/api/v1/harnesses");
  const versions = data.items;
  const wrap = document.getElementById("harness-versions");
  wrap.innerHTML = `<table>
    <thead><tr><th>Version</th><th>Strategy</th><th>Status</th><th>Hash</th><th>Action</th></tr></thead>
    <tbody>
      ${versions.map((v) => `
        <tr>
          <td><strong>${escapeHtml(v.version_id)}</strong></td>
          <td>${escapeHtml(v.strategy)}</td>
          <td><span class="badge ${v.status === "active_stable" ? "ok" : v.status === "rolled_back" ? "danger" : "warn"}">${escapeHtml(v.status)}</span></td>
          <td><code>${escapeHtml(String(v.harness_hash).slice(0, 12))}</code></td>
          <td>${v.status !== "active_stable" ? `<button class="btn small promote-btn" data-v="${escapeHtml(v.version_id)}">上线</button>` : "当前 Stable"}</td>
        </tr>
      `).join("")}
    </tbody>
  </table>`;
  wrap.querySelectorAll(".promote-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api("/api/v1/harnesses/promote", { method: "POST", body: JSON.stringify({ version_id: btn.dataset.v }) });
      await refreshAll();
    });
  });

  const ids = versions.map((v) => v.version_id);
  for (const selId of ["diff-left", "diff-right", "evo-base", "route-stable", "route-canary", "route-shadow"]) {
    const sel = document.getElementById(selId);
    const prev = sel.value;
    const allowNone = selId === "route-canary" || selId === "route-shadow";
    sel.innerHTML = (allowNone ? '<option value="">(无)</option>' : "") + ids.map((id) => `<option value="${escapeHtml(id)}">${escapeHtml(id)}</option>`).join("");
    if (prev && ids.includes(prev)) sel.value = prev;
  }
  if (ids.length > 1) {
    document.getElementById("diff-left").value = ids[0];
    document.getElementById("diff-right").value = ids[ids.length - 1];
  }
}

async function inspectSkill(skillId) {
  const detailBox = document.getElementById("skill-detail");
  const refsBox = document.getElementById("skill-refs");
  try {
    const skill = await api(`/api/v1/skills/${encodeURIComponent(skillId)}`);
    detailBox.textContent =
      `[Level 2: ${skill.name} / ${skill.skill_id}] (${skill.format_standard})\n` +
      `Description: ${skill.description}\n` +
      `Allowed Tools: ${(skill.allowed_tools || []).join(", ") || "all"}\n\n` +
      `${skill.content}`;
    const refs = skill.references || [];
    refsBox.innerHTML = refs.length
      ? refs.map((ref) => `<button class="btn small chip skill-ref-btn" data-skill="${escapeHtml(skill.skill_id)}" data-ref="${escapeHtml(ref)}">Level 3 Reference: ${escapeHtml(ref)}</button>`).join("")
      : '<span style="color:#94a3b8;font-size:0.82rem">无额外参考文件</span>';
    refsBox.querySelectorAll(".skill-ref-btn").forEach((rb) => {
      rb.addEventListener("click", async () => {
        const refRes = await api(`/api/v1/skills/${encodeURIComponent(rb.dataset.skill)}/references/${rb.dataset.ref}`);
        detailBox.textContent = `[Level 3 Reference: ${rb.dataset.skill}/${rb.dataset.ref}]\n\n${refRes.content}`;
      });
    });
  } catch (err) {
    detailBox.textContent = `加载 Skill 失败: ${err.message}`;
  }
}

async function refreshSkills() {
  const listEl = document.getElementById("skills-list");
  if (!listEl) return;
  const data = await api("/api/v1/skills");
  const items = data.items || [];
  if (!items.length) {
    listEl.textContent = "暂无已注册 Skill";
    return;
  }
  listEl.innerHTML = items.map((s) => `
    <button class="btn chip skill-btn" data-skill="${escapeHtml(s.skill_id)}">
      ${escapeHtml(s.display_name || s.name)} (${escapeHtml(s.skill_id)})
    </button>
  `).join("");
  listEl.querySelectorAll(".skill-btn").forEach((btn) => {
    btn.addEventListener("click", () => inspectSkill(btn.dataset.skill));
  });
}

document.getElementById("run-diff").addEventListener("click", async () => {
  const l = document.getElementById("diff-left").value;
  const r = document.getElementById("diff-right").value;
  const diff = await api(`/api/v1/harnesses/${encodeURIComponent(l)}/diff/${encodeURIComponent(r)}`);
  const blocks = Object.entries(diff.diffs).map(([file, patch]) => `=== ${file} ===\n${patch}`).join("\n");
  document.getElementById("diff-viewer").textContent = blocks || "两个版本完全一致。";
});
document.getElementById("refresh-harnesses").addEventListener("click", refreshHarnesses);

// 3. Evolution Jobs + SSE
function subscribeJob(jobId) {
  selectedJobId = jobId;
  if (activeEventSource) activeEventSource.close();
  const log = document.getElementById("sse-log");
  log.textContent = `连接 SSE 流 (${jobId})...\n`;
  activeEventSource = new EventSource(`/api/v1/evolution/jobs/${encodeURIComponent(jobId)}/events`);
  const onAny = (ev) => {
    try {
      const row = JSON.parse(ev.data);
      log.textContent += `[${row.event_type}] r=${row.round_number} ${row.message}\n`;
      if (["completed", "failed", "cancelled"].includes(row.event_type)) {
        activeEventSource.close();
        refreshAll();
      }
    } catch { /* ignore */ }
  };
  ["queued", "started", "round_started", "candidate_proposed", "candidate_accepted", "candidate_rejected", "completed", "failed", "cancelled"]
    .forEach((t) => activeEventSource.addEventListener(t, onAny));
}

async function refreshJobs() {
  const data = await api("/api/v1/evolution/jobs");
  const el = document.getElementById("jobs-list");
  if (!data.items.length) { el.textContent = "暂无任务"; return; }
  el.innerHTML = data.items.map((j) => `
    <div class="item-card">
      <span class="badge ${j.status === "succeeded" ? "ok" : j.status === "failed" ? "danger" : "warn"}">${escapeHtml(j.status)}</span>
      <strong>${escapeHtml(j.job_id)}</strong> · ${escapeHtml(j.strategy)} · base=${escapeHtml(j.base_version_id)} → out=${escapeHtml(j.produced_version_id || "-")}
      <button class="btn small view-job-btn" data-j="${escapeHtml(j.job_id)}" style="float:right">查看</button>
    </div>
  `).join("");
  el.querySelectorAll(".view-job-btn").forEach((b) => {
    b.addEventListener("click", async () => {
      subscribeJob(b.dataset.j);
      const full = await api(`/api/v1/evolution/jobs/${encodeURIComponent(b.dataset.j)}`);
      document.getElementById("evo-holdout-btn").disabled = full.status !== "succeeded";
    });
  });
}

document.getElementById("evo-start").addEventListener("click", async () => {
  const job = await api("/api/v1/evolution/jobs", {
    method: "POST",
    body: JSON.stringify({
      strategy: document.getElementById("evo-strategy").value,
      base_version_id: document.getElementById("evo-base").value || "v0",
      rounds: Number(document.getElementById("evo-rounds").value),
      candidates_per_round: Number(document.getElementById("evo-cands").value),
      auto_promote: document.getElementById("evo-auto-promote").checked,
    }),
  });
  await refreshJobs();
  subscribeJob(job.job_id);
  document.getElementById("evo-holdout-btn").disabled = false;
});

document.getElementById("evo-holdout-btn").addEventListener("click", async () => {
  if (!selectedJobId) return;
  const box = document.getElementById("holdout-box");
  box.textContent = "正在运行独立 Holdout A/B 评测与完整性校验...";
  try {
    const res = await api(`/api/v1/evolution/jobs/${encodeURIComponent(selectedJobId)}/evaluate-holdout`, { method: "POST" });
    box.textContent = JSON.stringify(res.metrics, null, 2);
  } catch (err) {
    box.textContent = `Holdout 评测失败: ${err.message}`;
  }
});

// 4. Routing, Circuit Breaker, Regression & Feedback Queue
document.getElementById("route-weight").addEventListener("input", (e) => {
  document.getElementById("route-weight-val").textContent = e.target.value;
});

async function refreshRoutingAndSuite() {
  const routing = await api("/api/v1/routing");
  document.getElementById("route-stable").value = routing.stable_version_id;
  document.getElementById("route-canary").value = routing.canary_version_id || "";
  document.getElementById("route-shadow").value = routing.shadow_version_id || "";
  document.getElementById("route-weight").value = routing.canary_weight;
  document.getElementById("route-weight-val").textContent = String(routing.canary_weight);

  const breaker = await api("/api/v1/circuit-breaker/events");
  document.getElementById("breaker-events").innerHTML = breaker.items.length
    ? breaker.items.map((e) => `<div class="item-card"><span class="badge danger">TRIP</span>${escapeHtml(e.canary_version_id)} → ${escapeHtml(e.fallback_version_id)}: ${escapeHtml(e.reason)}</div>`).join("")
    : "无熔断触发记录";

  const suite = await api("/api/v1/regression-suite");
  document.getElementById("regression-list").innerHTML = suite.items.length
    ? suite.items.map((c) => `<div class="item-card"><strong>${escapeHtml(c.case_id)}</strong> [${escapeHtml(c.task_type)}] · ${escapeHtml(c.origin)} · ${escapeHtml((c.failure_codes || []).join(", "))}</div>`).join("")
    : "暂无回归用例";
}

async function refreshFeedback() {
  const fb = await api("/api/v1/feedback");
  const el = document.getElementById("feedback-queue");
  el.innerHTML = fb.items.length
    ? fb.items.map((f) => `
      <div class="item-card">
        <span class="badge ${f.status === "approved" ? "ok" : f.status === "rejected" ? "danger" : "warn"}">${escapeHtml(f.status)}</span>
        <strong>${escapeHtml(f.category)}</strong> · ${escapeHtml(f.issue)} → ${escapeHtml(f.correction)}
        ${f.status === "pending" ? `<button class="btn small approve-fb" data-f="${escapeHtml(f.feedback_id)}">采纳为 Harness 改进</button>` : ""}
      </div>
    `).join("")
    : "暂无待审核纠错";
  el.querySelectorAll(".approve-fb").forEach((b) => {
    b.addEventListener("click", async () => {
      await api(`/api/v1/feedback/${encodeURIComponent(b.dataset.f)}/review`, { method: "POST", body: JSON.stringify({ decision: "approve", target: "harness" }) });
      await refreshFeedback();
    });
  });
}

document.getElementById("save-routing").addEventListener("click", async () => {
  try {
    await api("/api/v1/routing", {
      method: "PUT",
      body: JSON.stringify({
        stable_version_id: document.getElementById("route-stable").value,
        canary_version_id: document.getElementById("route-canary").value || null,
        canary_weight: Number(document.getElementById("route-weight").value),
        shadow_version_id: document.getElementById("route-shadow").value || null,
      }),
    });
    await refreshAll();
  } catch (err) { alert(err.message); }
});

document.getElementById("rollback-btn").addEventListener("click", async () => {
  await api("/api/v1/harnesses/rollback", { method: "POST", body: JSON.stringify({}) });
  await refreshAll();
});

document.getElementById("mine-btn").addEventListener("click", async () => {
  await api("/api/v1/regression-suite/mine", { method: "POST", body: JSON.stringify({ limit: 50 }) });
  await refreshRoutingAndSuite();
});

async function refreshProducts() {
  const box = document.getElementById("products-box");
  const vocBox = document.getElementById("voc-insights-box");
  if (!box) return;
  const data = await api("/api/v1/products");
  const items = data.items || [];
  if (!items.length) { box.textContent = "暂无已绑定产品"; return; }
  box.innerHTML = items.map((p) => `
    <div class="item-card">
      <span class="badge ok">${escapeHtml(p.latest_revision || "no-spec")}</span>
      <strong>${escapeHtml(p.name)}</strong> (${escapeHtml(p.product_id)}) · 历史笔记 ${Number(p.reference_notes_count || 0)} 篇
    </div>
  `).join("");
  if (vocBox) {
    const pid = items[0].product_id;
    const voc = await api(`/api/v1/products/${encodeURIComponent(pid)}/voc-insights`);
    const ins = voc.insight;
    if (!ins) {
      vocBox.textContent = "暂未采集评论/搜索 VOC 快照，点击右上角「采集评论/搜索痛点」可模拟拉取并挖掘。";
    } else {
      const pains = (ins.top_pain_questions || []).map((q) => `${q.topic}(${q.mentions}次)`).join(" · ") || "无";
      const bfs = (ins.backfire_claims || []).map((b) => b.lesson_cue).join("；") || "无";
      vocBox.innerHTML = `
        <div class="item-card">
          <span class="badge warn">已挖掘 ${Number(ins.deduped_items || 0)} 条净评价</span>
          <strong>高频痛点：</strong>${escapeHtml(pains)}<br/>
          <span style="color:#94a3b8;font-size:0.82rem"><strong>打脸避坑：</strong>${escapeHtml(bfs)}</span>
        </div>
      `;
    }
  }
}
const refreshProdBtn = document.getElementById("refresh-products");
if (refreshProdBtn) refreshProdBtn.addEventListener("click", refreshProducts);
const runWatchlistBtn = document.getElementById("run-watchlist");
if (runWatchlistBtn) {
  runWatchlistBtn.addEventListener("click", async () => {
    const data = await api("/api/v1/products");
    const pid = (data.items && data.items[0]?.product_id) || "lenovo_tianxi_ai_2026";
    await api(`/api/v1/products/${encodeURIComponent(pid)}/watchlist/run`, { method: "POST" });
    await refreshAll();
  });
}

async function refreshAll() {
  await loadStatus();
  await refreshHarnesses();
  await refreshSkills();
  await refreshReceipts();
  await refreshProducts();
  await refreshJobs();
  await refreshRoutingAndSuite();
  await refreshFeedback();
}

refreshAll().catch(console.error);
