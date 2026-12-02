"use strict";

const $ = (sel) => document.querySelector(sel);

const state = {
  jobs: [],
  batches: [],
  stats: {},
  config: {},
  crews: [],
  selectedJobId: null,
  polling: false,
  timer: null,
};

// ---------------------------------------------------------------- helpers

function fmtInt(n) {
  return typeof n === "number" ? n.toLocaleString("en-US") : String(n ?? "-");
}

function fmtPct(x) {
  return typeof x === "number" ? `${(x * 100).toFixed(1)}%` : "-";
}

function fmtTime(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  return d.toLocaleTimeString("zh-CN", { hour12: false }) +
    "." + String(d.getMilliseconds()).padStart(3, "0");
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let body = null;
  try {
    body = await res.json();
  } catch (_) {
    body = null;
  }
  if (!res.ok) {
    const detail = body && body.detail ? body.detail : res.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return body;
}

function setMsg(id, text, kind = "") {
  const node = $(id);
  node.textContent = text || "";
  node.className = "msg" + (kind ? " " + kind : "");
}

function crewIdFromInput(sel) {
  const raw = ($(sel).value || "").trim();
  return raw ? raw : null;
}

// --------------------------------------------------------------- submission

function sampleLongTicket(n = 26) {
  const clauses = [
    "2号冷却风机电机轴承温度持续偏高，现场检查发现润滑脂干涸，运行电流约38A，振动值0.9mm/s。",
    "值班人员到场确认配电柜内接触器有轻微异味，已断电挂牌，等待检修班更换。",
    "循环水泵出口压力波动，压力表指针在0.32至0.55MPa之间摆动，怀疑出口阀门卡涩。",
    "空压机加载频繁，排气温度报警，检查油位正常，冷却器表面有积灰。",
    "车间照明回路跳闸，测量绝缘电阻偏低，线路存在受潮情况，需要逐段排查。",
    "主电机启动时有异响，轴承座温度约75摄氏度，已安排停机检查联轴器对中。",
    "除尘风机振动超标，地脚螺栓松动，紧固后复测振动仍偏高，待更换叶轮。",
    "变频器报过流故障，复位后可运行一段时间，电流采样线束存在磨损。",
  ];
  const parts = [];
  for (let i = 0; i < n; i += 1) parts.push(clauses[i % clauses.length]);
  return `工单编号：GSB-${Date.now().toString().slice(-6)}\n` + parts.join("");
}

const SAMPLE_SHORT = "设备报警：3号泵电机温度过高，已停机检查，轴承润滑不良，等待更换轴承。";

$("#submit-btn").addEventListener("click", async () => {
  const text = $("#ticket-text").value;
  if (!text.trim()) {
    setMsg("#submit-msg", "请先粘贴正文。", "error");
    return;
  }
  const crewId = crewIdFromInput("#crew-input");
  $("#submit-btn").disabled = true;
  setMsg("#submit-msg", "提交中…");
  try {
    const job = await api("/api/jobs", {
      method: "POST",
      body: JSON.stringify(crewId ? { text, crew_id: crewId } : { text }),
    });
    const crewNote = job.crew_id ? `，班组 ${job.crew_id}` : "";
    setMsg(
      "#submit-msg",
      `已提交 ${job.id}（${job.chunk_count} 个分片${crewNote}）`,
      "ok"
    );
    state.selectedJobId = job.id;
    await refresh();
  } catch (err) {
    setMsg("#submit-msg", `提交失败：${err.message}`, "error");
  } finally {
    $("#submit-btn").disabled = false;
  }
});

$("#submit-twice-btn").addEventListener("click", async () => {
  const crewId = crewIdFromInput("#crew-input");
  $("#submit-twice-btn").disabled = true;
  setMsg("#submit-msg", "提交长文 + 短文…");
  try {
    const payload = { texts: [sampleLongTicket(), SAMPLE_SHORT] };
    if (crewId) payload.crew_id = crewId;
    const res = await api("/api/jobs/bulk", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    const ids = res.jobs.map((j) => j.id).join(", ");
    const crewNote = crewId ? `，班组 ${crewId}` : "";
    setMsg("#submit-msg", `已提交 ${ids}（长文与短文各一篇${crewNote}）`, "ok");
    await refresh();
  } catch (err) {
    setMsg("#submit-msg", `提交失败：${err.message}`, "error");
  } finally {
    $("#submit-twice-btn").disabled = false;
  }
});

// ------------------------------------------------------------- crew quota

async function queryCrew() {
  const crewId = crewIdFromInput("#crew-query");
  if (!crewId) {
    setMsg("#crew-msg", "请先填写班组号。", "error");
    return;
  }
  try {
    const crew = await api(`/api/crews/${encodeURIComponent(crewId)}`);
    if (!crew.known && crew.balance === 0) {
      setMsg("#crew-msg", `班组 ${crew.crew_id} 尚未建账，余额 0（提交工单或补额后建账）。`);
    } else {
      setMsg(
        "#crew-msg",
        `班组 ${crew.crew_id}：余额 ${fmtInt(crew.balance)}，累计扣额 ${fmtInt(crew.debited)}。`,
        "ok"
      );
    }
  } catch (err) {
    setMsg("#crew-msg", `查询失败：${err.message}`, "error");
  }
}

async function topUpCrew(crewIdArg) {
  const crewId = crewIdArg || crewIdFromInput("#crew-query");
  const amount = Number($("#topup-input").value);
  if (!crewId) {
    setMsg("#crew-msg", "请先填写班组号。", "error");
    return;
  }
  if (!Number.isInteger(amount) || amount <= 0) {
    setMsg("#crew-msg", "补额必须是正整数。", "error");
    return;
  }
  try {
    const crew = await api("/api/crews/topup", {
      method: "POST",
      body: JSON.stringify({ crew_id: crewId, amount }),
    });
    setMsg(
      "#crew-msg",
      `已为班组 ${crew.crew_id} 补额 ${fmtInt(amount)}，当前余额 ${fmtInt(crew.balance)}；余额不足的工单将继续计算。`,
      "ok"
    );
    await refresh();
  } catch (err) {
    setMsg("#crew-msg", `补额失败：${err.message}`, "error");
  }
}

$("#crew-query-btn").addEventListener("click", queryCrew);
$("#topup-btn").addEventListener("click", () => topUpCrew());

$("#delay-btn").addEventListener("click", async () => {
  const value = Number($("#delay-input").value);
  try {
    const res = await api("/api/delay", {
      method: "POST",
      body: JSON.stringify({ delay_ms: value }),
    });
    setMsg("#delay-msg", `已设为 ${res.delay_ms} ms`, "ok");
    await refresh();
  } catch (err) {
    setMsg("#delay-msg", `设置失败：${err.message}`, "error");
  }
});

// ------------------------------------------------------------------ cancel

async function cancelJob(id) {
  try {
    await api(`/api/jobs/${id}/cancel`, { method: "POST" });
  } catch (err) {
    if (!/already|not found/i.test(err.message)) {
      setMsg("#submit-msg", `取消失败：${err.message}`, "error");
    }
  }
  await refresh();
}

// ---------------------------------------------------------------- renderers

function renderJobs() {
  const list = $("#job-list");
  const empty = $("#jobs-empty");
  list.replaceChildren();
  if (!state.jobs.length) {
    empty.hidden = false;
    return;
  }
  empty.hidden = true;

  for (const job of state.jobs) {
    const li = el("li", "job" + (job.id === state.selectedJobId ? " selected" : ""));
    li.dataset.id = job.id;

    const top = el("div", "job-top");
    const left = el("div");
    left.append(
      el("span", "badge " + job.status, job.status),
      el("span", "job-id", " " + job.id)
    );
    const actions = el("div", "job-actions");
    if (job.status === "queued" || job.status === "running" || job.status === "blocked") {
      const btn = el("button", "danger", "取消");
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        btn.disabled = true;
        cancelJob(job.id);
      });
      actions.append(btn);
    }
    top.append(left, actions);

    const preview = el("div", "job-preview", job.text_preview || "(空)");

    const meta = el("div", "job-meta");
    if (job.crew_id) {
      meta.append(el("span", "crew-tag", `班组 ${job.crew_id}`));
    }
    meta.append(
      el("span", "", `${fmtInt(job.token_count)} token`),
      el("span", "", `${fmtInt(job.done_chunks)}/${fmtInt(job.chunk_count)} 分片`),
      el("span", "", `进度 ${fmtPct(job.progress)}`)
    );
    if (job.charged_positions) {
      meta.append(el("span", "", `已扣 ${fmtInt(job.charged_positions)} 位置`));
    }
    if (job.status === "blocked") {
      meta.append(el("span", "warn-text", "余额不足，补额后继续"));
    }
    if (job.status === "completed" && typeof job.raw_norm === "number") {
      meta.append(el("span", "", `原始均值范数 ${job.raw_norm.toFixed(4)}`));
    }

    const progress = el("div", "progress " + job.status);
    const bar = el("span");
    bar.style.width = `${Math.min(100, job.progress * 100)}%`;
    progress.append(bar);

    li.append(top, preview, meta, progress);
    li.addEventListener("click", () => selectJob(job.id));
    list.append(li);
  }
}

function renderBatches() {
  const tbody = $("#batch-body");
  const table = $("#batch-table");
  const empty = $("#batches-empty");
  tbody.replaceChildren();
  if (!state.batches.length) {
    empty.hidden = false;
    table.hidden = true;
    return;
  }
  empty.hidden = true;
  table.hidden = false;

  for (const b of state.batches) {
    const tr = el("tr", b.state === "running" ? "active-batch" : "");
    tr.append(
      el("td", "num", String(b.number)),
      el("td", "", b.state === "running" ? "运行中" : "已完成"),
      el("td", "num", `${fmtInt(b.padded_positions)} / ${fmtInt(b.capacity)}`),
      el("td", "num", fmtInt(b.valid_tokens)),
      el("td", "num", fmtInt(b.charged_positions)),
      el(
        "td",
        "num",
        b.crew_charges.length
          ? b.crew_charges.map((c) => `${c.crew_id}: ${fmtInt(c.charged)}`).join("；")
          : "-"
      ),
      el("td", "num", fmtPct(b.padding_ratio)),
      el("td", "num", fmtInt(b.distinct_jobs)),
      el("td", "num", fmtInt(b.tasks.length)),
      el("td", "num", fmtInt(b.discarded_chunks)),
      el("td", "num", `${b.completed_jobs.length} / ${b.cancelled_jobs.length}`),
      el("td", "num", b.duration_ms != null ? `${b.duration_ms.toFixed(1)} ms` : "-")
    );
    tbody.append(tr);
  }
}

function renderCrews() {
  const tbody = $("#crew-body");
  const table = $("#crew-table");
  const empty = $("#crews-empty");
  tbody.replaceChildren();
  if (!state.crews.length) {
    empty.hidden = false;
    table.hidden = true;
    return;
  }
  empty.hidden = true;
  table.hidden = false;

  for (const crew of state.crews) {
    const tr = el("tr");
    const action = el("button", "ghost", "补额");
    const input = el("input");
    input.type = "number";
    input.min = "1";
    input.step = "1";
    input.value = String(Number($("#topup-input").value) || 256);
    input.className = "mini-input";
    action.addEventListener("click", () => {
      $("#topup-input").value = input.value;
      $('#crew-query').value = crew.crew_id;
      topUpCrew(crew.crew_id);
    });
    const cell = el("td", "num");
    cell.append(input, action);
    tr.append(
      el("td", "mono", crew.crew_id),
      el("td", "num", fmtInt(crew.balance)),
      el("td", "num", fmtInt(crew.debited)),
      cell
    );
    tbody.append(tr);
  }
}

function renderStats() {
  const s = state.stats;
  const c = state.config;
  $("#stats-line").textContent =
    `批次 ${fmtInt(s.batches_total)}（含共用 ${fmtInt(s.batches_shared)}） · ` +
    `补齐位置合计 ${fmtInt(s.padded_positions_total)} · 有效 token 合计 ${fmtInt(s.valid_tokens_total)} · ` +
    `扣额合计 ${fmtInt(s.charged_positions_total)} · 阻塞工单 ${fmtInt(s.jobs_blocked)} · ` +
    `丢弃分片 ${fmtInt(s.discarded_chunks_total)}`;

  const cEl = $("#config-line");
  if (cEl) {
    cEl.textContent =
      `上限 ${fmtInt(c.batch_token_limit)} 位置/批 · 分片 ${fmtInt(c.chunk_tokens)} token · ` +
      `最大批量 ${fmtInt(c.max_batch_size)} · 每篇在途分片上限 ${fmtInt(c.chunk_window)} · ` +
      `维度 ${fmtInt(c.embedding_dim)} · 词表 ${fmtInt(c.vocab_size)} + OOV ${fmtInt(c.oov_buckets)} · ` +
      `延时 ${fmtInt(c.delay_ms)} ms`;
  }
  if (c && c.delay_ms != null && document.activeElement !== $("#delay-input")) {
    $("#delay-input").value = c.delay_ms;
  }
}

async function selectJob(id) {
  state.selectedJobId = id;
  renderJobs();
  const panel = $("#detail-panel");
  panel.hidden = false;
  $("#detail-id").textContent = id;
  const body = $("#detail-body");
  body.replaceChildren(el("div", "empty", "加载中…"));
  try {
    const job = await api(`/api/jobs/${id}`);
    renderDetail(job, body);
  } catch (err) {
    body.replaceChildren(el("div", "empty", `加载失败：${err.message}`));
  }
}

function renderDetail(job, body) {
  body.replaceChildren();

  const info = el("div", "detail-section");
  info.append(el("h3", "", "状态"));
  const dl = el("dl", "kv");
  const pairs = [
    ["状态", job.status],
    ["班组号", job.crew_id || "（未填，不计额）"],
    ["已扣位置", fmtInt(job.charged_positions)],
    ["有效 token", fmtInt(job.token_count)],
    ["分片", `${fmtInt(job.done_chunks)} / ${fmtInt(job.chunk_count)}`],
    ["提交时间", fmtTime(job.created_at)],
    ["完成时间", fmtTime(job.completed_at)],
    ["取消时间", fmtTime(job.cancelled_at)],
    ["阻塞时间", fmtTime(job.blocked_at)],
    ["向量维度", fmtInt(job.vector_dim)],
  ];
  if (typeof job.raw_norm === "number") pairs.push(["均值原始范数", job.raw_norm.toFixed(6)]);
  if (typeof job.vector_norm === "number") pairs.push(["交付向量范数", job.vector_norm.toFixed(6)]);
  for (const [k, v] of pairs) {
    dl.append(el("dt", "", k), el("dd", "", String(v)));
  }
  info.append(dl);
  body.append(info);

  const text = el("div", "detail-section");
  text.append(el("h3", "", "正文"));
  const ta = el("textarea");
  ta.value = job.text || "";
  ta.readOnly = true;
  ta.rows = 6;
  text.append(ta);
  body.append(text);

  const vec = el("div", "detail-section");
  vec.append(el("h3", "", "向量"));
  if (job.vector) {
    const box = el("div", "vector-box", "[" + job.vector.map((v) => v.toFixed(6)).join(", ") + "]");
    vec.append(box);
  } else if (job.status === "cancelled") {
    vec.append(el("div", "empty", "该工单已取消，未交付向量（未完成分片不计入）。"));
  } else if (job.status === "completed") {
    vec.append(el("div", "empty", "向量不可用。"));
  } else {
    vec.append(el("div", "empty", "向量仅在全部 " + job.chunk_count + " 个分片收齐后交付。"));
  }
  body.append(vec);
}

// ------------------------------------------------------------------ polling

async function refresh() {
  if (state.polling) return;
  state.polling = true;
  try {
    const snap = await api("/api/jobs");
    state.jobs = snap.jobs;
    state.batches = snap.batches;
    state.stats = snap.stats;
    state.config = snap.config;
    state.crews = snap.crews || [];
    renderJobs();
    renderBatches();
    renderStats();
    renderCrews();
    if (state.selectedJobId && !$("#detail-panel").hidden) {
      try {
        const job = await api(`/api/jobs/${state.selectedJobId}`);
        renderDetail(job, $("#detail-body"));
      } catch (_) {
        /* job may have been pruned; keep the panel as-is */
      }
    }
  } catch (err) {
    setMsg("#submit-msg", `刷新失败：${err.message}`, "error");
  } finally {
    state.polling = false;
  }
}

$("#detail-close").addEventListener("click", () => {
  $("#detail-panel").hidden = true;
  state.selectedJobId = null;
  renderJobs();
});

refresh();
state.timer = setInterval(refresh, 600);
