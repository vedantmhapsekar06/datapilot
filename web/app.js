"use strict";

// DataPilot front end: upload, ask, render verified answers with their execution trace.
// All user/model text is inserted with textContent, never innerHTML.

const state = { sessionId: null, profile: null, busy: false };

const $ = (id) => document.getElementById(id);
const els = {
  health: $("health"),
  dropzone: $("dropzone"),
  fileInput: $("file-input"),
  uploadStatus: $("upload-status"),
  profilePanel: $("profile-panel"),
  profileSummary: $("profile-summary"),
  profileBody: $("profile-body"),
  messages: $("messages"),
  emptyState: $("empty-state"),
  suggestions: $("suggestions"),
  form: $("ask-form"),
  question: $("question"),
  askButton: $("ask-button"),
  tplAnswer: $("tpl-answer"),
};

const BADGES = {
  verified: "Verified",
  repaired: "Repaired",
  could_not_verify: "Could not verify",
  needs_clarification: "Needs clarification",
  unanswerable: "Not answerable from this data",
  error: "Error",
  unverified: "Unverified",
};

// ---------- helpers ----------

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function formatNumber(value) {
  if (typeof value !== "number") return value == null ? "—" : String(value);
  if (Number.isInteger(value)) return value.toLocaleString();
  return Number(value.toPrecision(6)).toLocaleString(undefined, { maximumFractionDigits: 6 });
}

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the DataPilot server. Is it running?");
  }
  let body = null;
  try {
    body = await response.json();
  } catch {
    /* non-JSON error body */
  }
  if (!response.ok) {
    let detail = body && body.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return body;
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function setBusy(busy) {
  state.busy = busy;
  const ready = Boolean(state.sessionId) && !busy;
  els.question.disabled = !state.sessionId || busy;
  els.askButton.disabled = !ready;
  els.askButton.textContent = busy ? "Working…" : "Ask";
}

// ---------- health ----------

async function checkHealth() {
  try {
    const h = await api("/api/health");
    const llmReady = h.llm_key_configured || h.ollama_enabled || h.llm_primary === "ollama";
    els.health.textContent = llmReady ? `v${h.version} · LLM ready` : "No LLM configured";
    els.health.className = `health ${llmReady ? "ok" : "warn"}`;
    if (!llmReady) {
      els.health.title = "Set GROQ_API_KEY in .env or enable Ollama in config.yaml, then restart.";
    }
  } catch {
    els.health.textContent = "server offline";
    els.health.className = "health warn";
  }
}

// ---------- upload + profile ----------

async function uploadFile(file) {
  if (!file) return;
  els.uploadStatus.className = "status";
  els.uploadStatus.textContent = `Uploading ${file.name}…`;
  const form = new FormData();
  form.append("file", file);
  try {
    const session = await api("/api/sessions", { method: "POST", body: form });
    state.sessionId = session.session_id;
    state.profile = session.profile;
    els.uploadStatus.className = "status ok";
    els.uploadStatus.textContent = `Loaded ${session.file_name}.`;
    renderProfile(session.profile);
    renderSuggestions(session.profile);
    els.question.placeholder = `Ask about ${session.file_name}…`;
    setBusy(false);
    els.question.focus();
  } catch (err) {
    els.uploadStatus.className = "status error";
    els.uploadStatus.textContent = err.message;
  }
}

function renderProfile(profile) {
  els.profilePanel.classList.remove("hidden");
  els.profileSummary.replaceChildren(
    el("b", { text: profile.file_name }),
    ` · ${profile.n_rows.toLocaleString()} rows · ${profile.n_cols} columns`,
    profile.omitted_columns ? ` (${profile.omitted_columns} not profiled)` : "",
  );
  const rows = profile.columns.map((col) => {
    let detail = "";
    if (col.min != null && col.max != null) {
      detail = `${formatNumber(col.min)} – ${formatNumber(col.max)}`;
      if (col.mean != null) detail += ` (mean ${formatNumber(col.mean)})`;
    } else if (col.top_values && col.top_values.length) {
      detail = col.top_values.slice(0, 3).map((t) => `${t.value} (${t.count})`).join(", ");
    }
    return el(
      "tr",
      {},
      el("td", { text: col.name }),
      el("td", {}, el("span", { class: "kind", text: col.kind })),
      el("td", { text: col.null_count.toLocaleString() }),
      el("td", { text: col.unique_count.toLocaleString() }),
      el("td", { text: detail }),
    );
  });
  els.profileBody.replaceChildren(...rows);
}

function renderSuggestions(profile) {
  const numeric = profile.columns.filter((c) => c.kind === "numeric" && c.unique_count > 10);
  const categorical = profile.columns.filter((c) => c.kind === "categorical" && c.unique_count <= 20);
  const ideas = [`How many rows are in the data?`];
  if (numeric[0]) ideas.push(`What is the average ${numeric[0].name}?`);
  if (numeric[0] && categorical[0]) {
    ideas.push(`Average ${numeric[0].name} by ${categorical[0].name}`);
    ideas.push(`Plot the average ${numeric[0].name} by ${categorical[0].name} as a bar chart`);
  }
  if (categorical[0]) ideas.push(`What is the most common ${categorical[0].name}?`);
  els.suggestions.replaceChildren(
    ...ideas.slice(0, 4).map((text) => {
      const chip = el("button", { type: "button", class: "chip", text });
      chip.addEventListener("click", () => {
        els.question.value = text;
        els.question.focus();
      });
      return chip;
    }),
  );
}

// ---------- asking ----------

async function ask(question) {
  els.emptyState?.remove();
  els.messages.append(el("div", { class: "bubble", text: question }));
  const pending = el(
    "div",
    { class: "card thinking" },
    el("span", { class: "spinner" }),
    el("span", { text: "Planning, writing code, running and verifying… this can take 10–60 s." }),
  );
  els.messages.append(pending);
  scrollToBottom();
  setBusy(true);
  try {
    const response = await api(`/api/sessions/${state.sessionId}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    pending.replaceWith(renderAnswer(response));
  } catch (err) {
    const card = el("article", { class: "card answer" });
    card.append(
      el("div", { class: "card-head" }, el("span", { class: "badge error", text: "Error" })),
      el("p", { class: "answer-text", text: err.message }),
    );
    pending.replaceWith(card);
  } finally {
    setBusy(false);
    scrollToBottom();
    els.question.focus();
  }
}

function badgeFor(response) {
  if (response.verdict) return response.verdict.status;
  if (response.status === "answered") return "unverified";
  return response.status;
}

function renderAnswer(response) {
  const card = els.tplAnswer.content.firstElementChild.cloneNode(true);
  const badgeKey = badgeFor(response);
  const badge = card.querySelector(".badge");
  badge.textContent = BADGES[badgeKey] || badgeKey;
  badge.classList.add(badgeKey);

  const trace = response.trace || {};
  const metaBits = [];
  if (trace.latency_ms != null) metaBits.push(`${(trace.latency_ms / 1000).toFixed(1)} s`);
  if (trace.llm_calls != null) metaBits.push(`${trace.llm_calls} LLM call${trace.llm_calls === 1 ? "" : "s"}`);
  if (trace.cache_hits) metaBits.push(`${trace.cache_hits} cached`);
  if (response.verdict) metaBits.push(`${response.verdict.attempts_used} attempt(s)`);
  card.querySelector(".meta").textContent = metaBits.join(" · ");

  let text;
  switch (response.status) {
    case "answered":
      text = response.answer;
      break;
    case "needs_clarification":
      text = response.clarifying_question;
      break;
    default:
      text = response.message;
  }
  card.querySelector(".answer-text").textContent = text || "";

  const charts = card.querySelector(".charts");
  for (const url of response.chart_urls || []) {
    charts.append(el("img", { src: url, alt: `Chart for: ${response.question}`, loading: "lazy" }));
  }
  if (response.status === "answered") {
    card.querySelector(".result").append(renderResult(response.result_kind, response.result));
  }
  renderTrace(card.querySelector(".trace-body"), response);
  return card;
}

function renderResult(kind, value) {
  const wrap = document.createDocumentFragment();
  if (kind === "dataframe" && value && Array.isArray(value.data)) {
    if (value.n_rows === 1 && value.columns.length === 1) return wrap; // already in the answer
    const head = el("tr", {}, ...value.columns.map((c) => el("th", { text: c })));
    const body = value.data.map((row) =>
      el(
        "tr",
        {},
        ...row.map((cell) =>
          el("td", { class: typeof cell === "number" ? "num" : "", text: formatNumber(cell) }),
        ),
      ),
    );
    const table = el("table", {}, el("thead", {}, head), el("tbody", {}, ...body));
    wrap.append(el("div", { class: "table-scroll" }, table));
    if (value.n_rows > value.data.length) {
      wrap.append(el("p", { class: "note", text: `Showing ${value.data.length} of ${value.n_rows} rows.` }));
    }
  } else if (kind === "dict" && value) {
    const rows = Object.entries(value).map(([k, v]) =>
      el("tr", {}, el("th", { text: k }), el("td", { text: typeof v === "object" ? JSON.stringify(v) : formatNumber(v) })),
    );
    wrap.append(el("table", {}, el("tbody", {}, ...rows)));
  } else if (kind === "list" && Array.isArray(value) && value.length > 1) {
    wrap.append(el("p", { class: "note", text: value.map(formatNumber).join(", ") }));
  }
  return wrap;
}

function renderChecks(checks) {
  const list = el("ul", { class: "checks" });
  for (const check of checks || []) {
    list.append(
      el(
        "li",
        { class: check.passed ? "pass" : "fail" },
        el("span", { class: "name", text: check.name }),
        check.message ? ` — ${check.message}` : "",
      ),
    );
  }
  return list;
}

function renderTrace(container, response) {
  const trace = response.trace;
  if (!trace) {
    container.textContent = "No trace recorded.";
    return;
  }
  const kv = el("dl", { class: "kv" });
  const add = (k, v) => kv.append(el("dt", { text: k }), el("dd", { text: v }));
  add("Run", trace.run_id);
  add("Status", trace.status || "—");
  add("Latency", `${trace.latency_ms} ms`);
  add("LLM calls", `${trace.llm_calls} (+${trace.cache_hits} from cache)`);
  const timings = Object.entries(trace.timings_ms || {}).map(([k, v]) => `${k} ${v} ms`).join(" · ");
  if (timings) add("Timings", timings);
  container.append(el("section", {}, el("h4", { text: "Summary" }), kv));

  if (trace.plan) {
    const plan = trace.plan;
    const planBox = el("section", {}, el("h4", { text: "Plan" }));
    planBox.append(el("p", { text: plan.intent }));
    if (plan.columns_needed?.length) planBox.append(el("p", { text: `Columns: ${plan.columns_needed.join(", ")}` }));
    if (plan.steps?.length) planBox.append(el("ol", {}, ...plan.steps.map((s) => el("li", { text: s }))));
    planBox.append(el("p", { class: "meta", text: `Expected answer type: ${plan.expected_answer_type}` }));
    container.append(planBox);
  }

  if (trace.attempts?.length) {
    const box = el("section", {}, el("h4", { text: "Code attempts" }));
    for (const attempt of trace.attempts) {
      const exec = attempt.execution || {};
      const head = el(
        "div",
        { class: "attempt-head" },
        `Attempt ${attempt.attempt}`,
        el("span", { class: `role ${attempt.role}`, text: attempt.role === "cross_check" ? "cross-check" : "primary" }),
        el("span", { class: "meta", text: exec.duration_ms != null ? `${exec.duration_ms} ms` : "" }),
      );
      const item = el("div", { class: "attempt" }, head);
      if (attempt.feedback) {
        item.append(el("p", { class: "meta", text: "Repair prompted by:" }), el("pre", { class: "err", text: attempt.feedback }));
      }
      item.append(el("pre", {}, el("code", { text: attempt.code })));
      if (exec.error) item.append(el("pre", { class: "err", text: exec.error }));
      if (exec.stdout) item.append(el("p", { class: "meta", text: "stdout:" }), el("pre", { text: exec.stdout }));
      item.append(renderChecks(attempt.checks));
      box.append(item);
    }
    container.append(box);
  }

  if (response.verdict) {
    const v = response.verdict;
    const box = el("section", {}, el("h4", { text: "Verdict" }));
    box.append(el("p", { text: `${BADGES[v.status] || v.status} after ${v.attempts_used} attempt(s)` }));
    if (v.reason) box.append(el("pre", { class: "err", text: v.reason }));
    container.append(box);
  }
}

// ---------- wiring ----------

els.fileInput.addEventListener("change", () => uploadFile(els.fileInput.files[0]));

["dragenter", "dragover"].forEach((type) =>
  els.dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("drag");
  }),
);
["dragleave", "drop"].forEach((type) =>
  els.dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("drag");
  }),
);
els.dropzone.addEventListener("drop", (e) => uploadFile(e.dataTransfer.files[0]));

els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  const question = els.question.value.trim();
  if (!question || state.busy || !state.sessionId) return;
  els.question.value = "";
  els.question.style.height = "auto";
  ask(question);
});

els.question.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    els.form.requestSubmit();
  }
});

els.question.addEventListener("input", () => {
  els.question.style.height = "auto";
  els.question.style.height = `${Math.min(els.question.scrollHeight, 160)}px`;
});

checkHealth();
