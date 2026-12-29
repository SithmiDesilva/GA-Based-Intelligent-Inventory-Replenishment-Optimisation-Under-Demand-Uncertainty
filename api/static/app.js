/* Store replenishment dashboard: plain JS on top of the JSON API.
   Endpoints used: GET /health, GET /series, POST /order, POST /optimise,
   POST /simulate, GET /results/summary. Nothing here computes model
   results; it only formats what the API returns. */
"use strict";

// ------------------------------------------------------------ labels
const STORE_LABEL = { CA_1: "California (CA_1)", TX_1: "Texas (TX_1)", WI_1: "Wisconsin (WI_1)" };
const STORE_SHORT = { CA_1: "California", TX_1: "Texas", WI_1: "Wisconsin" };
const VARIANT_LABEL = {
  dept: "department settings", item: "item settings", store: "store settings",
  series: "item-and-store settings", dept_seeded: "department settings, seeded",
  "series_lam0.5": "item-and-store settings, light pull", series_lam2: "item-and-store settings, strong pull",
};
const SETTING_LABEL = { main: "Normal costs", store_delivery: "Fee per store delivery", "budget1.2": "Tight budget" };
const PART_LABEL = { fixed: "Ordering", holding: "Storage", stockout: "Lost sales", spoilage: "Waste" };
const PART_VAR = { fixed: "--c-order", holding: "--c-store", stockout: "--c-lost", spoilage: "--c-waste" };
const PLAN_LABEL = { ga: "GA (department settings)", tuned: "Tuned rule", basic: "Basic rule" };

function methodLabel(m) {
  if (m === "rule_z_fixed") return "Basic rule";
  if (m === "tuned_shared") return "Tuned rule";
  if (m === "hill") return "Hill climber";
  if (m === "spsa") return "SPSA";
  if (m === "powell") return "Powell";
  if (m.startsWith("ga:") || m.startsWith("ga_")) return `GA (${VARIANT_LABEL[m.slice(3)] || m.slice(3)})`;
  return m;
}
// short labels for chart axes on narrow screens (tables keep the full names)
const NARROW = window.matchMedia("(max-width: 559px)");
const SHORT_VARIANT = { dept: "dept.", item: "item", store: "store", series: "item+store" };
function chartLabel(m) {
  if (NARROW.matches && (m.startsWith("ga:") || m.startsWith("ga_"))) return `GA (${SHORT_VARIANT[m.slice(3)] || m.slice(3)})`;
  return methodLabel(m);
}
const deptLabel = (d) => d.replace(/^FOODS_(\d)$/, "Food group $1");

// ------------------------------------------------------------ formatting
const nf1 = new Intl.NumberFormat("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const money = (v) => (v < 0 ? "−$" : "$") + nf1.format(Math.abs(v));
const pct = (v) => nf1.format(Math.abs(v)) + "%";
const signedPct = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + nf1.format(Math.abs(v)) + "%";
const whole = (v) => nf0.format(Math.round(v));
const one = (v) => nf1.format(v);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
function dayLabel(iso, opts = { weekday: "short", day: "numeric", month: "short", year: "numeric" }) {
  return new Date(iso + "T00:00:00Z").toLocaleDateString("en-GB", { ...opts, timeZone: "UTC" });
}
function addDays(iso, n) {
  const d = new Date(iso + "T00:00:00Z"); d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}
const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------ API
class FriendlyError extends Error {}
async function api(path, body) {
  let res;
  try {
    res = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch (e) {
    throw new FriendlyError("We couldn't reach the planning service. Check that it is running "
      + "(uvicorn api.main:app) and try again.");
  }
  let data = null;
  try { data = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok) {
    let msg = data && data.detail;
    if (Array.isArray(msg)) msg = msg.map((d) => String(d.msg || d).replace(/^Value error, /, "")).join("; ");
    if (res.status === 503) throw new FriendlyError("The results have not been generated yet. "
      + (msg ? msg : "Please run the experiments first."));
    if (res.status >= 500) throw new FriendlyError("Something went wrong on the server. Please try again in a moment.");
    throw new FriendlyError(msg ? `That didn't work: ${msg}` : "That request wasn't accepted. Please check your inputs.");
  }
  return data;
}
function showError(id, err) {
  const el = $(id);
  if (!err) { el.hidden = true; el.textContent = ""; return; }
  el.textContent = err instanceof FriendlyError ? err.message
    : "Something unexpected went wrong. Please reload the page and try again.";
  el.hidden = false;
  if (!(err instanceof FriendlyError)) console.error(err);
}

// shared data, loaded once
const cache = new Map();
function once(key, fn) { if (!cache.has(key)) cache.set(key, fn().catch((e) => { cache.delete(key); throw e; })); return cache.get(key); }
const getHealth = () => once("health", () => api("/health"));
const getSeries = () => once("series", () => api("/series"));
const getSummary = () => once("summary", () => api("/results/summary"));
const openingStock = (week) => once(`open:${week}`, () =>
  api("/optimise", { window_start: week, method: "baseline" }).then((r) => {
    const m = {}; r.series.forEach((s) => { m[`${s.item_id}|${s.store_id}`] = s.on_hand; }); return m;
  }));

// ------------------------------------------------------------ chart theme
const css = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
const charts = {};
const redraw = {};
function chartsAvailable(boxCanvasId, tableDetailsParent) {
  if (typeof Chart !== "undefined") return true;
  const canvas = $(boxCanvasId);
  if (canvas && !canvas.dataset.offline) {
    canvas.dataset.offline = "1";
    const p = document.createElement("p");
    p.className = "loading";
    p.textContent = "Charts need an internet connection (Chart.js is loaded from cdn.jsdelivr.net). The table below has the same numbers.";
    canvas.parentElement.replaceWith(p);
    const det = p.parentElement.querySelector("details.table-view"); if (det) det.open = true;
  }
  return false;
}
function baseOptions() {
  const ink2 = css("--ink-2"), hair = css("--hair"), axis = css("--axis");
  return {
    responsive: true, maintainAspectRatio: false,
    animation: { duration: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 250 },
    transitions: { resize: { animation: { duration: 0 } } },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: css("--surface"), titleColor: css("--ink"), bodyColor: css("--ink"),
        borderColor: hair, borderWidth: 1, padding: 10, cornerRadius: 8, displayColors: true,
        boxPadding: 4, usePointStyle: true,
      },
    },
    scales: {
      x: { grid: { color: hair, drawTicks: false }, border: { color: axis }, ticks: { color: ink2, padding: 6 } },
      y: { grid: { color: hair, drawTicks: false }, border: { color: axis }, ticks: { color: ink2, padding: 6 } },
    },
  };
}
// value at the bar end (one number per bar), in the secondary text colour
const valueLabels = {
  id: "valueLabels",
  afterDatasetsDraw(chart, _args, opts) {
    if (!opts || !opts.format) return;
    const { ctx } = chart;
    ctx.save();
    ctx.font = `500 12px ${css("font-family") || "system-ui"}`;
    ctx.fillStyle = css("--ink-2");
    ctx.textBaseline = "middle";
    chart.data.datasets.forEach((ds, i) => {
      chart.getDatasetMeta(i).data.forEach((bar, j) => {
        const v = ds.data[j]; if (v == null) return;
        const neg = v < 0;
        ctx.textAlign = neg ? "right" : "left";
        ctx.fillText(opts.format(v), bar.x + (neg ? -6 : 6), bar.y);
      });
    });
    ctx.restore();
  },
};
function makeChart(id, config) {
  if (charts[id]) charts[id].destroy();
  if (typeof Chart !== "undefined") {
    Chart.defaults.font.family = '"Inter", system-ui, -apple-system, "Segoe UI", sans-serif';
    Chart.defaults.font.size = 12;
  }
  charts[id] = new Chart($(id), { plugins: [valueLabels], ...config });
  return charts[id];
}
function table(headers, rows, numCols = []) {
  const th = headers.map((h, i) => `<th${numCols.includes(i) ? ' class="num"' : ""}>${esc(h)}</th>`).join("");
  const tr = rows.map((r) => "<tr>" + r.map((c, i) => `<td${numCols.includes(i) ? ' class="num"' : ""}>${esc(c)}</td>`).join("") + "</tr>").join("");
  return `<table><thead><tr>${th}</tr></thead><tbody>${tr}</tbody></table>`;
}
function legend(id, items) {
  $(id).innerHTML = items.map((it) =>
    `<li><span class="key ${it.shape || ""}" style="${it.color ? `background:${it.color}` : ""}"></span>${esc(it.label)}</li>`).join("");
}
function seg(containerId, options, current, onPick) {
  const el = $(containerId);
  el.innerHTML = options.map(([v, l]) =>
    `<button type="button" data-v="${esc(v)}" aria-pressed="${v === current}">${esc(l)}</button>`).join("");
  el.onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    el.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    onPick(b.dataset.v);
  };
}

// ------------------------------------------------------------ tabs
const TABS = ["order", "plan", "results"];
const loaded = {};
function selectTab(name, focus = false) {
  if (!TABS.includes(name)) name = "order";
  TABS.forEach((t) => {
    const tab = $(`tab-${t}`), on = t === name;
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
    $(`panel-${t}`).hidden = !on;
    if (on && focus) tab.focus();
  });
  if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
  if (!loaded[name]) { loaded[name] = true; ({ order: initOrder, plan: initPlan, results: initResults })[name](); }
  Object.keys(charts).forEach((k) => charts[k] && charts[k].resize());
}
function initTabs() {
  document.querySelector("nav.tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-tab]"); if (b) selectTab(b.dataset.tab);
  });
  document.querySelector("nav.tabs").addEventListener("keydown", (e) => {
    const i = TABS.indexOf(document.activeElement.dataset.tab);
    if (i < 0) return;
    if (e.key === "ArrowRight") selectTab(TABS[(i + 1) % TABS.length], true);
    if (e.key === "ArrowLeft") selectTab(TABS[(i + TABS.length - 1) % TABS.length], true);
  });
  window.addEventListener("hashchange", () => selectTab(location.hash.slice(1)));
  selectTab(location.hash.slice(1) || "order");
}

// ============================================================ 1. Today's order
const order = { rows: [] };
async function initOrder() {
  try {
    const [health, series] = await Promise.all([getHealth(), getSeries()]);
    order.series = series;
    order.weeks = health.windows;
    $("order-store").innerHTML = Object.keys(STORE_LABEL).map((s) => `<option value="${s}">${esc(STORE_LABEL[s])}</option>`).join("");
    $("order-date").innerHTML = order.weeks.map((w, k) =>
      `<optgroup label="Week ${k + 1}">` + [...Array(7).keys()].map((d) => {
        const iso = addDays(w, d);
        return `<option value="${iso}" data-week="${w}">${esc(dayLabel(iso))}</option>`;
      }).join("") + "</optgroup>").join("");
    $("order-store").onchange = () => prefillOrder();
    $("order-date").onchange = () => prefillOrder();
    $("order-go").onclick = () => runOrder();
    await prefillOrder();
    await runOrder();
  } catch (e) { showError("order-error", e); }
}
function orderWeek() { return $("order-date").selectedOptions[0].dataset.week; }
async function prefillOrder() {
  showError("order-error", null);
  $("order-result").hidden = true;
  const store = $("order-store").value;
  try {
    const stock = await openingStock(orderWeek());
    order.rows = order.series.filter((s) => s.store_id === store);
    $("order-rows").innerHTML = order.rows.map((s, i) => `
      <tr data-i="${i}">
        <td><span>${esc(s.item_id)}</span><span class="flag" hidden>⚠ Out of stock</span></td>
        <td>${esc(deptLabel(s.dept_id))}</td>
        <td class="num">${s.shelf_life_days} days</td>
        <td class="num"><input type="number" min="0" step="1" inputmode="numeric"
            aria-label="Units on hand for ${esc(s.item_id)}" value="${whole(stock[`${s.item_id}|${store}`] ?? 0)}"></td>
        <td class="num cases muted">–</td><td class="num units muted">–</td>
      </tr>`).join("");
    $("order-rows").querySelectorAll("input").forEach((inp) => {
      inp.addEventListener("input", () => { markZero(inp); clearOrderResult(); });
      markZero(inp);
    });
  } catch (e) { showError("order-error", e); }
}
function markZero(inp) {
  const tr = inp.closest("tr");
  const zero = inp.value !== "" && Number(inp.value) === 0;
  tr.classList.toggle("zero", zero);
  tr.querySelector(".flag").hidden = !zero;
}
function clearOrderResult() {
  $("order-result").hidden = true;
  $("order-rows").querySelectorAll(".cases, .units").forEach((td) => { td.textContent = "–"; td.classList.add("muted"); });
}
async function runOrder() {
  showError("order-error", null);
  const store = $("order-store").value, date = $("order-date").value;
  const on_hand = {}; let bad = 0;
  $("order-rows").querySelectorAll("tr[data-i]").forEach((tr) => {
    const inp = tr.querySelector("input"), v = inp.value.trim(), n = Number(v);
    const ok = v !== "" && Number.isFinite(n) && n >= 0;
    inp.setAttribute("aria-invalid", String(!ok));
    if (!ok) bad += 1; else on_hand[order.rows[tr.dataset.i].item_id] = n;
  });
  if (bad) {
    showError("order-error", new FriendlyError(`Please enter a stock count of 0 or more for every item (${bad} to fix).`));
    return;
  }
  const btn = $("order-go"); btn.disabled = true; btn.textContent = "Working out the order…";
  try {
    const r = await api("/order", { store_id: store, date, on_hand });
    const byItem = Object.fromEntries(r.orders.map((o) => [o.item_id, o]));
    $("order-rows").querySelectorAll("tr[data-i]").forEach((tr) => {
      const o = byItem[order.rows[tr.dataset.i].item_id];
      const c = tr.querySelector(".cases"), u = tr.querySelector(".units");
      c.textContent = whole(o.order_cases); u.textContent = whole(o.order_units);
      c.classList.toggle("muted", o.order_cases === 0); u.classList.toggle("muted", o.order_cases === 0);
    });
    const units = r.orders.reduce((a, o) => a + o.order_units, 0);
    $("order-summary").textContent = `Order ${whole(r.total_cases)} case${r.total_cases === 1 ? "" : "s"} `
      + `(${whole(units)} units) today for ${STORE_SHORT[store]}.`;
    const zeros = Object.values(on_hand).filter((v) => v === 0).length;
    $("order-detail").textContent = `${dayLabel(date, { weekday: "long", day: "numeric", month: "long", year: "numeric" })}. `
      + `Estimated purchase cost ${money(r.spend)} of the ${money(r.daily_budget)} daily budget. `
      + (zeros ? `${zeros} item${zeros === 1 ? " is" : "s are"} out of stock (highlighted).` : "No items are out of stock.");
    $("order-result").hidden = false;
  } catch (e) { showError("order-error", e); }
  finally { btn.disabled = false; btn.textContent = "Get today's order"; }
}

// ============================================================ 2. Plan a week
const plan = { method: "ga" };
async function initPlan() {
  try {
    const [health, series] = await Promise.all([getHealth(), getSeries()]);
    plan.series = series;
    $("plan-week").innerHTML = health.windows.map((w, k) =>
      `<option value="${w}" data-k="${k + 1}">Week ${k + 1} · ${esc(dayLabel(w, { day: "numeric", month: "short" }))} – `
      + `${esc(dayLabel(addDays(w, 6), { day: "numeric", month: "short", year: "numeric" }))}</option>`).join("");
    $("plan-store").innerHTML = Object.keys(STORE_LABEL).map((s) => `<option value="${s}">${esc(STORE_LABEL[s])}</option>`).join("");
    $("plan-week").onchange = () => loadPlan();
    $("plan-store").onchange = () => renderPolicy();
    $("plan-method").onclick = (e) => {
      const b = e.target.closest("button"); if (!b) return;
      $("plan-method").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      plan.method = b.dataset.method; loadPlan();
    };
    await loadPlan();
  } catch (e) { showError("plan-error", e); }
}
function normaliseOptimise(r) {
  return { mean: r.expected_cost.mean, p5: r.expected_cost.p5, p95: r.expected_cost.p95,
    breakdown: r.cost_breakdown, fill: r.fill_rate,
    params: r.series.map((s) => ({ item_id: s.item_id, store_id: s.store_id, z: s.z, cover: s.cover_days })) };
}
const OPTIMISE_BODY = {
  ga: { method: "policy_ga", gene_sharing: "dept" },
  tuned: { method: "tuned_shared" },   // saved per-week (z, cover), results/tuned_shared_params.csv
  basic: { method: "baseline" },
};
function policyFor(week, method) {
  return once(`plan:${week}:${method}`, async () =>
    normaliseOptimise(await api("/optimise", { window_start: week, ...OPTIMISE_BODY[method] })));
}
// the same policy (its exact z and cover per item) run on the week's real demand
function realFor(week, method) {
  return once(`real:${week}:${method}`, async () => {
    const pol = await policyFor(week, method);
    const z = {}, cover = {};
    pol.params.forEach((p) => { const k = `${p.item_id}|${p.store_id}`; z[k] = p.z; cover[k] = p.cover; });
    const r = await api("/simulate", { window_start: week, params: { z, cover } });
    return r.actual_demand;
  });
}
async function loadPlan() {
  showError("plan-error", null);
  const week = $("plan-week").value, m = plan.method;
  $("plan-cards").classList.add("skeleton");
  try {
    const [sel, basic, selReal, basicReal] = await Promise.all([policyFor(week, m), policyFor(week, "basic"),
      realFor(week, m), realFor(week, "basic")]);
    plan.sel = sel; plan.basic = basic;
    $("plan-cost").textContent = money(sel.mean);
    $("plan-cost-range").textContent = `Usually between ${money(sel.p5)} and ${money(sel.p95)} (90% of simulated weeks)`;
    $("plan-fill").textContent = pct(100 * sel.fill);
    const save = 100 * (basic.mean - sel.mean) / basic.mean;
    const sv = $("plan-saving");
    if (m === "basic") {
      sv.textContent = "—"; sv.className = "value muted";
      $("plan-saving-sub").textContent = "This is the rule the others are compared with";
    } else {
      sv.textContent = Math.abs(save) < 0.05 ? "0.0%" : `${pct(save)} ${save > 0 ? "lower" : "higher"}`;
      sv.className = "value" + (save > 0 ? " good" : "");
      $("plan-saving-sub").textContent = save > 0 ? `${money(basic.mean - sel.mean)} cheaper than the basic rule`
        : `Costs ${money(sel.mean - basic.mean)} more than the basic rule this week`;
    }
    $("plan-real").textContent = money(selReal.cost_mean);
    const realSave = 100 * (basicReal.cost_mean - selReal.cost_mean) / basicReal.cost_mean;
    $("plan-real-sub").textContent = m === "basic"
      ? `The basic rule's cost on what customers actually bought`
      : Math.abs(realSave) < 0.05 ? "Same as the basic rule on real demand"
      : `${pct(realSave)} ${realSave > 0 ? "lower" : "higher"} than the basic rule on real demand (${money(basicReal.cost_mean)})`;    renderBreakdown();
    renderPolicy();
  } catch (e) { showError("plan-error", e); }
  finally { $("plan-cards").classList.remove("skeleton"); }
}
function renderBreakdown() {
  const m = plan.method, parts = Object.keys(PART_LABEL);
  const rows = [[PLAN_LABEL[m], plan.sel]];
  if (m !== "basic") rows.push(["Basic rule", plan.basic]);
  const b = plan.sel.breakdown, tot = parts.reduce((a, k) => a + b[k], 0);
  const sorted = parts.slice().sort((x, y) => b[y] - b[x]);
  $("plan-breakdown-takeaway").textContent = `${PART_LABEL[sorted[0]]} is the biggest part of the cost `
    + `(${pct(100 * b[sorted[0]] / tot)}), followed by ${PART_LABEL[sorted[1]].toLowerCase()} (${pct(100 * b[sorted[1]] / tot)}).`;
  legend("plan-breakdown-legend", parts.map((k) => ({ label: PART_LABEL[k], color: css(PART_VAR[k]) })));
  $("plan-breakdown-table").innerHTML = table(["Policy", ...parts.map((k) => PART_LABEL[k]), "Total"],
    rows.map(([l, r]) => [l, ...parts.map((k) => money(r.breakdown[k])), money(parts.reduce((a, k) => a + r.breakdown[k], 0))]),
    [1, 2, 3, 4, 5]);
  if (!chartsAvailable("plan-breakdown-chart")) return;
  const o = baseOptions();
  o.indexAxis = "y";
  o.scales.x.stacked = true; o.scales.y.stacked = true;
  o.scales.x.ticks.callback = (v) => "$" + v;
  o.scales.y.grid.display = false;
  o.plugins.tooltip.callbacks = { label: (c) => ` ${c.dataset.label}: ${money(c.raw)} (${pct(100 * c.raw / rows[c.dataIndex][1].mean)})` };
  makeChart("plan-breakdown-chart", {
    type: "bar",
    data: {
      labels: rows.map((r) => r[0]),
      datasets: parts.map((k) => ({
        label: PART_LABEL[k], data: rows.map((r) => r[1].breakdown[k]), backgroundColor: css(PART_VAR[k]),
        borderColor: css("--surface"), borderWidth: 2, borderSkipped: false, borderRadius: 4, maxBarThickness: 28,
      })),
    },
    options: o,
  });
  redraw["plan-breakdown-chart"] = renderBreakdown;
}
function renderPolicy() {
  if (!plan.sel) return;
  const store = $("plan-store").value;
  const info = Object.fromEntries(plan.series.map((s) => [`${s.item_id}|${s.store_id}`, s]));
  const rows = plan.sel.params.filter((p) => p.store_id === store).map((p) => {
    const s = info[`${p.item_id}|${p.store_id}`];
    return [p.item_id, deptLabel(s.dept_id), `${s.shelf_life_days} days`, one(p.z), `${one(p.cover)} days`];
  });
  $("plan-policy").innerHTML = table(["Item", "Department", "Shelf life", "Safety stock (z)", "Days of cover"], rows, [2, 3, 4]);
}

// ============================================================ 3. Results
const res = { week: "all", setting: "store_delivery" };
async function initResults() {
  try {
    const s = await getSummary();
    res.s = s;
    res.final = s.final_variant;
    renderHeadlines();
    seg("r1-week", [["all", "All 4 weeks"], ...s.weeks.map((w) => [String(w.week), `Week ${w.week}`])], res.week,
      (v) => { res.week = v; renderR1(); });
    seg("r3-setting", Object.entries(SETTING_LABEL), res.setting, (v) => { res.setting = v; renderR3(); });
    renderR1(); renderR2(); renderR3();
  } catch (e) { showError("results-error", e); }
}
function stat(comparison, setting = "main") {
  return res.s.headline_stats.find((r) => r.comparison === comparison && r.setting === setting);
}
function costWords(imp) { return `${pct(imp)} ${imp > 0 ? "lower" : "higher"}`; }
function rangeWords(lo, hi) {
  const w = (v) => `${pct(v)} ${v >= 0 ? "less" : "more"}`;
  return `from ${w(lo)} to ${w(hi)}`;
}
function renderHeadlines() {
  const f = `ga_${res.final}`, gl = methodLabel(`ga:${res.final}`);
  const a = stat(`${f} vs tuned_shared`), b = stat(`${f} vs rule_z_fixed`), c = stat("tuned_shared vs rule_z_fixed");
  const j = stat("ga_dept vs tuned_shared", "store_delivery");
  const cards = [];
  if (a) {
    const clear = a.ci95_low_pct > 0 || a.ci95_high_pct < 0;
    cards.push({ label: `${gl} vs tuned rule`, value: costWords(a.improvement_pct), good: a.improvement_pct > 0 && clear,
      text: `On the four real test weeks the GA's cost was ${costWords(a.improvement_pct)} than the tuned rule's. `
        + (clear ? "The difference is clear." : `That is within normal variation (likely range ${rangeWords(a.ci95_low_pct, a.ci95_high_pct)}), so neither is clearly better.`) });
  }
  if (b && c) {
    cards.push({ label: `${gl} vs basic rule`, value: costWords(b.improvement_pct), good: b.improvement_pct > 0 && b.ci95_low_pct > 0,
      text: `Both the GA and the tuned rule cost clearly less than the basic rule `
        + `(GA ${pct(b.improvement_pct)} less, tuned rule ${pct(c.improvement_pct)} less).` });
  }
  if (j) {
    // the stats test uses the GA run picked each week by planning cost; the chart below averages all runs
    const avg = res.s.joint_replenishment.find((r) => r.setting === "store_delivery" && r.method === "ga:dept");
    const w = String(j.window_totals_a_cheaper || "").split("/");
    const weeks = w.length === 2 ? (w[0] === w[1] ? `all ${w[1]} weeks` : `${w[0]} of ${w[1]} weeks`) : null;
    const sw = j.store_window_pairs ? `${whole(j.store_windows_a_cheaper)} of ${whole(j.store_window_pairs)} store-weeks` : null;
    const where = [weeks, sw].filter(Boolean).join(" and ");
    cards.push({ label: "GA with a fee per store delivery", value: costWords(j.improvement_pct), good: j.improvement_pct > 0 && j.ci95_low_pct > 0,
      sub: `${pct(j.improvement_pct)} for the run picked each week by planning cost`
        + (avg && avg.n_seeds > 1 ? `; ${pct(avg.actual_vs_tuned_shared_pct)} average of ${avg.n_seeds} runs` : ""),
      text: `${j.improvement_pct > 0 ? "Cheaper" : "Costlier"} than the tuned rule`
        + (where ? ` in ${where}` : "")
        + `; likely range ${signedPct(j.ci95_low_pct)} to ${signedPct(j.ci95_high_pct)}.` });
  }
  $("results-cards").innerHTML = cards.map((k) => `
    <div class="card stat"><div class="label">${esc(k.label)}</div>
      <div class="value${k.good ? " good" : ""}">${esc(k.value)}</div>
      ${k.sub ? `<div class="sub">${esc(k.sub)}</div>` : ""}
      <p class="takeaway">${esc(k.text)}</p></div>`).join("");
}
function renderR1() {
  const s = res.s, fin = `ga:${res.final}`;
  const order_ = ["rule_z_fixed", "tuned_shared", fin, "hill", "spsa", "powell"];
  const rows = order_.map((m) => s.actual_cost_by_window.find((r) => r.method === m)).filter(Boolean);
  const key = res.week === "all" ? "total" : `w${res.week}`;
  const vals = rows.map((r) => r[key]);
  const labels = rows.map((r) => methodLabel(r.method));
  const axisLabels = rows.map((r) => chartLabel(r.method));
  const lo = vals.indexOf(Math.min(...vals)), hi = vals.indexOf(Math.max(...vals));
  const g = rows.findIndex((r) => r.method === fin);
  const when = res.week === "all" ? "Over the four weeks" : `In week ${res.week}`;
  $("r1-takeaway").textContent = `${when}, ${labels[lo]} was cheapest (${money(vals[lo])}) and ${labels[hi].replace(/^Basic/, "the basic")} `
    + `cost the most (${money(vals[hi])}); the GA chosen in advance cost ${money(vals[g])}.`;
  $("r1-table").innerHTML = table(["Method", ...s.weeks.map((w) => `Week ${w.week}`), "All 4 weeks"],
    rows.map((r) => [methodLabel(r.method), ...s.weeks.map((w) => money(r[`w${w.week}`])), money(r.total)]), [1, 2, 3, 4, 5]);
  if (!chartsAvailable("r1-chart")) return;
  const o = baseOptions();
  o.indexAxis = "y";
  o.layout = { padding: { right: 64 } };
  o.scales.x.beginAtZero = true;
  o.scales.x.ticks.callback = (v) => "$" + v;
  o.scales.x.ticks.maxTicksLimit = NARROW.matches ? 4 : 10;
  o.scales.x.title = { display: true, text: "Cost on real demand ($)", color: css("--ink-2") };
  o.scales.y.grid.display = false;
  o.plugins.valueLabels = { format: money };
  o.plugins.tooltip.callbacks = { label: (c) => ` ${money(c.raw)}` };
  makeChart("r1-chart", {
    type: "bar",
    data: { labels: axisLabels, datasets: [{ label: "Cost", data: vals,
      backgroundColor: rows.map((r) => (r.method === fin ? css("--accent") : r.method === "tuned_shared" ? css("--other-2") : css("--other"))),
      borderRadius: 4, borderSkipped: "start", maxBarThickness: 24 }] },
    options: o,
  });
  redraw["r1-chart"] = renderR1;
}
function renderR2() {
  const s = res.s;
  const order_ = ["dept", "store", "item", "series"];
  const name = { dept: "Per department", store: "Per store", item: "Per item", series: "Per item and store" };
  const rows = order_.map((v) => s.genes_vs_cost.find((r) => r.variant === v)).filter(Boolean);
  const tuned = s.actual_cost_by_window.find((r) => r.method === "tuned_shared");
  const tunedWeek = tuned ? tuned.total / s.weeks.length : null;
  const shortName = { dept: "Dept.", store: "Store", item: "Item", series: "Item+store" };
  const labels = rows.map((r) => [(NARROW.matches ? shortName : name)[r.variant], `${r.n_genes} settings`]);
  const plan_ = rows.map((r) => r.opt_cost_mean_per_window), real = rows.map((r) => r.actual_cost_mean_per_window);
  const most = rows.length - 1, few = 0;
  $("r2-takeaway").textContent = `Tuning ${rows[most].n_genes} settings gives the lowest planning cost (${money(plan_[most])} a week) `
    + `but a ${real[most] > real[few] ? "higher" : "lower"} real cost (${money(real[most])}) than tuning ${rows[few].n_genes} `
    + `${name[rows[few].variant].toLowerCase()} (${money(real[few])}).`;
  legend("r2-legend", [
    { label: "Planning scenarios (what the GA optimised)", color: css("--other-2"), shape: "dot" },
    { label: "Real demand", color: css("--accent"), shape: "dot" },
    ...(tunedWeek ? [{ label: `Tuned rule on real demand (${money(tunedWeek)})`, shape: "dash-line" }] : []),
  ]);
  $("r2-table").innerHTML = table(["GA settings", "Number of settings", "Planning scenarios", "Real demand"],
    rows.map((r, i) => [name[r.variant], whole(r.n_genes), money(plan_[i]), money(real[i])]), [1, 2, 3]);
  if (!chartsAvailable("r2-chart")) return;
  const o = baseOptions();
  o.scales.x.grid.display = false;
  o.scales.x.offset = true;
  o.scales.x.ticks.maxRotation = 0;
  o.scales.x.ticks.font = { size: NARROW.matches ? 10 : 12 };
  o.scales.x.ticks.autoSkip = false;
  o.scales.y.grace = "8%";
  o.scales.y.ticks.callback = (v) => "$" + v;
  o.scales.y.title = { display: true, text: "Average cost per week ($)", color: css("--ink-2") };
  o.plugins.tooltip.callbacks = { title: (c) => c[0].label.replace(",", " · "), label: (c) => ` ${c.dataset.label}: ${money(c.raw)}` };
  o.interaction = { mode: "index", intersect: false };
  const surface = css("--surface");
  const dot = (color) => ({ showLine: false, pointRadius: 6, pointHoverRadius: 8, pointBackgroundColor: color,
    pointBorderColor: surface, pointBorderWidth: 2, borderColor: color, backgroundColor: color });
  makeChart("r2-chart", {
    type: "line",
    data: { labels, datasets: [
      { label: "Planning scenarios", data: plan_, ...dot(css("--other-2")) },
      { label: "Real demand", data: real, ...dot(css("--accent")) },
      ...(tunedWeek ? [{ label: "Tuned rule, real demand", data: rows.map(() => tunedWeek), borderColor: css("--ink-2"),
        borderWidth: 1.5, borderDash: [6, 4], pointRadius: 0, pointHoverRadius: 0, fill: false }] : []),
    ] },
    options: o,
  });
  redraw["r2-chart"] = renderR2;
}
function renderR3() {
  const s = res.s, st = res.setting;
  const fin = `ga:${res.final}`;
  const order_ = ["rule_z_fixed", ...new Set([fin, "ga:dept", "ga:item"])].concat(["hill", "spsa", "powell"]);
  const rows = order_.map((m) => s.joint_replenishment.find((r) => r.method === m && r.setting === st)).filter(Boolean);
  const tuned = s.joint_replenishment.find((r) => r.method === "tuned_shared" && r.setting === st);
  const vals = rows.map((r) => r.actual_vs_tuned_shared_pct), labels = rows.map((r) => methodLabel(r.method));
  const axisLabels = rows.map((r) => chartLabel(r.method));
  const best = vals.indexOf(Math.max(...vals));
  $("r3-takeaway").textContent = vals[best] > 0
    ? `${SETTING_LABEL[st]}: ${labels[best]} saves ${pct(vals[best])} against the tuned rule`
      + (rows[best].n_seeds > 1 ? ` (average of ${rows[best].n_seeds} runs)` : "") + `, the largest saving of any method here.`
    : `${SETTING_LABEL[st]}: no method beats the tuned rule here.`;
  $("r3-table").innerHTML = table(["Method", "Cost on real demand (4 weeks)", "Range over runs", "Saving vs tuned rule"],
    [...rows, tuned].filter(Boolean).map((r) => [methodLabel(r.method), money(r.actual_mean),
      r.n_seeds > 1 ? `${money(r.actual_min)} – ${money(r.actual_max)}` : "single run",
      r.method === "tuned_shared" ? "reference" : signedPct(r.actual_vs_tuned_shared_pct)]), [1, 3]);
  if (!chartsAvailable("r3-chart")) return;
  const o = baseOptions();
  o.indexAxis = "y";
  o.layout = { padding: { left: 8, right: 56 } };
  const step = NARROW.matches ? 5 : 2;
  const lim = Math.ceil((Math.max(4, ...vals.map(Math.abs)) * (NARROW.matches ? 1.9 : 1.3)) / step) * step;
  o.scales.x.min = -lim; o.scales.x.max = lim;
  o.scales.x.ticks.stepSize = step;
  o.scales.x.ticks.maxRotation = 0;
  o.scales.x.ticks.callback = (v) => (NARROW.matches ? signedPct(v).replace(".0%", "%") : signedPct(v));
  o.scales.x.title = { display: true, text: "Saving vs tuned rule (cheaper → right)", color: css("--ink-2") };
  o.scales.x.grid.color = (c) => (c.tick && c.tick.value === 0 ? css("--axis") : css("--hair"));
  o.scales.y.grid.display = false;
  o.plugins.valueLabels = { format: signedPct };
  o.plugins.tooltip.callbacks = { label: (c) => {
    const r = rows[c.dataIndex];
    return [` ${signedPct(c.raw)} vs tuned rule`, ` Cost ${money(r.actual_mean)}${r.n_seeds > 1 ? ` (average of ${r.n_seeds} runs)` : ""}`];
  } };
  makeChart("r3-chart", {
    type: "bar",
    data: { labels: axisLabels, datasets: [{ label: "Saving", data: vals,
      backgroundColor: vals.map((v) => (v > 0 ? css("--good-mark") : css("--other"))),
      borderRadius: 4, borderSkipped: "start", maxBarThickness: 24 }] },
    options: o,
  });
  redraw["r3-chart"] = renderR3;
}

// ------------------------------------------------------------ start
const redrawAll = () => Object.entries(redraw).forEach(([id, fn]) => charts[id] && fn());
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawAll);
NARROW.addEventListener("change", redrawAll);
document.addEventListener("DOMContentLoaded", initTabs);
