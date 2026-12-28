// BrainAge-X dashboard
const $ = (s) => document.querySelector(s);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const GROUP = { CN: "Healthy (CN)", MCI: "MCI", AD: "Alzheimer's (AD)" };
const gcol = (g) => css({ CN: "--cn", MCI: "--mci", AD: "--ad" }[g] || "--cn");
const fmt = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x) ? "–" : Number(x).toFixed(d));
const sgn = (x, d = 1) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);

let currentJob = null;
let perfData = null;
let nv = null;

// ------------------------------------------------------------------ tabs
document.querySelectorAll(".tabs button").forEach((b) =>
  b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  if (name === "performance") loadPerformance();
  window.dispatchEvent(new Event("resize"));
}

// ------------------------------------------------------------------ plotly theme
function layout(extra = {}) {
  const ink2 = css("--ink-2"), grid = css("--grid"), axis = css("--axis"), muted = css("--muted");
  const ax = { gridcolor: grid, linecolor: axis, zerolinecolor: axis, tickfont: { color: muted }, title: { font: { color: ink2 } }, automargin: true };
  return {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', color: ink2, size: 12 },
    margin: { l: 56, r: 16, t: 10, b: 48 }, hovermode: "closest",
    hoverlabel: { bgcolor: css("--surface"), bordercolor: axis, font: { color: css("--ink") } },
    legend: { orientation: "h", y: -0.2, font: { color: ink2 } },
    xaxis: { ...ax, ...(extra.xaxis || {}) }, yaxis: { ...ax, ...(extra.yaxis || {}) },
    ...Object.fromEntries(Object.entries(extra).filter(([k]) => !["xaxis", "yaxis"].includes(k))),
  };
}
const PCFG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] };

// ------------------------------------------------------------------ status
async function checkStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    const b = $("#banner");
    const msgs = [];
    if (!s.ready) msgs.push(`<b>Model not ready:</b> ${s.error || "train and calibrate first"}.`);
    if (s.synthetic) msgs.push("Running on <b>synthetic phantom data</b> (CPU demo): numbers demonstrate the software, not scientific results.");
    if (msgs.length) { b.innerHTML = msgs.join(" "); b.hidden = false; }
  } catch (e) { /* server down */ }
}

// ------------------------------------------------------------------ upload
const drop = $("#drop"), fileInput = $("#file");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault(); drop.classList.remove("over");
  if (e.dataTransfer.files.length) { fileInput.files = e.dataTransfer.files; showFile(); }
});
fileInput.addEventListener("change", showFile);
function showFile() { if (fileInput.files[0]) $("#drop-text").textContent = fileInput.files[0].name; }

$("#upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!fileInput.files[0]) { $("#job-msg").textContent = "Choose a scan first."; return; }
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("age", $("#age").value);
  fd.append("sex", $("#sex").value);
  await startJob(fetch("/api/analyze", { method: "POST", body: fd }));
});

async function loadDemos() {
  const demos = await (await fetch("/api/demo-scans")).json();
  const box = $("#demos");
  box.innerHTML = "";
  for (const d of demos) {
    const b = document.createElement("button");
    const dx = { CN: "healthy", MCI: "MCI", AD: "Alzheimer's" }[d.diagnosis];
    b.innerHTML = `<span>${d.file.replace(".nii.gz", "")}</span><span class="tag">age ${d.age}, ${d.sex}, simulated ${dx}${d.site.includes("unfamiliar") ? ", low quality" : ""}</span>`;
    b.addEventListener("click", () => startJob(fetch(`/api/demo/${encodeURIComponent(d.file)}`, { method: "POST" })));
    box.appendChild(b);
  }
  if (!demos.length) box.innerHTML = '<p class="muted small">No demo scans found.</p>';
}

async function startJob(req) {
  $("#submit").disabled = true;
  $("#job-msg").textContent = "Uploading…";
  try {
    const r = await req;
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    poll(j.job_id);
  } catch (err) {
    $("#job-msg").textContent = `Error: ${err.message}`;
    $("#submit").disabled = false;
  }
}

async function poll(id) {
  const j = await (await fetch(`/api/jobs/${id}`)).json();
  renderSteps(j);
  if (j.status === "running") { setTimeout(() => poll(id), 1000); return; }
  $("#submit").disabled = false;
  if (j.status === "error") { $("#job-msg").textContent = `Analysis failed: ${j.error}`; return; }
  $("#job-msg").textContent = "Done. Opening the report…";
  history.replaceState(null, "", `#job=${id}`);
  currentJob = id;
  renderReport(j.report, id, j.label);
  showTab("report");
}

function renderSteps(j) {
  const ol = $("#steps");
  ol.innerHTML = "";
  for (const s of j.steps) {
    const li = document.createElement("li");
    li.textContent = s;
    if (j.done_steps.includes(s)) li.className = "done";
    else if (j.step === s) li.className = "active";
    ol.appendChild(li);
  }
  $("#bar").style.width = `${Math.round(100 * (j.progress || 0))}%`;
  $("#job-msg").textContent = j.status === "running" ? `${j.step}…` : "";
}

// ------------------------------------------------------------------ report
const LEVEL = {
  flag: { color: "--critical", icon: "▲", label: "Flagged: accelerated ageing" },
  elevated: { color: "--serious", icon: "▲", label: "Elevated" },
  "upper-normal": { color: "--warning", icon: "●", label: "Upper-normal" },
  normal: { color: "--good", icon: "●", label: "Normal for age" },
  "younger-looking": { color: "--good", icon: "▼", label: "Younger-looking" },
};

function renderReport(r, id, label) {
  $("#report-empty").hidden = true;
  $("#report").hidden = false;
  $("#r-label").textContent = label || "Uploaded scan";
  $("#r-headline").textContent = r.summary.headline;
  const lv = LEVEL[r.normative.level] || LEVEL.normal;
  $("#r-verdict").innerHTML = `<span class="dot" style="background:${css(lv.color)}"></span><span aria-hidden="true">${lv.icon}</span> ${r.summary.verdict}`;
  $("#r-ba").textContent = `${fmt(r.brain_age)} y`;
  $("#r-ba-ci").textContent = `± ${fmt(r.brain_age_sd)} y (95%: ${fmt(r.brain_age_interval95[0], 0)}–${fmt(r.brain_age_interval95[1], 0)})`;
  $("#r-age").textContent = `${fmt(r.chronological_age, 0)} y`;
  $("#r-sex").textContent = r.sex ? { F: "Female", M: "Male" }[r.sex] : "Sex not given";
  $("#r-gap").textContent = `${sgn(r.brain_age_gap)} y`;
  $("#r-gap-ci").textContent = `95%: ${sgn(r.gap_interval95[0], 0)} to ${sgn(r.gap_interval95[1], 0)} y`;
  $("#r-cent").textContent = r.normative.centile >= 99.9 ? ">99.9th" : `${fmt(r.normative.centile, 0)}th`;
  $("#r-cent-t").textContent = `z ${sgn(r.normative.z, 2)}: ${r.normative.text}`;
  $("#r-pdf").href = `/api/jobs/${id}/file/pdf`;
  $("#r-disclaimer").textContent = r.disclaimer;

  // notes
  const notes = $("#r-notes");
  notes.innerHTML = "";
  for (const n of r.summary.notes) { const li = document.createElement("li"); li.textContent = n; notes.appendChild(li); }

  // QC + uncertainty facts
  const u = r.uncertainty, qc = (r.qc && r.qc.qc) || {}, tools = (r.qc && r.qc.tools) || {};
  const kv = [
    ["Confidence", u.low_confidence ? "▲ Low: SD above the healthy 95th percentile" : "● Normal"],
    ["Ensemble members", u.member_predictions.map((x) => fmt(x)).join(", ") + " y"],
    ["Brain volume", qc.brain_volume_ml ? `${fmt(qc.brain_volume_ml, 0)} ml` : "–"],
    ["Registration NCC", qc.registration_ncc ? fmt(qc.registration_ncc, 2) : "–"],
    ["Mask Dice vs template", qc.mask_dice_vs_template ? fmt(qc.mask_dice_vs_template, 2) : "–"],
    ["Skull stripping", tools.skull_strip || "–"],
    ["Bias correction", tools.bias_correction || "–"],
    ["Registration", tools.registration || "–"],
  ];
  $("#qc").innerHTML = kv.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");

  centileChart(r);
  regionalChart(r);
  uncertaintyChart(r);
  loadViewer(id);
}

function centileChart(r) {
  const c = r.centile_curves, ink = css("--ink");
  const band = (lo, hi, color, name) => [
    { x: c.age, y: c[lo], mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
    { x: c.age, y: c[hi], mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: color, name, hoverinfo: "skip" },
  ];
  const traces = [
    ...band("2.5", "97.5", css("--seq-1"), "Healthy 2.5–97.5th centile"),
    ...band("25", "75", css("--seq-2"), "Healthy 25–75th centile"),
    { x: c.age, y: c["50"], mode: "lines", line: { color: css("--seq-3"), width: 2 }, name: "Healthy median",
      hovertemplate: "Age %{x}: median gap %{y:.1f} y<extra></extra>" },
    { x: [r.chronological_age], y: [r.brain_age_gap], mode: "markers", name: "This patient",
      marker: { size: 13, color: css("--hot"), line: { color: css("--surface"), width: 2 } },
      error_y: { type: "data", array: [1.96 * r.brain_age_sd], color: ink, thickness: 1.5, width: 5 },
      hovertemplate: `Age %{x}<br>Gap %{y:+.1f} y (95% ± ${fmt(1.96 * r.brain_age_sd)})<br>Centile ${fmt(r.normative.centile, 1)}<extra></extra>` },
  ];
  Plotly.react("centile-chart", traces, layout({
    xaxis: { title: { text: "Chronological age (years)" } }, yaxis: { title: { text: "Brain-age gap (years)" } },
    legend: { orientation: "h", y: -0.25 },
  }), PCFG);
}

function regionalChart(r) {
  const regs = r.regions.filter((x) => x.z !== undefined).slice().reverse();
  Plotly.react("regional-chart", [{
    type: "bar", orientation: "h", x: regs.map((x) => x.z), y: regs.map((x) => x.name),
    marker: { color: regs.map((x) => (x.z >= 2 ? css("--hot") : css("--seq-2"))) },
    customdata: regs.map((x) => [x.brain_age, x.gap, 100 * (x.saliency_share || 0)]),
    hovertemplate: "%{y}<br>z %{x:+.2f}<br>Regional brain age %{customdata[0]:.1f} y (gap %{customdata[1]:+.1f})<br>Saliency share %{customdata[2]:.0f}%<extra></extra>",
  }], layout({
    xaxis: { title: { text: "Regional brain-age gap (z vs healthy peers)" }, zeroline: true },
    shapes: [{ type: "line", x0: 2, x1: 2, yref: "paper", y0: 0, y1: 1, line: { color: css("--muted"), dash: "dash", width: 1 } }],
    margin: { l: 190, r: 16, t: 10, b: 48 },
  }), PCFG);
  $("#regional-table").innerHTML = "<tr><th>Region</th><th class=num>Brain age</th><th class=num>Gap</th><th class=num>z</th><th class=num>Saliency</th></tr>" +
    r.regions.map((x) => `<tr><td>${x.name}</td><td class=num>${fmt(x.brain_age)}</td><td class=num>${sgn(x.gap)}</td><td class=num>${sgn(x.z, 2)}</td><td class=num>${fmt(100 * (x.saliency_share || 0), 0)}%</td></tr>`).join("");
}

function uncertaintyChart(r) {
  const u = r.uncertainty;
  const names = ["MC dropout", "Deep ensemble", "Aleatoric (bin spread)", "Total"];
  const vals = [u.sd_mc_dropout, u.sd_ensemble, u.sd_aleatoric, u.sd_total];
  Plotly.react("unc-chart", [{
    type: "bar", orientation: "h", x: vals.slice().reverse(), y: names.slice().reverse(),
    marker: { color: css("--accent") }, hovertemplate: "%{y}: SD %{x:.2f} y<extra></extra>",
  }], layout({
    xaxis: { title: { text: "Standard deviation (years)" } },
    shapes: [{ type: "line", x0: u.flag_threshold, x1: u.flag_threshold, yref: "paper", y0: 0, y1: 1, line: { color: css("--muted"), dash: "dash", width: 1 } }],
    annotations: [{ x: u.flag_threshold, yref: "paper", y: 1.05, text: "flag threshold", showarrow: false, font: { size: 11, color: css("--muted") } }],
    margin: { l: 150, r: 16, t: 20, b: 44 },
  }), PCFG);
}

// ------------------------------------------------------------------ 3D viewer (NiiVue)
async function loadViewer(id) {
  const fallback = $("#slices-fallback"), canvas = $("#gl");
  try {
    const mod = await import("https://unpkg.com/@niivue/niivue@0.44.2/dist/index.js");
    if (!nv) {
      nv = new mod.Niivue({ backColor: [0, 0, 0, 1], show3Dcrosshair: true, isColorbar: false });
      await nv.attachToCanvas(canvas);
    }
    canvas.hidden = false; fallback.hidden = true;
    await setOverlay(id);
    setView();
  } catch (err) {
    console.warn("NiiVue unavailable, using static slices", err);
    canvas.hidden = true; fallback.hidden = false;
    fallback.src = `/api/jobs/${id}/file/slices?t=${Date.now()}`;
  }
}
async function setOverlay(id) {
  if (!nv) return;
  const kind = $("#ov-kind").value;
  const vols = [{ url: `/api/jobs/${id}/file/t1`, name: "t1.nii.gz", colormap: "gray" }];
  if (kind !== "none") {
    vols.push({ url: `/api/jobs/${id}/file/${kind}`, name: `${kind}.nii.gz`, colormap: "warm",
      colormapNegative: "winter", cal_min: 0.15, cal_max: 1, cal_minNeg: -1, cal_maxNeg: -0.15, opacity: 0.6 });
  }
  await nv.loadVolumes(vols);
}
function setView() {
  if (!nv) return;
  const v = $("#ov-view").value;
  const map = { axial: nv.sliceTypeAxial, coronal: nv.sliceTypeCoronal, sagittal: nv.sliceTypeSagittal, multi: nv.sliceTypeMultiplanar, render: nv.sliceTypeRender };
  nv.setSliceType(map[v]);
}
$("#ov-kind").addEventListener("change", () => currentJob && setOverlay(currentJob));
$("#ov-view").addEventListener("change", setView);

// ------------------------------------------------------------------ performance
async function loadPerformance() {
  if (perfData) return;
  const r = await fetch("/api/performance");
  if (!r.ok) return;
  perfData = await r.json();
  $("#perf-empty").hidden = true;
  $("#perf").hidden = false;
  renderPerformance();
}

function renderPerformance() {
  const P = perfData, M = P.metrics, S = P.summary;
  const tiles = [
    ["Healthy test MAE", `${fmt(S.test_mae, 2)} y`, `target ≤ 4 y ${S.target_mae_met ? "● met" : "▲ not met"} · r ${fmt(S.test_r, 3)}`],
    ["Unseen-site MAE", `${fmt(S.heldout_cn_mae, 2)} y`, `healthy subjects, ${M.unseen_site ? M.unseen_site.dataset : ""}`],
    ["AUC: AD vs CN", fmt(S.auc_ad_vs_cn, 2), "brain-age gap alone, age ≥ 55"],
    ["AUC: MCI vs CN", fmt(S.auc_mci_vs_cn, 2), `${M.ensemble_members} × SFCN, ${(M.n_params_per_member / 1e3).toFixed(0)}k params each`],
  ];
  $("#perf-tiles").innerHTML = tiles.map(([k, v, s]) => `<div class="tile"><span class="k">${k}</span><span class="v">${v}</span><span class="s">${s}</span></div>`).join("");
  pvChart();
  biasChart();
  groupChart();
  rocChart();
  regGroupChart();
  baselines();
  histChart();
  const q = M.uncertainty.quality_shift;
  $("#qs").innerHTML = `
    <p>Healthy test scans were degraded (blur, contrast loss, heavy noise) to imitate a poor-quality or unfamiliar scanner.</p>
    <table class="data"><tr><th></th><th class=num>Clean</th><th class=num>Degraded</th></tr>
    <tr><td>MAE (years)</td><td class=num>${fmt(q.clean_mae, 2)}</td><td class=num>${fmt(q.degraded_mae, 2)}</td></tr>
    <tr><td>Mean predicted SD (years)</td><td class=num>${fmt(q.clean_mean_sd, 2)}</td><td class=num>${fmt(q.degraded_mean_sd, 2)}</td></tr>
    <tr><td>Flagged as low confidence</td><td class=num>${fmt(100 * q.clean_flagged, 0)}%</td><td class=num>${fmt(100 * q.degraded_flagged, 0)}%</td></tr></table>
    <p class="small muted">Spearman ρ between predicted SD and absolute error on clean test scans: ${fmt(M.uncertainty.sd_vs_abs_error_test.r, 2)}. 95% interval coverage: ${fmt(100 * M.uncertainty.coverage95_test, 0)}%.</p>`;
}

function pts(filter) {
  const p = perfData.points, n = p.age.length, rows = [];
  for (let i = 0; i < n; i++) {
    if (filter !== "all" && p.split[i] !== filter) continue;
    rows.push(Object.fromEntries(Object.keys(p).map((k) => [k, p[k][i]])));
  }
  return rows;
}

function pvChart() {
  const f = $("#pv-filter").value, rows = pts(f), traces = [];
  const groups = [["test", "CN", "Healthy test set", "circle"], ["heldout", "CN", "Held-out CN", "diamond"], ["heldout", "MCI", "Held-out MCI", "diamond"], ["heldout", "AD", "Held-out AD", "diamond"]];
  for (const [split, dx, name, sym] of groups) {
    const r = rows.filter((x) => x.split === split && x.diagnosis === dx);
    if (!r.length) continue;
    traces.push({ type: "scatter", mode: "markers", name, x: r.map((x) => x.age), y: r.map((x) => x.brain_age),
      marker: { size: 8, symbol: sym, color: gcol(dx), opacity: 0.8, line: { color: css("--surface"), width: 1 } },
      customdata: r.map((x) => [x.subject_id, x.gap, x.sd_corrected]),
      hovertemplate: "%{customdata[0]}<br>Age %{x:.1f} → brain age %{y:.1f} (± %{customdata[2]:.1f})<br>Gap %{customdata[1]:+.1f} y<extra>" + name + "</extra>" });
  }
  traces.push({ x: [15, 98], y: [15, 98], mode: "lines", line: { color: css("--axis"), width: 1 }, hoverinfo: "skip", showlegend: false });
  Plotly.react("pv-chart", traces, layout({ xaxis: { title: { text: "Chronological age (years)" } }, yaxis: { title: { text: "Brain age, bias-corrected (years)" } } }), PCFG);
}
$("#pv-filter").addEventListener("change", pvChart);

function biasChart() {
  const r = pts("test"), bc = perfData.metrics.bias_correction;
  const tr = (key, name, color) => ({ type: "scatter", mode: "markers", name, x: r.map((x) => x.age), y: r.map((x) => x[key]),
    marker: { size: 7, color, opacity: 0.75, line: { color: css("--surface"), width: 1 } },
    hovertemplate: "Age %{x:.1f}<br>Gap %{y:+.1f} y<extra>" + name + "</extra>" });
  Plotly.react("bias-chart", [
    tr("gap_uncorrected", `Before (slope ${sgn(bc.test_slope_before.slope, 3)}/y)`, css("--mci")),
    tr("gap", `After (slope ${sgn(bc.test_slope_after.slope, 3)}/y)`, css("--cn")),
  ], layout({ xaxis: { title: { text: "Chronological age (years)" } }, yaxis: { title: { text: "Brain-age gap (years)" } },
    annotations: [{ xref: "paper", yref: "paper", x: 0, y: 1.02, xanchor: "left", showarrow: false, font: { size: 11, color: css("--muted") },
      text: `corrected = (predicted − ${fmt(bc.beta, 2)}) / ${fmt(bc.alpha, 3)}` }] }), PCFG);
}

function groupChart() {
  const rows = pts("heldout").filter((x) => x.age >= 55);
  const traces = ["CN", "MCI", "AD"].map((g) => {
    const r = rows.filter((x) => x.diagnosis === g);
    return { type: "box", name: `${GROUP[g]} (n=${r.length})`, y: r.map((x) => x.gap), boxpoints: "all", jitter: 0.4, pointpos: 0,
      marker: { color: gcol(g), size: 5, opacity: 0.7 }, line: { color: gcol(g), width: 1.5 }, fillcolor: "rgba(0,0,0,0)",
      customdata: r.map((x) => [x.subject_id, x.age, x.mmse]),
      hovertemplate: "%{customdata[0]}<br>Age %{customdata[1]:.0f}, MMSE %{customdata[2]}<br>Gap %{y:+.1f} y<extra></extra>" };
  });
  Plotly.react("group-chart", traces, layout({ yaxis: { title: { text: "Brain-age gap (years)" }, zeroline: true }, showlegend: false }), PCFG);
  const c = perfData.clinical, g = c.groups;
  const pw = (k) => c.pairwise[k] ? `t = ${fmt(c.pairwise[k].t, 2)}, p = ${Number(c.pairwise[k].p).toExponential(1)}, Cohen's d = ${fmt(c.pairwise[k].cohens_d, 2)}` : "–";
  $("#group-stats").innerHTML = `<table class="data"><tr><th>Group</th><th class=num>n</th><th class=num>Mean gap</th><th class=num>SD</th><th class=num>Mean age</th></tr>` +
    Object.entries(g).map(([k, v]) => `<tr><td>${GROUP[k]}</td><td class=num>${v.n}</td><td class=num>${sgn(v.mean)}</td><td class=num>${fmt(v.sd)}</td><td class=num>${fmt(v.mean_age, 0)}</td></tr>`).join("") +
    `</table><p>ANOVA F = ${fmt(c.anova && c.anova.F, 1)}, p = ${c.anova ? Number(c.anova.p).toExponential(1) : "–"}<br>AD vs CN: ${pw("AD_vs_CN")}<br>MCI vs CN: ${pw("MCI_vs_CN")}<br>Gap vs MMSE: Spearman ρ = ${fmt(perfData.metrics.cognition.gap_vs_mmse.r, 2)}</p>`;
}

function rocChart() {
  const c = perfData.clinical.pairwise, traces = [];
  for (const [k, g] of [["AD_vs_CN", "AD"], ["MCI_vs_CN", "MCI"]]) {
    if (!c[k]) continue;
    traces.push({ x: c[k].roc.fpr, y: c[k].roc.tpr, mode: "lines", line: { color: gcol(g), width: 2, shape: "hv" },
      name: `${GROUP[g]} vs CN (AUC ${fmt(c[k].auc, 2)})`, hovertemplate: "FPR %{x:.2f}, TPR %{y:.2f}<extra></extra>" });
  }
  traces.push({ x: [0, 1], y: [0, 1], mode: "lines", line: { color: css("--axis"), width: 1 }, hoverinfo: "skip", showlegend: false });
  Plotly.react("roc-chart", traces, layout({ xaxis: { title: { text: "False-positive rate" }, range: [0, 1] }, yaxis: { title: { text: "True-positive rate" }, range: [0, 1.02] } }), PCFG);
}

function regGroupChart() {
  const rg = perfData.metrics.regional_by_group, regions = Object.keys(perfData.regions);
  const traces = ["CN", "MCI", "AD"].filter((g) => rg[g]).map((g) => ({
    type: "bar", orientation: "h", name: GROUP[g], y: regions.map((r) => perfData.regions[r]).reverse(),
    x: regions.map((r) => rg[g][r]).reverse(), marker: { color: gcol(g) },
    hovertemplate: "%{y}<br>mean z %{x:+.2f}<extra>" + GROUP[g] + "</extra>",
  }));
  Plotly.react("reg-group-chart", traces, layout({ barmode: "group", bargap: 0.25, bargroupgap: 0.08,
    xaxis: { title: { text: "Mean regional brain-age gap (z)" } }, margin: { l: 190, r: 16, t: 10, b: 60 } }), PCFG);
}

function baselines() {
  const b = perfData.metrics.baselines;
  const names = { sfcn_ensemble: "SFCN deep ensemble (ours)", resnet3d: "3D ResNet", gradient_boosting_regional: "Gradient boosting on regional features" };
  $("#baselines").innerHTML = "<tr><th>Model</th><th class=num>Test MAE</th><th class=num>Unseen-site MAE</th><th class=num>AUC AD vs CN</th></tr>" +
    Object.entries(b).map(([k, v]) => `<tr><td>${names[k] || k}</td><td class=num>${fmt(v.test_mae, 2)}</td><td class=num>${fmt(v.heldout_cn_mae, 2)}</td><td class=num>${fmt(v.auc_ad, 2)}</td></tr>`).join("");
  const ds = perfData.metrics.per_dataset_mae, keys = Object.keys(ds);
  Plotly.react("ds-chart", [{ type: "bar", x: keys, y: keys.map((k) => ds[k]), marker: { color: css("--accent") },
    hovertemplate: "%{x}: MAE %{y:.2f} y<extra></extra>" }], layout({ yaxis: { title: { text: "MAE (years)" } }, margin: { l: 56, r: 16, t: 10, b: 40 } }), PCFG);
}

function histChart() {
  const h = perfData.history, cols = ["--cn", "--mci", "--ad", "--accent"];
  const traces = Object.entries(h).map(([k, v], i) => ({ x: v.epoch, y: v.val_mae, mode: "lines", name: `${k} (validation)`,
    line: { color: css(cols[i % cols.length]), width: 2 }, hovertemplate: "Epoch %{x}: val MAE %{y:.2f}<extra>" + k + "</extra>" }));
  Plotly.react("hist-chart", traces, layout({ xaxis: { title: { text: "Epoch" } }, yaxis: { title: { text: "Validation MAE, uncorrected (years)" } }, hovermode: "x unified" }), PCFG);
}

// re-theme charts when the OS colour scheme changes
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  if (perfData) renderPerformance();
});

// ------------------------------------------------------------------ init
checkStatus();
loadDemos();
const m = location.hash.match(/job=([0-9a-f]{12})/);
if (m) poll(m[1]);
