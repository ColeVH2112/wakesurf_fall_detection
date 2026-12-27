/* Overview page: run summaries in plain words and a filterable table of segments. */
(function () {
  "use strict";
  const R = window.REVIEW;
  const idx = R.data.index;
  const $ = (id) => document.getElementById(id);
  R.initTheme();
  if (!idx) {
    $("runs").innerHTML = '<p class="empty">data/index.js did not load.</p>';
    return;
  }
  document.title = "Review: " + idx.title;
  $("title").textContent = idx.title;
  $("generated").textContent = "built " + idx.generated;

  // ---- run cards
  function stat(v, k, cls) {
    return `<div class="stat ${cls || ""}"><div class="v">${v}</div><div class="k">${k}</div></div>`;
  }
  function frac(a, b) { return `${a} of ${b}`; }
  $("runs").innerHTML = idx.runs.map((run, k) => {
    const s = run.summary;
    const per = (v, unit) => (v == null ? "" : ` (${v} per ${unit})`);
    const nr = s.alerts_nobody_riding == null ? null : s.alerts_nobody_riding;
    let html = `<div class="card"><h3>${R.runTag(k, run.short)} ${R.esc(run.name)}</h3>
      <div class="desc">${R.esc(run.description || "")}${run.detector ? ` &middot; detector <code>${R.esc(run.detector)}</code>` : ""}${run.mode ? ` &middot; ${R.esc(run.mode)} start` : ""}</div>
      <div class="stats">
        ${stat(frac(s.falls_warned, s.falls_warn_judged), "falls with a warning within 1 s (of falls that can be judged)", s.falls_warned < s.falls_warn_judged ? "warn" : "good")}
        ${stat(frac(s.falls_alerted, s.falls_alert_judged), "falls alerted (of falls with 2 s+ footage after)", s.falls_alerted < s.falls_alert_judged ? "warn" : "good")}
        ${stat(s.falls_missed, "missed falls", s.falls_missed ? "bad" : "good")}
        ${stat(s.falls_late, "late alerts (3 to 10 s after the fall, not alerted in the evalkit scorer)", s.falls_late ? "warn" : "")}
        ${stat(s.false_alarms, "false alarms while riding" + per(s.false_alarms_per_riding_hour, "riding hour"), s.false_alarms ? "bad" : "good")}
        ${nr == null ? "" : stat(nr, "alerts with nobody riding" + per(s.alerts_nobody_riding_per_session_hour, "session hour"), nr ? "warn" : "good")}
        ${stat(s.spurious_suspicions, `spurious suspicions${s.spurious_per_riding_min == null ? "" : ` (${s.spurious_per_riding_min} per riding min)`}`)}
        ${stat(R.fmt(s.riding_minutes, 1), s.session_minutes == null ? "riding minutes scored" : `riding minutes scored, of ${R.fmt(s.session_minutes, 1)} session minutes`)}
        ${stat(R.fmt(s.warn_latency_median_s, 2, " s"), "median warning latency (judged falls)")}
        ${stat(R.fmt(s.alert_latency_median_s, 2, " s"), "median alert latency (judged falls)")}
        ${stat(`${s.falls_labeled}`, `labeled falls on ${s.segments_in_domain} in-domain segments`)}
      </div>`;
    const ds = Object.keys(run.by_dataset || {});
    if (ds.length > 1) {
      html += `<details class="scorer"><summary>By dataset</summary><table>${ds.map((d) => {
        const b = run.by_dataset[d];
        return `<tr><td><b>${R.esc(d)}</b></td><td>warned ${frac(b.falls_warned, b.falls_warn_judged)}, alerted ${frac(b.falls_alerted, b.falls_alert_judged)}, missed ${b.falls_missed}, false alarms while riding ${b.false_alarms}, alerts with nobody riding ${b.alerts_nobody_riding == null ? "n/a" : b.alerts_nobody_riding}, spurious ${b.spurious_suspicions}, ${b.riding_minutes} riding min of ${b.session_minutes == null ? "n/a" : b.session_minutes} session min</td></tr>`;
      }).join("")}</table></details>`;
    }
    if (run.scorer_summary) {
      const flat = Object.entries(run.scorer_summary).filter(([, v]) => typeof v !== "object" || Array.isArray(v));
      html += `<details class="scorer"><summary>This run's own scored.json summary (its scorer's definitions)</summary><table>${
        flat.map(([key, v]) => `<tr><td class="mono">${R.esc(key)}</td><td class="mono">${R.esc(JSON.stringify(v))}</td></tr>`).join("")}</table></details>`;
    }
    return html + "</div>";
  }).join("");
  $("defs").textContent = "How the viewer scores every run: a fall (wipeout or drop) is warned when a suspicion or alert starts between 0.3 s before and 1 s after it, " +
    "and alerted when an alert fires between 0.3 s before and 10 s after it (late when over 3 s). Falls are judged only when the system could have been armed " +
    "(1.6 s of riding before, or a warm start mid-ride) and enough footage follows (1 s for a warning, 2 s for an alert). " +
    "An alert that matches no fall is a false alarm while riding when it starts inside labeled riding. That is the kind that teaches a driver to ignore alarms, " +
    "so it is counted per riding hour. Any other unmatched alert is an alert with nobody riding (a fallen rider still in the water, a rider waiting for a start, " +
    "people on the swim platform, an idle boat), counted per session hour. A suspicion during labeled riding with no fall nearby is spurious. " +
    "Slow-motion and non-wake-surf shots are off-domain. " +
    "These counts can differ from a run's scored.json. The evalkit scorer (ALERT_recall_any_type, false_alarms_while_riding and alerts_outside_riding) " +
    "matches an alert only up to 3 s after a fall. An alert 3 to 10 s after a fall is a late alert here, while there the fall counts as not alerted and the alert as unmatched. " +
    "Runs scored by older scorers use their own definitions.";

  // ---- filters
  const multi = idx.runs.length > 1;
  const st = { oc: null, ds: null, q: "", run: "any", changed: false };
  try {
    const h = new URLSearchParams(location.hash.slice(1));
    st.oc = h.get("oc"); st.ds = h.get("ds"); st.q = h.get("q") || ""; st.run = h.get("run") || "any";
    st.changed = h.get("changed") === "1";
  } catch (e) { /* bad hash */ }

  const rows = R.sortedRows();
  const runIdx = () => (st.run === "any" ? null : Number(st.run));
  function codesOf(row) {
    const k = runIdx();
    const rs = k === null ? row.runs : [row.runs[k]];
    const set = new Set();
    rs.forEach((r) => (r.oc || []).forEach((c) => set.add(c)));
    return set;
  }
  function changed(row) {
    const sig = row.runs.map((r) => (r.oc || []).join(",") + "|" + (r.al || []).length + "|" + (r.sus || []).length);
    return sig.some((x) => x !== sig[0]);
  }
  function visible(row) {
    if (st.ds && row.ds !== st.ds) return false;
    if (st.oc && !codesOf(row).has(st.oc)) return false;
    if (st.changed && !changed(row)) return false;
    if (st.q && !row.q.includes(st.q.toLowerCase())) return false;
    return true;
  }
  function renderFilters() {
    const ocCount = {};
    const dsCount = {};
    rows.forEach((r) => {
      if (!st.ds || r.ds === st.ds) codesOf(r).forEach((c) => (ocCount[c] = (ocCount[c] || 0) + 1));
      dsCount[r.ds] = (dsCount[r.ds] || 0) + 1;
    });
    const ocs = idx.severity.concat(["offdomain"]).filter((c) => ocCount[c]);
    let h = `<div class="fgroup"><span class="lab">Outcome</span>` +
      `<button class="fbtn" data-oc="" aria-pressed="${!st.oc}">All</button>` +
      ocs.map((c) => `<button class="fbtn" data-oc="${c}" aria-pressed="${st.oc === c}"><span aria-hidden="true">${R.OUTCOME_GLYPH[c]}</span>${R.esc(idx.labels[c] || c)} <span class="n">${ocCount[c]}</span></button>`).join("") + "</div>";
    const dss = Object.keys(dsCount).sort();
    if (dss.length > 1) {
      h += `<div class="fgroup"><span class="lab">Dataset</span><button class="fbtn" data-ds="" aria-pressed="${!st.ds}">All</button>` +
        dss.map((d) => `<button class="fbtn" data-ds="${R.esc(d)}" aria-pressed="${st.ds === d}">${R.esc(d)} <span class="n">${dsCount[d]}</span></button>`).join("") + "</div>";
    }
    if (multi) {
      h += `<div class="fgroup"><span class="lab">Outcome of</span><select class="sel" id="runsel"><option value="any">any run</option>${
        idx.runs.map((r, k) => `<option value="${k}" ${String(k) === st.run ? "selected" : ""}>run ${r.short}</option>`).join("")}</select>` +
        `<button class="fbtn" id="chg" aria-pressed="${st.changed}">Only where runs differ</button></div>`;
    }
    h += `<input class="search" id="q" type="search" placeholder="Search id, dataset, notes" value="${R.esc(st.q)}" aria-label="Search segments">`;
    $("filters").innerHTML = h;
    $("filters").querySelectorAll("[data-oc]").forEach((b) => b.addEventListener("click", () => {
      st.oc = b.dataset.oc || null; update();
    }));
    $("filters").querySelectorAll("[data-ds]").forEach((b) => b.addEventListener("click", () => {
      st.ds = b.dataset.ds || null; update();
    }));
    const rs = $("runsel");
    if (rs) rs.addEventListener("change", () => { st.run = rs.value; update(); });
    const chg = $("chg");
    if (chg) chg.addEventListener("click", () => { st.changed = !st.changed; update(); });
    const q = $("q");
    q.addEventListener("input", () => { st.q = q.value; renderTable(); saveHash(); });
  }
  function saveHash() {
    const h = new URLSearchParams();
    if (st.oc) h.set("oc", st.oc);
    if (st.ds) h.set("ds", st.ds);
    if (st.q) h.set("q", st.q);
    if (st.run !== "any") h.set("run", st.run);
    if (st.changed) h.set("changed", "1");
    history.replaceState(null, "", h.toString() ? "#" + h.toString() : location.pathname);
  }
  function renderTable() {
    const vis = rows.filter(visible);
    const head = `<thead><tr><th>Segment</th><th>Dataset</th><th class="num">Length</th><th class="num">Falls</th>` +
      `<th>Outcome${multi ? " per run" : ""}</th><th>Timeline (truth on top${multi ? ", then runs " + idx.runs.map((r) => r.short).join(", ") : ", system below"})</th></tr></thead>`;
    if (!vis.length) {
      $("segs").innerHTML = head + `<tbody><tr><td colspan="6" class="empty">No segments match these filters.</td></tr></tbody>`;
      return;
    }
    const body = vis.map((row) => {
      const oc = row.runs.map((r, k) => {
        if (r.missing) return `<div class="runline">${multi ? R.runTag(k, idx.runs[k].short) : ""}<span class="muted small">not in this run</span></div>`;
        const chips = r.oc.map((c) => R.chip(c, r.n && r.n[c] > 1 ? `×${r.n[c]}` : "")).join("");
        return `<div class="runline">${multi ? R.runTag(k, idx.runs[k].short) : ""}${chips}</div>`;
      }).join("");
      return `<tr><td class="id"><a href="player.html?seg=${encodeURIComponent(row.id)}">${R.esc(row.id)}</a></td>` +
        `<td>${R.esc(row.ds)}</td><td class="num">${row.dur.toFixed(1)} s</td><td class="num">${row.falls.length || ""}</td>` +
        `<td>${oc}</td><td>${R.miniTimeline(row, 280)}</td></tr>`;
    }).join("");
    $("segs").innerHTML = head + `<tbody>${body}</tbody>` +
      `<tfoot><tr><td colspan="6" class="muted small" style="padding:8px 10px">${vis.length} of ${rows.length} segments</td></tr></tfoot>`;
  }
  function update() {
    renderFilters();
    renderTable();
    saveHash();
  }
  update();
  window.addEventListener("themechange", renderTable);
})();
