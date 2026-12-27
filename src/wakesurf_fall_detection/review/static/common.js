/* Shared helpers for the review site. Data files call window.reviewLoad(kind, data). */
(function () {
  "use strict";
  const R = (window.REVIEW = window.REVIEW || { data: {}, waiters: {} });

  // Surface script errors on the page itself, so a broken build is never silent.
  window.addEventListener("error", (e) => {
    const msg = (e.message || "error") + (e.filename ? ` (${e.filename.split("/").pop()}:${e.lineno})` : "");
    document.documentElement.dataset.errors = (document.documentElement.dataset.errors || "") + msg + "\n";
    const box = document.createElement("div");
    box.className = "warnbox";
    box.style.cssText = "position:fixed;bottom:12px;left:12px;z-index:9;background:var(--panel)";
    box.textContent = "Page error: " + msg;
    (document.body || document.documentElement).appendChild(box);
  });

  window.reviewLoad = function (kind, data) {
    R.data[kind] = data;
    (R.waiters[kind] || []).forEach((fn) => fn(data));
    R.waiters[kind] = [];
  };

  // Load a data .js file by script tag (fetch is blocked on file://).
  R.loadData = function (src, kind) {
    return new Promise((resolve, reject) => {
      delete R.data[kind];
      (R.waiters[kind] = R.waiters[kind] || []).push(resolve);
      const s = document.createElement("script");
      s.src = src;
      s.onerror = () => reject(new Error("could not load " + src));
      document.head.appendChild(s);
    });
  };

  R.OUTCOME_GLYPH = {
    missed: "✕", false_alarm: "!", late: "◷", nobody_riding: "○", spurious: "?", unjudged: "–",
    warned: "~", caught: "✓", clean: "✓", offdomain: "∅",
  };
  R.STATE_ABBR = {
    idle: "IDLE", starting: "START", riding: "RIDING", fall_suspected: "SUSPECT",
    rider_down: "DOWN", recovery: "RECOV",
  };

  R.css = function (name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";
  };
  R.stateColor = function (state) {
    const v = getComputedStyle(document.documentElement).getPropertyValue("--st-" + state).trim();
    return v || R.css("--st-other");
  };
  R.runColor = function (k) {
    return R.css("--run-" + "ABCD"[k % 4]);
  };
  R.esc = function (s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  };
  R.fmt = function (v, nd, unit) {
    if (v === null || v === undefined || Number.isNaN(v)) return "n/a";
    return (typeof v === "number" ? v.toFixed(nd == null ? 1 : nd) : String(v)) + (unit || "");
  };
  R.chip = function (code, extra) {
    const lab = (R.data.index && R.data.index.labels[code]) || code;
    return `<span class="chip ${code}" title="${R.esc(lab)}"><span class="g" aria-hidden="true">${
      R.OUTCOME_GLYPH[code] || "•"}</span>${R.esc(lab)}${extra ? " " + R.esc(extra) : ""}</span>`;
  };
  R.runTag = function (k, short) {
    return `<span class="runtag r${k % 4}" title="Run ${R.esc(short)}">${R.esc(short)}</span>`;
  };

  // Severity rank of a segment row: its worst outcome across runs.
  R.rank = function (row) {
    const sev = R.data.index.severity;
    let best = sev.length + 1;
    row.runs.forEach((r) => (r.oc || []).forEach((c) => {
      const i = sev.indexOf(c);
      best = Math.min(best, i < 0 ? sev.length : i);
    }));
    return best;
  };
  R.sortedRows = function () {
    const rows = R.data.index.segments.slice();
    rows.sort((a, b) => R.rank(a) - R.rank(b) || a.id.localeCompare(b.id));
    return rows;
  };
  R.isFailureRow = function (row) {
    const fails = R.data.index.failures || ["missed", "false_alarm", "late", "nobody_riding", "spurious"];
    return row.runs.some((r) => (r.oc || []).some((c) => fails.includes(c)));
  };

  // Small inline SVG timeline: ground truth on top, one lane per run below.
  R.miniTimeline = function (row, width) {
    const idx = R.data.index;
    const dur = Math.max(row.dur, 0.1);
    const lane = 7, gap = 2, nRuns = row.runs.length;
    const h = lane * (nRuns + 1) + gap * nRuns + 2;
    const x = (t) => Math.max(0, Math.min(width, (t / dur) * width));
    let s = `<svg class="mini" width="${width}" height="${h}" viewBox="0 0 ${width} ${h}" role="img" aria-label="timeline">`;
    s += `<rect x="0" y="0" width="${width}" height="${lane}" fill="var(--panel-2)"/>`;
    row.riding.forEach(([a, b]) => {
      s += `<rect x="${x(a)}" y="0" width="${Math.max(1, x(b) - x(a))}" height="${lane}" fill="var(--truth-ride)"/>`;
    });
    row.falls.forEach((f) => {
      s += `<path d="M${x(f.t) - 4},0 L${x(f.t) + 4},0 L${x(f.t)},${lane + 1} Z" fill="var(--truth-fall)"><title>fall ${f.t}s</title></path>`;
    });
    row.runs.forEach((r, k) => {
      const y = (lane + gap) * (k + 1);
      s += `<rect x="0" y="${y}" width="${width}" height="${lane}" fill="var(--panel-2)"/>`;
      (r.bands || []).forEach(([a, b, si]) => {
        const st = idx.states[si];
        if (st === "idle") return;
        s += `<rect x="${x(a)}" y="${y}" width="${Math.max(0.6, x(b) - x(a))}" height="${lane}" fill="var(--st-${st}, var(--st-other))"/>`;
      });
      // Alerts: text color on a fall, false-alarm color while riding, muted violet with nobody riding.
      const fa = new Set(r.fa || []), nr = new Set(r.nr || []);
      (r.al || []).forEach((t) => {
        const fill = fa.has(t) ? "var(--oc-false_alarm)" : nr.has(t) ? "var(--oc-nobody_riding)" : "var(--text)";
        s += `<rect x="${x(t) - 1.5}" y="${y - 1}" width="3" height="${lane + 2}" fill="${fill}"/>`;
      });
      (r.mf || []).forEach((t) => {
        s += `<text x="${x(t)}" y="${y + lane}" font-size="9" font-weight="800" text-anchor="middle" fill="var(--oc-missed)">✕</text>`;
      });
    });
    return s + "</svg>";
  };

  R.initTheme = function () {
    const btn = document.getElementById("theme");
    let t = null;
    try { t = localStorage.getItem("review-theme"); } catch (e) { /* storage blocked */ }
    if (t) document.documentElement.setAttribute("data-theme", t);
    if (!btn) return;
    btn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") ||
        (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("review-theme", next); } catch (e) { /* storage blocked */ }
      window.dispatchEvent(new Event("themechange"));
    });
  };
})();
