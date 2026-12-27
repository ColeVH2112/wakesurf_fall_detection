/* Player page: original video with the system's view drawn on top, frame-synced. */
(function () {
  "use strict";
  const R = window.REVIEW;
  const idx = R.data.index;
  const $ = (id) => document.getElementById(id);
  R.initTheme();
  const params = new URLSearchParams(location.search);
  const segId = params.get("seg") || (idx && idx.segments.length ? R.sortedRows()[0].id : null);
  const row = idx && idx.segments.find((r) => r.id === segId);
  const video = $("video");
  const overlay = $("overlay");
  const tl = $("timeline");
  const ovc = $("ovstrip");
  const chart = $("chart");
  let S = null; // segment data
  let cur = { frame: 0, t: 0 }; // displayed frame (absolute) and segment time
  const SPEEDS = { 1: 0.25, 2: 0.5, 3: 1, 4: 2 };
  // Rider-box colors on the video stay fixed in both themes: they must stand out on water.
  const OVERLAY_RUN = ["#ff3df5", "#7dff4d", "#ff9a1f", "#ffffff"];
  const DEFAULT_TOGGLES = { dets: true, lowconf: true, labels: true, rider: true, badges: true, flash: true, truth: true };
  let toggles = Object.assign({}, DEFAULT_TOGGLES);
  try { Object.assign(toggles, JSON.parse(localStorage.getItem("review-toggles") || "{}")); } catch (e) { /* none */ }
  // Timeline zoom: window lengths in seconds. Segments up to ZOOM_ALL_UNDER s open showing everything.
  const ZOOMS = [30, 120, 600];
  const ZOOM_ALL_UNDER = 180;
  const ZOOM_DEFAULT = 120;
  let zoom = Infinity;
  let vstart = 0; // left edge of the zoomed window (segment seconds)
  let drag = null; // the window frozen while a pointer drags on the zoomed strip or chart
  let V = [0, 1]; // the visible window for this draw

  function fail(msg) {
    $("vmsg").style.display = "grid";
    $("vmsg").textContent = msg;
    console.error(msg);
  }
  if (!row) { fail("Segment not found: " + segId); return; }

  // ---- navigation to neighboring segments in overview order
  (function nav() {
    const rows = R.sortedRows();
    const i = rows.findIndex((r) => r.id === segId);
    const link = (r, txt) => (r ? `<a href="player.html?seg=${encodeURIComponent(r.id)}" title="${R.esc(r.id)}">${txt}</a>` : `<span class="muted">${txt}</span>`);
    const fails = rows.filter(R.isFailureRow);
    const fi = fails.findIndex((r) => r.id === segId);
    const prevFail = fi >= 0 ? fails[fi - 1] : fails.filter((r) => rows.indexOf(r) < i).pop();
    const nextFail = fi >= 0 ? fails[fi + 1] : fails.find((r) => rows.indexOf(r) > i);
    $("segnav").innerHTML = link(rows[i - 1], "&larr; prev (p)") + link(rows[i + 1], "next (n) &rarr;") +
      link(prevFail, "&larr; prev failing segment") + link(nextFail, "next failing segment &rarr;");
    R.navRows = { prev: rows[i - 1], next: rows[i + 1] };
  })();

  R.loadData("data/seg/" + row.file + ".js", "seg").then(init, (e) => fail(e.message));

  // ------------------------------------------------------------------ setup
  function init(seg) {
    S = seg;
    document.title = "Review: " + S.seg_id;
    $("title").textContent = S.seg_id;
    $("meta").textContent = [S.dataset, S.kind, S.camera, `${S.duration.toFixed(1)} s`, `frames ${S.f0}-${S.f1}`]
      .filter(Boolean).join(" · ");
    const notes = [];
    if (S.note) notes.push("Label note: " + S.note);
    if (S.video_note) notes.push("Video: " + S.video_note);
    (S.det_notes || []).forEach((n) => notes.push(n));
    if (!S.labeled) notes.push("This segment has no ground-truth labels.");
    $("segnote").textContent = notes.join("  ");
    prepare();
    S.detTag = (S.runs.find((r) => r.det && S.dets[r.det]) || {}).det;
    S.allEvents = buildEventIndex();
    if (S.width && S.height) $("vwrap").style.aspectRatio = `${S.width} / ${S.height}`;
    else $("vwrap").style.aspectRatio = "16 / 9";
    const zp = params.get("z");
    if (zp === "all") zoom = Infinity;
    else if (zp && Number(zp) > 0) zoom = Number(zp);
    else zoom = S.duration > ZOOM_ALL_UNDER ? ZOOM_DEFAULT : Infinity;
    fitStage();
    renderSpeeds();
    renderZoom();
    renderToggles();
    renderItems();
    renderEvents();
    renderKeys();
    renderLegend();
    if (!S.video) { fail("No video for this segment (" + (S.video_note || "missing") + ")."); }
    else {
      video.src = S.video;
      video.addEventListener("loadedmetadata", onMeta, { once: true });
      video.addEventListener("error", () => fail("The video could not be played: " + S.video), { once: true });
    }
    bindUI();
    setFrame(S.f0);
    drawAll();
  }

  // Everything the per-frame drawing needs, computed once: run-length state bands, rider-seen
  // runs and the height scale. A 40-minute trace has 36000 rows, so nothing per frame may loop over it.
  function prepare() {
    let maxH = 0.05;
    S.runs.forEach((r) => {
      if (r.missing || !r.trace) return;
      const tr = r.trace, ts = tr.t;
      r.tv = ts;
      r.bands = [];
      r.seen = [];
      let a = 0, p0 = -1;
      for (let i = 1; i <= ts.length; i++) {
        if (i < ts.length && tr.s[i] === tr.s[a]) continue;
        r.bands.push([ts[a], i < ts.length ? ts[i] : ts[ts.length - 1] + 1 / S.fps, tr.s[a]]);
        a = i;
      }
      for (let i = 0; i <= ts.length; i++) {
        const on = i < ts.length && tr.p[i];
        if (on && p0 < 0) p0 = i;
        if (!on && p0 >= 0) { r.seen.push([ts[p0], i < ts.length ? ts[i] : ts[ts.length - 1] + 1 / S.fps]); p0 = -1; }
      }
      tr.h.forEach((v) => { if (v != null && v > maxH) maxH = v; });
    });
    S.maxH = Math.min(1, maxH * 1.1);
    S.runs.forEach((r) => {
      if (r.missing) return;
      r.missedT = r.rec.falls.filter((f) => f.status === "missed").map((f) => f.t);
    });
  }

  function onMeta() {
    $("vmsg").style.display = "none";
    if (!S.width) {
      S.width = video.videoWidth; S.height = video.videoHeight;
      $("vwrap").style.aspectRatio = `${S.width} / ${S.height}`;
      fitStage();
    }
    const t0 = parseFloat(params.get("t"));
    seekSegT(Number.isFinite(t0) ? t0 : 0);
    if (params.get("play") === "1") video.play().catch(() => {});
    startFrameLoop();
  }

  // Keep the whole video plus timeline on a laptop screen: cap the stage width by height.
  function fitStage() {
    const ar = (S.width && S.height) ? S.width / S.height : 16 / 9;
    const maxH = Math.max(240, window.innerHeight * 0.55);
    $("vwrap").style.maxWidth = Math.round(maxH * ar) + "px";
  }

  // ------------------------------------------------------------------ time and frames
  const vfps = () => S.video_fps || S.fps;
  const frameToSegT = (f) => (f - S.f0) / S.fps;
  const segTToFrame = (t) => Math.round(t * S.fps) + S.f0;
  function clampFrame(f) { return Math.max(S.f0, Math.min(S.f1 - 1, f)); }
  function seekFrame(f) {
    f = clampFrame(f);
    // Middle of the frame interval so every browser shows exactly frame f.
    video.currentTime = (f + 0.5) / vfps() + (S.video_start || 0);
    setFrame(f);
    drawAll();
  }
  function seekSegT(t) { seekFrame(segTToFrame(t)); }
  function setFrame(f) {
    cur.frame = f;
    cur.t = frameToSegT(f);
  }
  function frameFromCurrentTime() {
    return Math.floor((video.currentTime - (S.video_start || 0)) * vfps() + 1e-4);
  }

  function onFrame(f) {
    if (f >= S.f1 - 1 && !video.paused) {
      // Stop on the shot's last frame. The seek undoes any frame of the next shot already shown.
      video.pause();
      seekFrame(S.f1 - 1);
      return;
    }
    if (f < S.f0 && !video.paused) { seekFrame(S.f0); return; }
    setFrame(f);
    drawAll();
  }
  function startFrameLoop() {
    if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
      const cb = (now, meta) => {
        onFrame(Math.round((meta.mediaTime - (S.video_start || 0)) * vfps()));
        video.requestVideoFrameCallback(cb);
      };
      video.requestVideoFrameCallback(cb);
    } else {
      video.addEventListener("timeupdate", () => onFrame(frameFromCurrentTime()));
      const loop = () => {
        if (!video.paused) onFrame(frameFromCurrentTime());
        requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
    }
    video.addEventListener("seeked", () => onFrame(frameFromCurrentTime()));
    video.addEventListener("play", () => {
      if (cur.frame >= S.f1 - 1) seekFrame(S.f0);
      $("play").textContent = "Pause";
    });
    video.addEventListener("pause", () => { $("play").textContent = "Play"; });
  }

  // ------------------------------------------------------------------ data lookups
  function lastAtOrBefore(ts, t) {
    if (!ts || !ts.length || t + 1e-4 < ts[0]) return -1;
    let lo = 0, hi = ts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (ts[mid] <= t + 1e-4) lo = mid; else hi = mid - 1;
    }
    return lo;
  }
  function traceIdx(run, t) { return lastAtOrBefore(run.tv, t); }
  // First interval [t0, t1, ...] in a time-sorted list that ends at or after t.
  function firstEndingAfter(list, t) {
    let lo = 0, hi = list.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (list[mid][1] < t) lo = mid + 1; else hi = mid;
    }
    return lo;
  }
  function stateName(run, i) { return i < 0 ? null : idx.states[run.trace.s[i]]; }

  function buildEventIndex() {
    const out = [];
    (S.truth.falls || []).forEach((f) => out.push({ t: f.t, label: `truth: ${f.type} (fall)`, kind: "truth" }));
    S.runs.forEach((r, k) => {
      if (r.missing) return;
      r.events.forEach((e) => { if (e.cls) out.push({ t: e.t, label: `${r.short}: ${e.kind}`, kind: e.cls, run: k }); });
    });
    out.sort((a, b) => a.t - b.t);
    return out;
  }

  // ------------------------------------------------------------------ overlay
  function sizeCanvas(c, cssW, cssH) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(cssW * dpr), h = Math.round(cssH * dpr);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  function label(ctx, txt, x, y, fg, bg, size, align) {
    ctx.font = `600 ${size || 12}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    const w = ctx.measureText(txt).width + 8, h = (size || 12) + 6;
    if (align === "right") x -= w;
    if (align === "center") x -= w / 2;
    ctx.fillStyle = bg;
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = fg;
    ctx.textBaseline = "top";
    ctx.fillText(txt, x + 4, y + 3);
    return w;
  }

  function drawOverlay() {
    const rect = $("vwrap").getBoundingClientRect();
    const ctx = sizeCanvas(overlay, rect.width, rect.height);
    ctx.clearRect(0, 0, rect.width, rect.height);
    if (!S.width) return;
    const sx = rect.width / S.width, sy = rect.height / S.height;
    const i = cur.frame - S.f0;
    // detections
    const D = S.detTag && S.dets[S.detTag];
    if (D && toggles.dets && D.frames[i]) {
      D.frames[i].forEach((d) => {
        const conf = d[4] / 100, cls = S.classes[d[5]] || "?";
        const low = conf < D.conf;
        if (low && !toggles.lowconf) return;
        const col = cls === "surfboard" ? R.css("--det-board") : R.css("--det-person");
        ctx.strokeStyle = col;
        ctx.lineWidth = low ? 1 : 1.5;
        ctx.setLineDash(low ? [4, 3] : []);
        ctx.globalAlpha = low ? 0.75 : 1;
        ctx.strokeRect(d[0] * sx, d[1] * sy, (d[2] - d[0]) * sx, (d[3] - d[1]) * sy);
        ctx.setLineDash([]);
        if (toggles.labels) {
          ctx.font = "11px ui-monospace, Menlo, monospace";
          const txt = `${cls === "surfboard" ? "board" : "person"} ${conf.toFixed(2)}`;
          ctx.fillStyle = "rgba(0,0,0,0.55)";
          const w = ctx.measureText(txt).width + 6;
          ctx.fillRect(d[0] * sx, d[3] * sy, w, 14);
          ctx.fillStyle = col;
          ctx.textBaseline = "top";
          ctx.fillText(txt, d[0] * sx + 3, d[3] * sy + 2);
        }
        ctx.globalAlpha = 1;
      });
    }
    // locked rider per run
    S.runs.forEach((r, k) => {
      if (r.missing || !r.trace || !toggles.rider) return;
      const ti = traceIdx(r, cur.t + 0.5 / S.fps);
      const b = ti >= 0 ? r.trace.b[ti] : null;
      if (!b) return;
      const col = OVERLAY_RUN[k % OVERLAY_RUN.length];
      ctx.lineWidth = 3.5;
      ctx.strokeStyle = "rgba(0,0,0,0.6)";
      ctx.strokeRect(b[0] * sx, b[1] * sy, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = col;
      ctx.strokeRect(b[0] * sx, b[1] * sy, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
      const id = r.trace.id[ti];
      label(ctx, `${S.runs.length > 1 ? r.short + " " : ""}rider${id != null ? " #" + id : ""}`,
        b[0] * sx - 1.25, Math.max(0, b[1] * sy - 19 - k * 19), "#000", col, 12);
    });
    // state badges
    if (toggles.badges) {
      let y = 10;
      S.runs.forEach((r, k) => {
        if (r.missing || !r.trace) return;
        const ti = traceIdx(r, cur.t + 0.5 / S.fps);
        const st = stateName(r, ti) || "no trace";
        const tst = ti >= 0 ? r.trace.tst[ti] : null;
        const present = ti >= 0 && r.trace.p[ti];
        const seen = ti < 0 ? "" : present ? "  ·  rider in view" : `  ·  rider not seen for ${(tst || 0).toFixed(2)} s`;
        const col = R.stateColor(st);
        ctx.font = "700 14px -apple-system, BlinkMacSystemFont, sans-serif";
        const txt = `${S.runs.length > 1 ? r.short + "  " : ""}${st.toUpperCase().replace("_", " ")}${seen}`;
        const w = ctx.measureText(txt).width + 34;
        ctx.fillStyle = "rgba(10,12,15,0.78)";
        ctx.fillRect(10, y, w, 26);
        ctx.fillStyle = col;
        ctx.fillRect(10, y, 6, 26);
        ctx.beginPath();
        ctx.arc(28, y + 13, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, 40, y + 13.5);
        y += 31;
      });
    }
    // truth fall marker
    if (toggles.truth) {
      (S.truth.falls || []).forEach((f) => {
        if (cur.t >= f.t && cur.t - f.t < 1.2) {
          label(ctx, `▼ TRUTH: ${f.type} at ${f.t.toFixed(2)} s`, 10, rect.height - 30, "#fff", "rgba(176,18,43,0.9)", 13);
        }
      });
    }
    // flashes
    if (toggles.flash) {
      // Below the state badges, so the banner never covers the rider in mid-frame.
      let ny = 10 + 31 * S.runs.filter((r) => !r.missing && r.trace).length + 4;
      S.runs.forEach((r, k) => {
        if (r.missing) return;
        r.events.forEach((e) => {
          const dt = cur.t - e.t;
          if (!e.cls || dt < -0.5 / S.fps || dt > 0.7) return;
          const alert = e.cls === "alert";
          const col = alert ? R.css("--st-rider_down") : R.css("--st-fall_suspected");
          const a = 1 - Math.max(0, dt) / 0.7;
          ctx.globalAlpha = 0.35 + 0.65 * a;
          ctx.lineWidth = alert ? 12 : 7;
          ctx.strokeStyle = col;
          ctx.strokeRect(ctx.lineWidth / 2, ctx.lineWidth / 2, rect.width - ctx.lineWidth, rect.height - ctx.lineWidth);
          const reason = e.meta && e.meta.reason ? ` (${e.meta.reason})` : "";
          const txt = alert ? `◆ ALERT: RIDER DOWN${reason}` : `▲ SUSPICION${reason}`;
          label(ctx, (S.runs.length > 1 ? r.short + "  " : "") + txt, rect.width / 2, ny, "#fff", col, alert ? 22 : 17, "center");
          ny += alert ? 36 : 30;
          ctx.globalAlpha = 1;
        });
      });
    }
    // clock
    label(ctx, `t ${cur.t.toFixed(2)} s  ·  frame ${cur.frame}`, rect.width - 10, rect.height - 28,
      "#fff", "rgba(10,12,15,0.7)", 12, "right");
  }

  // ------------------------------------------------------------------ zoom
  const zoomed = () => zoom < S.duration - 1e-6;
  // The zoomed window follows the playhead: centered while playing, and moved when a seek lands
  // outside its middle 90 % while paused (so a click inside the strip does not shift it).
  function updateView() {
    if (!zoomed()) { V = [0, S.duration]; return; }
    if (drag) { V = drag; return; }
    if (!video.paused || cur.t < vstart + 0.05 * zoom || cur.t > vstart + 0.95 * zoom) vstart = cur.t - zoom / 2;
    vstart = Math.max(0, Math.min(S.duration - zoom, vstart));
    V = [vstart, vstart + zoom];
  }
  const zoomName = (z) => (z === Infinity ? "all" : z < 60 ? `${z} s` : `${z / 60} min`);
  function zoomChoices() { return ZOOMS.filter((z) => z < S.duration - 1e-6).concat([Infinity]); }
  function renderZoom() {
    const zs = zoomChoices();
    $("tlbar").hidden = zs.length < 2;
    $("zooms").innerHTML = zs.map((z) =>
      `<button class="tbtn" type="button" data-z="${z}" aria-pressed="${z === zoom || (z === Infinity && !zoomed())}">${zoomName(z)}</button>`).join(" ");
    $("zooms").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setZoom(Number(b.dataset.z))));
  }
  function setZoom(z) {
    zoom = z;
    vstart = cur.t - zoom / 2;
    $("zooms").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", Number(b.dataset.z) === zoom || (b.dataset.z === "Infinity" && !zoomed())));
    drawAll();
  }
  function stepZoom(dir) {
    const zs = zoomChoices();
    const i = zs.findIndex((z) => z >= Math.min(zoom, S.duration) - 1e-6);
    const j = Math.max(0, Math.min(zs.length - 1, (i < 0 ? zs.length - 1 : i) + dir));
    if (zs[j] !== zoom) setZoom(zs[j]);
  }

  // ------------------------------------------------------------------ timeline
  const PAD_L = 74, PAD_R = 12;
  function tlLayout() {
    const lanes = 1 + S.runs.length;
    return { laneH: 26, gap: 6, top: 8, axis: 20, lanes, height: 8 + lanes * 32 + 20 };
  }
  function xOf(t, w, v) { v = v || V; return PAD_L + ((t - v[0]) / Math.max(v[1] - v[0], 0.01)) * (w - PAD_L - PAD_R); }
  function tOfX(x, w, v) { v = v || V; return v[0] + ((x - PAD_L) / (w - PAD_L - PAD_R)) * (v[1] - v[0]); }
  const inView = (t, pad) => t >= V[0] - (pad || 0) && t <= V[1] + (pad || 0);
  // What an alert turned out to be, for its marker color: on a fall, false alarm while riding,
  // or with nobody riding.
  function alertColor(e) {
    if (e.oc === "false_alarm") return R.css("--oc-false_alarm");
    if (e.oc === "nobody_riding") return R.css("--oc-nobody_riding");
    return R.css("--st-rider_down");
  }
  // Text labels in a run lane. The top and bottom rows overlap vertically in a 26 px lane, so all
  // labels share one list of taken x ranges and a label that would cover an earlier one is
  // skipped. Labels placed first win, so missed falls are placed before the alert labels.
  function laneLabeler(ctx) {
    const used = [];
    const place = (txt, x, y, bg, size, minX, maxX) => {
      ctx.font = `600 ${size}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
      const w = ctx.measureText(txt).width + 8;
      x = Math.max(minX, Math.min(x, maxX - w));
      if (used.some((u) => x < u[1] + 3 && x + w > u[0] - 3)) return false;
      used.push([x, x + w, txt, y, bg, size]);
      return true;
    };
    place.used = used;
    place.draw = () => used.forEach(([x, , txt, y, bg, size]) => label(ctx, txt, x, y, "#fff", bg, size));
    return place;
  }
  // Leftmost x in [a, b - tw] where a text of width tw covers none of the taken ranges, or null.
  function freeSpot(a, b, tw, taken) {
    let x = a;
    for (const [u0, u1] of taken) {
      if (x + tw <= u0 - 2) break;
      if (x < u1 + 2) x = Math.max(x, u1 + 2);
    }
    return x + tw <= b ? x : null;
  }

  function drawTimeline() {
    const L = tlLayout();
    const w = tl.clientWidth || 800;
    tl.style.height = L.height + "px";
    const ctx = sizeCanvas(tl, w, L.height);
    ctx.clearRect(0, 0, w, L.height);
    const text = R.css("--text"), muted = R.css("--muted"), panel2 = R.css("--panel-2");
    const x1max = w - PAD_R;
    const laneY = (k) => L.top + k * (L.laneH + L.gap);
    const axisY = laneY(L.lanes) - 2;
    // Lane backgrounds first, then the time grid, then every mark and label, so grid lines run
    // under the marks instead of through them.
    ctx.fillStyle = panel2;
    for (let k = 0; k < L.lanes; k++) ctx.fillRect(PAD_L, laneY(k), w - PAD_L - PAD_R, L.laneH);
    const span = V[1] - V[0], steps = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900];
    const maxTicks = (w - PAD_L) / (V[1] > 999 ? 90 : 70);
    const step = steps.find((s) => span / s <= maxTicks) || 900;
    const ticks = [];
    for (let t = Math.ceil((V[0] - 1e-6) / step) * step; t <= V[1] + 1e-6; t += step) ticks.push(t);
    ctx.strokeStyle = R.css("--border"); ctx.lineWidth = 1;
    ticks.forEach((t) => { const x = xOf(t, w); ctx.beginPath(); ctx.moveTo(x, L.top); ctx.lineTo(x, axisY + 3); ctx.stroke(); });
    ctx.font = "600 12px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textBaseline = "middle";
    // lane 0: truth
    let y = laneY(0);
    ctx.fillStyle = muted; ctx.fillText("Truth", 8, y + L.laneH / 2);
    ctx.save();
    ctx.beginPath(); ctx.rect(PAD_L, 0, w - PAD_L - PAD_R, L.height); ctx.clip();
    ctx.fillStyle = R.css("--truth-swim");
    (S.truth.swimming || []).forEach(([a, b]) => { if (b >= V[0] && a <= V[1]) ctx.fillRect(xOf(a, w), y + L.laneH * 0.55, Math.max(1, xOf(b, w) - xOf(a, w)), L.laneH * 0.45); });
    ctx.fillStyle = R.css("--truth-ride");
    (S.truth.riding || []).forEach(([a, b]) => {
      if (b < V[0] || a > V[1]) return;
      ctx.fillRect(xOf(a, w), y, Math.max(1, xOf(b, w) - xOf(a, w)), L.laneH * 0.55);
      const xa = Math.max(xOf(a, w), PAD_L), xb = Math.min(xOf(b, w), x1max);
      if (xb - xa > 50) { ctx.fillStyle = text; ctx.font = "11px sans-serif"; ctx.fillText("riding", xa + 4, y + 8); ctx.fillStyle = R.css("--truth-ride"); }
    });
    let lastRight = -1e9;
    (S.truth.falls || []).forEach((f) => {
      if (!inView(f.t, 1)) return;
      const x = xOf(f.t, w);
      ctx.fillStyle = R.css("--truth-fall");
      ctx.fillRect(x - 1, y, 2, L.laneH);
      ctx.beginPath(); ctx.moveTo(x - 6, y); ctx.lineTo(x + 6, y); ctx.lineTo(x, y + 10); ctx.closePath(); ctx.fill();
      ctx.font = "700 11px sans-serif";
      const tw = ctx.measureText(f.type).width;
      const tx = x + 5 + tw > x1max ? x - 5 - tw : x + 5;
      if (tx > lastRight + 4) { ctx.fillText(f.type, tx, y + L.laneH - 7); lastRight = tx + tw; }
    });
    ctx.restore();
    // run lanes
    S.runs.forEach((r, k) => {
      y = laneY(k + 1);
      ctx.font = "600 12px -apple-system, sans-serif";
      ctx.textBaseline = "middle";  // label() leaves it at "top" after the lane above
      ctx.fillStyle = R.runColor(k); ctx.fillRect(8, y + 6, 14, 14);
      ctx.fillStyle = muted; ctx.fillText(`Run ${r.short}`, 27, y + L.laneH / 2);
      if (r.missing) { ctx.fillStyle = muted; ctx.fillText("not in this run", PAD_L + 6, y + L.laneH / 2); return; }
      // Place the failure labels and find the markers first, so state abbreviations can move
      // or skip where a label or marker would cover them.
      const marks = [];
      r.events.forEach((e) => {
        if (e.cls && inView(e.t)) marks.push([e, xOf(e.t, w)]);
      });
      const lab = laneLabeler(ctx);
      r.missedT.forEach((t) => {
        if (inView(t)) lab("✕ MISSED", xOf(t, w) + 2, y + L.laneH - 15, R.css("--oc-missed"), 10, PAD_L, x1max);
      });
      const tops = r.rec.false_alarms.map((fa) => [fa.t, "! FALSE ALARM", "--oc-false_alarm"])
        .concat((r.rec.nobody_riding || []).map((a) => [a.t, "○ NOBODY RIDING", "--oc-nobody_riding"]))
        .sort((a, b) => a[0] - b[0]);
      tops.forEach(([t, txt, col]) => {
        if (inView(t)) lab(txt, xOf(t, w) + 8, y + 1, R.css(col), 10, PAD_L, x1max);
      });
      const taken = lab.used.map((u) => [u[0], u[1]])
        .concat(marks.map(([e, x]) => (e.cls === "alert" ? [x - 8, x + 8] : [x - 6, x + 6])))
        .sort((a, b) => a[0] - b[0]);
      ctx.save();
      ctx.beginPath(); ctx.rect(PAD_L, 0, w - PAD_L - PAD_R, L.height); ctx.clip();
      if (r.bands) {
        ctx.textBaseline = "middle";
        for (let i = firstEndingAfter(r.bands, V[0]); i < r.bands.length && r.bands[i][0] <= V[1]; i++) {
          const [t0, t1, si] = r.bands[i];
          const st = idx.states[si];
          const x0 = Math.max(xOf(t0, w), PAD_L - 1), xe = Math.min(xOf(t1, w), x1max + 1);
          ctx.fillStyle = R.stateColor(st);
          ctx.globalAlpha = st === "idle" ? 0.45 : 0.9;
          ctx.fillRect(x0, y + 3, Math.max(0.8, xe - x0), L.laneH - 6);
          ctx.globalAlpha = 1;
          const ab = R.STATE_ABBR[st] || st;
          ctx.font = "600 10px sans-serif";
          const tw = ctx.measureText(ab).width;
          if (xe - x0 <= tw + 6) continue;
          const ax = freeSpot(x0 + 3, xe - 3, tw, taken);
          if (ax !== null) { ctx.fillStyle = "#fff"; ctx.fillText(ab, ax, y + L.laneH / 2); }
        }
      }
      ctx.restore();
      // suspicion: hollow triangle. alert: filled diamond with outline, colored by what it turned out to be.
      ctx.lineWidth = 2;
      marks.forEach(([e, x]) => {
        if (e.cls === "alert") {
          ctx.fillStyle = alertColor(e); ctx.strokeStyle = text;
          ctx.beginPath(); ctx.moveTo(x, y - 3); ctx.lineTo(x + 7, y + L.laneH / 2); ctx.lineTo(x, y + L.laneH + 3); ctx.lineTo(x - 7, y + L.laneH / 2); ctx.closePath();
          ctx.fill(); ctx.stroke();
        } else {
          ctx.strokeStyle = text; ctx.fillStyle = R.css("--panel");
          ctx.beginPath(); ctx.moveTo(x, y + 2); ctx.lineTo(x + 5, y + 11); ctx.lineTo(x - 5, y + 11); ctx.closePath();
          ctx.fill(); ctx.stroke();
        }
      });
      // failures written in the lane, on top of the marks
      lab.draw();
    });
    // axis labels (the tick lines were drawn under the lanes)
    y = axisY;
    ctx.fillStyle = muted; ctx.font = "11px sans-serif";
    ctx.textBaseline = "top";
    ticks.forEach((t) => {
      const x = xOf(t, w);
      const s = `${+t.toFixed(1)}s`;
      const lw = ctx.measureText(s).width;
      ctx.fillText(s, Math.min(Math.max(x - 8, PAD_L - 8), w - lw - 2), y + 5);
    });
    // cursor
    const cx = xOf(cur.t, w);
    ctx.strokeStyle = text; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx, 2); ctx.lineTo(cx, y + 2); ctx.stroke();
  }

  // ------------------------------------------------------------------ overview strip (zoomed only)
  // The whole segment at a glance with the zoom window marked. Its static part is drawn once into
  // an offscreen canvas per size and theme, then copied each frame.
  let ovCache = { key: null, canvas: null };
  function ovLayout() {
    const lane = 12, gap = 4, top = 5;
    return { lane, gap, top, height: top + (1 + S.runs.length) * (lane + gap) + 4 };
  }
  function ovStatic(w, L) {
    const dpr = window.devicePixelRatio || 1;
    const key = [w, L.height, dpr, document.documentElement.getAttribute("data-theme") || "",
      matchMedia("(prefers-color-scheme: dark)").matches].join("|");
    if (ovCache.key === key) return ovCache.canvas;
    const c = document.createElement("canvas");
    const ctx = sizeCanvas(c, w, L.height);
    const full = [0, S.duration];
    const x = (t) => xOf(t, w, full);
    const muted = R.css("--muted"), panel2 = R.css("--panel-2");
    ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textBaseline = "middle";
    const laneY = (k) => L.top + k * (L.lane + L.gap);
    let y = laneY(0);
    ctx.fillStyle = muted; ctx.fillText("Truth", 8, y + L.lane / 2);
    ctx.fillStyle = panel2; ctx.fillRect(PAD_L, y, w - PAD_L - PAD_R, L.lane);
    ctx.fillStyle = R.css("--truth-ride");
    (S.truth.riding || []).forEach(([a, b]) => ctx.fillRect(x(a), y, Math.max(1, x(b) - x(a)), L.lane));
    ctx.fillStyle = R.css("--truth-fall");
    (S.truth.falls || []).forEach((f) => ctx.fillRect(x(f.t) - 1, y, 2, L.lane));
    S.runs.forEach((r, k) => {
      y = laneY(k + 1);
      ctx.fillStyle = muted; ctx.fillText(`Run ${r.short}`, 8, y + L.lane / 2);
      ctx.fillStyle = panel2; ctx.fillRect(PAD_L, y, w - PAD_L - PAD_R, L.lane);
      if (r.missing) return;
      // State bands merged per pixel: each pixel column takes the color of the state that covers most of it.
      if (r.bands) {
        const cols = new Map();
        r.bands.forEach(([t0, t1, si]) => {
          for (let px = Math.floor(x(t0)); px <= Math.floor(x(t1)); px++) {
            const a = Math.max(t0, tOfX(px, w, full)), b = Math.min(t1, tOfX(px + 1, w, full));
            if (b <= a) continue;
            const m = cols.get(px) || {};
            m[si] = (m[si] || 0) + (b - a);
            cols.set(px, m);
          }
        });
        cols.forEach((m, px) => {
          let best = null, bv = -1;
          Object.keys(m).forEach((si) => { if (m[si] > bv) { bv = m[si]; best = si; } });
          const st = idx.states[best];
          ctx.fillStyle = R.stateColor(st);
          ctx.globalAlpha = st === "idle" ? 0.45 : 0.9;
          ctx.fillRect(px, y + 1, 1, L.lane - 2);
        });
        ctx.globalAlpha = 1;
      }
      r.events.forEach((e) => {
        if (e.cls !== "alert") return;
        ctx.fillStyle = alertColor(e);
        ctx.fillRect(x(e.t) - 1, y - 1, 2.5, L.lane + 2);
      });
      ctx.fillStyle = R.css("--oc-missed");
      ctx.font = "800 10px sans-serif";
      ctx.textAlign = "center";
      r.missedT.forEach((t) => ctx.fillText("✕", x(t), y + L.lane / 2 + 1));
      ctx.textAlign = "left";
    });
    ovCache = { key, canvas: c };
    return c;
  }
  function drawOverview() {
    if (!zoomed()) { ovc.hidden = true; return; }
    ovc.hidden = false;
    const L = ovLayout();
    const w = ovc.clientWidth || 800;
    ovc.style.height = L.height + "px";
    const ctx = sizeCanvas(ovc, w, L.height);
    ctx.clearRect(0, 0, w, L.height);
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(ovStatic(w, L), 0, 0);
    ctx.restore();
    const full = [0, S.duration];
    const x0 = xOf(V[0], w, full), x1 = Math.max(x0 + 3, xOf(V[1], w, full));
    ctx.fillStyle = R.css("--text");
    ctx.globalAlpha = 0.12;
    ctx.fillRect(x0, 1, x1 - x0, L.height - 2);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = R.css("--text"); ctx.lineWidth = 1.5;
    ctx.strokeRect(x0, 1, x1 - x0, L.height - 2);
    const cx = xOf(cur.t, w, full);
    ctx.strokeStyle = R.css("--accent"); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, L.height); ctx.stroke();
  }

  // ------------------------------------------------------------------ chart
  function drawChart() {
    const H = 120 + 12 * S.runs.length;
    const w = chart.clientWidth || 800;
    chart.style.height = H + "px";
    const ctx = sizeCanvas(chart, w, H);
    ctx.clearRect(0, 0, w, H);
    const muted = R.css("--muted"), text = R.css("--text");
    const top = 10, plotH = 90, stripY = top + plotH + 8, plotW = w - PAD_L - PAD_R;
    const maxH = S.maxH;
    ctx.font = "11px sans-serif"; ctx.fillStyle = muted; ctx.textBaseline = "middle";
    ctx.fillText("box height", 8, top + 40);
    ctx.fillText("(of frame)", 8, top + 54);
    ctx.textAlign = "right";
    ctx.fillText(maxH.toFixed(2), PAD_L - 5, top + 6);
    ctx.fillText("0", PAD_L - 5, top + plotH - 4);
    ctx.textAlign = "left";
    ctx.strokeStyle = R.css("--border"); ctx.lineWidth = 1;
    ctx.strokeRect(PAD_L, top, plotW, plotH);
    ctx.save();
    ctx.beginPath(); ctx.rect(PAD_L, 0, plotW, H); ctx.clip();
    // truth riding shading
    ctx.fillStyle = R.css("--truth-ride"); ctx.globalAlpha = 0.18;
    (S.truth.riding || []).forEach(([a, b]) => { if (b >= V[0] && a <= V[1]) ctx.fillRect(xOf(a, w), top, xOf(b, w) - xOf(a, w), plotH); });
    ctx.globalAlpha = 1;
    const dashes = [[], [6, 4], [2, 3], [10, 3, 2, 3]];
    const yOf = (v) => top + plotH - (v / maxH) * plotH;
    S.runs.forEach((r, k) => {
      if (!r.trace) return;
      const ts = r.trace.t, hs = r.trace.h, ps = r.trace.p;
      const i0 = Math.max(0, traceIdx(r, V[0])), i1 = Math.min(ts.length - 1, traceIdx(r, V[1]) + 1);
      ctx.strokeStyle = R.runColor(k); ctx.lineWidth = 1.6; ctx.setLineDash(dashes[k % 4]);
      ctx.beginPath();
      let pen = false;
      if (i1 - i0 > plotW * 2) {
        // Many rows per pixel: draw the min-max envelope of each pixel column instead of every row.
        let col = null, lo = Infinity, hi = -Infinity;
        const flush = () => {
          if (col === null) return;
          if (lo <= hi) {
            const x = PAD_L + col + 0.5;
            if (pen) ctx.lineTo(x, yOf(hi)); else ctx.moveTo(x, yOf(hi));
            ctx.lineTo(x, yOf(lo));
            pen = true;
          } else pen = false;
          lo = Infinity; hi = -Infinity;
        };
        for (let i = i0; i <= i1; i++) {
          const c = Math.floor(xOf(ts[i], w) - PAD_L);
          if (c !== col) { flush(); col = c; }
          const v = hs[i];
          if (v != null && ps[i]) { if (v < lo) lo = v; if (v > hi) hi = v; }
        }
        flush();
      } else {
        for (let i = i0; i <= i1; i++) {
          const v = hs[i];
          if (v == null || !ps[i]) { pen = false; continue; }
          const x = xOf(ts[i], w), yy = yOf(v);
          if (pen) ctx.lineTo(x, yy); else ctx.moveTo(x, yy);
          pen = true;
        }
      }
      ctx.stroke(); ctx.setLineDash([]);
      // presence strip: solid = rider box present, empty = missing
      const y = stripY + k * 12;
      ctx.fillStyle = R.runColor(k);
      for (let i = firstEndingAfter(r.seen, V[0]); i < r.seen.length && r.seen[i][0] <= V[1]; i++) {
        const [a, b] = r.seen[i];
        ctx.fillRect(xOf(a, w), y, Math.max(0.6, xOf(b, w) - xOf(a, w)), 8);
      }
    });
    (S.truth.falls || []).forEach((f) => {
      if (!inView(f.t)) return;
      ctx.strokeStyle = R.css("--truth-fall"); ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(xOf(f.t, w), top); ctx.lineTo(xOf(f.t, w), H - 2); ctx.stroke(); ctx.setLineDash([]);
    });
    ctx.restore();
    S.runs.forEach((r, k) => {
      if (!r.trace) return;
      const y = stripY + k * 12;
      ctx.fillStyle = muted; ctx.fillText(`${r.short} rider seen`, 8, y + 4);
      ctx.strokeStyle = R.css("--border"); ctx.strokeRect(PAD_L, y, plotW, 8);
    });
    const cx = xOf(cur.t, w);
    ctx.strokeStyle = text; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx, top); ctx.lineTo(cx, H - 2); ctx.stroke();
  }

  // ------------------------------------------------------------------ side panels
  function renderLive() {
    $("live").innerHTML = S.runs.map((r, k) => {
      if (r.missing) return `<div>${R.runTag(k, r.short)} <span class="muted">not in this run</span></div>`;
      const ti = r.trace ? traceIdx(r, cur.t + 0.5 / S.fps) : -1;
      const st = ti >= 0 ? stateName(r, ti) : null;
      const g = (key, nd) => (ti >= 0 && r.trace[key][ti] != null ? Number(r.trace[key][ti]).toFixed(nd) : "n/a");
      const tst = ti >= 0 ? r.trace.tst[ti] : null;
      const seen = ti < 0 ? "n/a" : r.trace.p[ti] ? "in view" : `not seen for ${(tst || 0).toFixed(2)} s`;
      return `<div><div style="display:flex;gap:8px;align-items:center;margin-bottom:4px">${R.runTag(k, r.short)}
        <span class="muted small" title="${R.esc(r.name)}">${R.esc(r.name)}</span></div>
        <div class="liverun"><span class="muted">state</span><span>${st ? `<span class="badge" style="color:${R.stateColor(st)}"><span class="dot"></span>${R.esc(st.replace("_", " "))}</span>` : "no trace"}</span>
        <span class="muted">rider</span><span>${seen}${ti >= 0 && r.trace.id[ti] != null ? ` &middot; track #${r.trace.id[ti]}` : ""}</span>
        <span class="muted">box height</span><span>${g("h", 3)} of frame</span>
        <span class="muted">upright / water conf</span><span>${g("up", 2)} / ${g("sw", 2)}</span></div></div>`;
    }).join("");
    $("clock").textContent = `${cur.t.toFixed(2)} / ${S.duration.toFixed(2)} s · frame ${cur.frame} · ${video.playbackRate}x`;
  }

  // "What to look at": one collapsible group per kind (the build sets the order and which start
  // open). "next failure" walks the failure groups in that order.
  let walk = [];
  let walkPos = -1;
  function renderItems() {
    // Every build copies this script and writes the segment files with groups together.
    const groups = S.groups || [];
    walk = [];
    groups.forEach((g, gi) => { if (g.failure) g.items.forEach((ref, j) => walk.push([gi, j])); });
    $("failnav").hidden = !walk.length;
    if (!groups.length) { $("items").innerHTML = '<p class="muted small">Nothing went wrong here and there are no falls.</p>'; return; }
    const multi = S.runs.length > 1;
    $("items").innerHTML = groups.map((g, gi) =>
      `<details class="igroup" data-g="${gi}" data-code="${g.code}" ${g.open ? "open" : ""}><summary><span class="chip ${g.code}">` +
      `<span class="g" aria-hidden="true">${R.OUTCOME_GLYPH[g.code] || "•"}</span>${R.esc(g.label)}</span><span class="n">${g.n}</span></summary>` +
      g.items.map(([k, i], j) => {
        const r = S.runs[k], it = r.items[i];
        return `<button class="item" type="button" data-t="${it.t_event}" data-g="${gi}" data-j="${j}">${multi ? R.runTag(k, r.short) + " " : ""}` +
          `<span class="when">${it.t.toFixed(2)} s</span>${R.esc(it.text)}</button>`;
      }).join("") + "</details>").join("");
    $("items").querySelectorAll(".item").forEach((b) => b.addEventListener("click", () => {
      walkPos = walk.findIndex(([gi, j]) => gi === Number(b.dataset.g) && j === Number(b.dataset.j));
      markItem(b);
      updateFailCount();
      seekSegT(Math.max(0, Number(b.dataset.t) - 2));
    }));
    updateFailCount();
  }
  function markItem(b) {
    $("items").querySelectorAll(".item.cur").forEach((x) => x.classList.remove("cur"));
    if (!b) return;
    b.classList.add("cur");
    const det = b.closest("details");
    if (det && !det.open) det.open = true;
    const box = $("items");
    if (b.offsetTop < box.scrollTop || b.offsetTop + b.offsetHeight > box.scrollTop + box.clientHeight) {
      box.scrollTop = Math.max(0, b.offsetTop - 40);
    }
  }
  function updateFailCount() {
    const n = walk.length;
    $("failpos").textContent = !n ? "" : walkPos >= 0 ? `${walkPos + 1} of ${n}` : `${n} failure${n > 1 ? "s" : ""}`;
  }
  function stepFailure(dir) {
    if (!walk.length) return;
    walkPos = walkPos < 0 ? (dir > 0 ? 0 : walk.length - 1) : (walkPos + dir + walk.length) % walk.length;
    const [gi, j] = walk[walkPos];
    const b = $("items").querySelector(`.item[data-g="${gi}"][data-j="${j}"]`);
    markItem(b);
    updateFailCount();
    if (b) seekSegT(Math.max(0, Number(b.dataset.t) - 2));
  }

  const OC_TEXT = { false_alarm: "false alarm while riding", nobody_riding: "nobody riding", caught: "on a fall", late: "late, on a fall" };
  function renderEvents() {
    const ev = [];
    S.runs.forEach((r, k) => { if (!r.missing) r.events.forEach((e) => ev.push({ e, k, r })); });
    (S.truth.falls || []).forEach((f) => ev.push({ e: { t: f.t, kind: "TRUTH " + f.type, cls: "truth", meta: {} }, k: -1 }));
    ev.sort((a, b) => a.e.t - b.e.t);
    $("events").innerHTML = ev.map(({ e, k, r }) => {
      const reason = e.meta && e.meta.reason ? ` (${e.meta.reason})` : "";
      const who = k < 0 ? '<span class="chip missed" style="font-size:11px">truth</span>' : (S.runs.length > 1 ? R.runTag(k, r.short) : "");
      const sym = e.cls === "alert" ? "◆ " : e.cls === "suspicion" ? "△ " : "";
      const oc = e.oc && OC_TEXT[e.oc] ? ` <span class="evoc ${e.oc}">${OC_TEXT[e.oc]}</span>` : "";
      return `<button class="ev ${e.cls || ""}" type="button" data-t="${e.t}"><span class="mono">${e.t.toFixed(2)}s</span> ${who} ${sym}${R.esc(e.kind)}${R.esc(reason)}${oc}</button>`;
    }).join("") || '<p class="muted small">No events.</p>';
    $("events").querySelectorAll(".ev").forEach((b) => b.addEventListener("click", () => seekSegT(Math.max(0, Number(b.dataset.t) - 2))));
  }

  function renderToggles() {
    const names = { dets: "Detections", lowconf: "Low-confidence boxes (dashed)", labels: "Confidence labels",
      rider: "Locked rider box", badges: "State badge", flash: "Suspicion / alert flash", truth: "Truth fall marker" };
    const sw = (c, dash) => `<span class="sw" style="display:inline-block;width:14px;height:10px;border:2px ${dash ? "dashed" : "solid"} ${c}"></span>`;
    const keyFor = {
      dets: sw("#00a3d9") + " person " + sw("#f2c200") + " board",
      lowconf: sw("#00a3d9", true),
      rider: S.runs.map((r, k) => sw(OVERLAY_RUN[k % OVERLAY_RUN.length]) + (S.runs.length > 1 ? " " + r.short : "")).join(" "),
    };
    $("toggles").innerHTML = Object.keys(names).map((k) =>
      `<label><input type="checkbox" data-k="${k}" ${toggles[k] ? "checked" : ""}> <span>${names[k]}${keyFor[k] ? "<br>" + keyFor[k] : ""}</span></label>`).join("");
    $("toggles").querySelectorAll("input").forEach((c) => c.addEventListener("change", () => {
      toggles[c.dataset.k] = c.checked;
      try { localStorage.setItem("review-toggles", JSON.stringify(toggles)); } catch (e) { /* storage blocked */ }
      drawOverlay();
    }));
  }

  function renderSpeeds() {
    $("speeds").innerHTML = Object.entries(SPEEDS).map(([k, v]) =>
      `<button class="tbtn" type="button" data-s="${v}" title="Speed ${v}x (key ${k})" aria-pressed="${v === 1}">${v}x</button>`).join(" ");
    $("speeds").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setSpeed(Number(b.dataset.s))));
  }
  function setSpeed(v) {
    video.playbackRate = v;
    $("speeds").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", Number(b.dataset.s) === v));
    renderLive();
  }

  function renderKeys() {
    const keys = [["space", "play / pause"], ["← →", "one frame back / forward"], ["[  ]", "previous / next event (lands 1 s before)"],
      ["f  F", "next / previous failure in this segment"], ["1-4", "speed 0.25x, 0.5x, 1x, 2x"], ["p  n", "previous / next segment"],
      ["click", "timeline or chart to seek"]];
    if (zoomChoices().length > 1) keys.push(["-  +", "zoom the timeline out / in"]);
    $("keys").innerHTML = keys.map(([k, d]) => `<span>${k.split(" ").filter(Boolean).map((x) => `<kbd>${x}</kbd>`).join(" ")}</span><span>${d}</span>`).join("");
  }

  function renderLegend() {
    const sw = (c, txt) => `<span><span class="sw" style="background:${c}"></span>${txt}</span>`;
    const dia = (c, txt) => `<span><span style="color:${c}">◆</span> ${txt}</span>`;
    const seen = new Set();
    S.runs.forEach((r) => r.bands && r.bands.forEach((b) => seen.add(idx.states[b[2]])));
    const oc = new Set();
    S.runs.forEach((r) => !r.missing && r.events.forEach((e) => e.cls === "alert" && oc.add(e.oc || "caught")));
    $("legend").innerHTML = sw("var(--truth-ride)", "truth: riding") +
      ((S.truth.swimming || []).length ? sw("var(--truth-swim)", "truth: swimming") : "") +
      "<span>▼ truth fall</span><span>△ suspicion</span>" +
      ((oc.has("caught") || oc.has("late")) ? dia("var(--st-rider_down)", "alert on a fall") : "") +
      (oc.has("false_alarm") ? dia("var(--oc-false_alarm)", "false alarm while riding") : "") +
      (oc.has("nobody_riding") ? dia("var(--oc-nobody_riding)", "alert with nobody riding") : "") +
      [...seen].map((s) => sw(R.stateColor(s), (R.STATE_ABBR[s] || s) + " = " + s.replace("_", " "))).join("");
    $("chartlegend").innerHTML = S.runs.map((r, k) => `<span><span class="sw" style="background:${R.runColor(k)}"></span>run ${r.short}: ${["solid", "dashed", "dotted", "dash-dot"][k % 4]} line</span>`).join("") +
      "<span>gaps in the line and the strip = rider box missing</span><span>shaded = truth riding</span>";
  }

  // ------------------------------------------------------------------ input
  // [ and ] step through events in order. Each jump lands EVENT_LEAD s before the event so
  // pressing play shows it happen. A pointer remembers the last event so close events are not skipped.
  const EVENT_LEAD = 1.0;
  let evPtr = { i: -1, frame: null };
  function jumpEvent(dir) {
    const ev = S.allEvents;
    if (!ev.length) return;
    let i;
    if (evPtr.frame === cur.frame) i = evPtr.i + dir;
    else if (dir > 0) i = ev.findIndex((x) => x.t > cur.t + 1e-3);
    else i = ev.map((x) => x.t < cur.t - 1e-3).lastIndexOf(true);
    if (i < 0 || i >= ev.length) return;
    seekSegT(Math.max(0, ev[i].t - EVENT_LEAD));
    evPtr = { i, frame: cur.frame };
  }
  function bindUI() {
    $("play").addEventListener("click", () => (video.paused ? video.play().catch(() => {}) : video.pause()));
    $("prevf").addEventListener("click", () => { video.pause(); seekFrame(cur.frame - 1); });
    $("nextf").addEventListener("click", () => { video.pause(); seekFrame(cur.frame + 1); });
    $("preve").addEventListener("click", () => jumpEvent(-1));
    $("nexte").addEventListener("click", () => jumpEvent(1));
    $("prevfail").addEventListener("click", () => stepFailure(-1));
    $("nextfail").addEventListener("click", () => stepFailure(1));
    // The zoomed strip and the chart seek inside the window shown when the pointer went down,
    // so the window holds still under a drag. The overview strip always maps the whole segment.
    // Clicks are measured inside the border with the same width the strips are drawn at
    // (clientWidth), so a click lands on the time drawn under the pointer.
    [tl, chart, ovc].forEach((c) => {
      let down = false;
      const h = (ev) => {
        const r = c.getBoundingClientRect();
        const x = ev.clientX - r.left - c.clientLeft;
        const t = tOfX(x, c.clientWidth || 800, c === ovc ? [0, S.duration] : V);
        seekSegT(Math.max(0, Math.min(S.duration, t)));
      };
      c.addEventListener("pointerdown", (e) => {
        down = true;
        if (c !== ovc && zoomed()) drag = V.slice();
        c.setPointerCapture(e.pointerId);
        h(e);
      });
      c.addEventListener("pointermove", (e) => { if (down) h(e); });
      const up = () => { down = false; drag = null; };
      c.addEventListener("pointerup", up);
      c.addEventListener("pointercancel", up);
    });
    document.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === " ") { e.preventDefault(); video.paused ? video.play().catch(() => {}) : video.pause(); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); video.pause(); seekFrame(cur.frame - 1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); video.pause(); seekFrame(cur.frame + 1); }
      else if (e.key === "[") jumpEvent(-1);
      else if (e.key === "]") jumpEvent(1);
      else if (e.key === "f") stepFailure(1);
      else if (e.key === "F") stepFailure(-1);
      else if (e.key === "-" || e.key === "_") stepZoom(1);
      else if (e.key === "=" || e.key === "+") stepZoom(-1);
      else if (SPEEDS[e.key]) setSpeed(SPEEDS[e.key]);
      else if (e.key === "n" && R.navRows.next) location.href = "player.html?seg=" + encodeURIComponent(R.navRows.next.id);
      else if (e.key === "p" && R.navRows.prev) location.href = "player.html?seg=" + encodeURIComponent(R.navRows.prev.id);
    });
    window.addEventListener("resize", () => { fitStage(); drawAll(); });
    window.addEventListener("themechange", () => { renderLegend(); drawAll(); });
    if (window.ResizeObserver) new ResizeObserver(() => drawAll()).observe($("vwrap"));
  }

  let lastLive = 0;
  function drawAll() {
    if (!S) return;
    updateView();
    drawOverlay();
    drawOverview();
    drawTimeline();
    drawChart();
    if (zoomed()) $("zoominfo").textContent = `showing ${V[0].toFixed(1)} to ${V[1].toFixed(1)} s of ${S.duration.toFixed(0)} s (the box on the whole-segment strip below)`;
    else $("zoominfo").textContent = "";
    const now = performance.now();
    if (video.paused || now - lastLive > 120) { renderLive(); lastLive = now; }
    document.body.dataset.frame = cur.frame;
    document.body.dataset.segT = cur.t.toFixed(3);
  }
})();
