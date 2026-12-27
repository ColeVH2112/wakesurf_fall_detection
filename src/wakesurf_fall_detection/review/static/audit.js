/* Label audit page: check each ground-truth label against the video. No system output is shown. */
(function () {
  "use strict";
  const R = window.REVIEW;
  const D = R.data.audit;
  const $ = (id) => document.getElementById(id);
  R.initTheme();
  if (!D) {
    $("framebar").textContent = "data/audit.js did not load. Rebuild the page with the audit command.";
    return;
  }

  // ------------------------------------------------------------------ data
  const B = D.build;
  const SEGS = D.segments;
  const ITEMS = D.items;
  const STORE_KEY = "label-audit:" + B.id;
  const PREFIX = "label-audit:";
  const segByKey = new Map(SEGS.map((s, i) => [s.key, i]));
  const itemsOfSeg = SEGS.map(() => []);
  ITEMS.forEach((it, i) => itemsOfSeg[it.seg].push(i));
  const KIND_WORD = { fall: "fall", ride_end: "ride end", ride_start: "ride start" };
  const KIND_TEXT = { fall: "fall", ride_end: "ride end with no fall", ride_start: "ride start" };
  const VERDICTS = ["correct", "not_as_labeled", "time_off", "wrong_type", "not_sure"];
  const GLYPH = { correct: "✓", not_as_labeled: "✕", time_off: "◷", wrong_type: "⇄", not_sure: "?" };
  const SPEEDS = { check: [0.25, 0.5, 1], skim: [1, 2, 4, 8, 16] };
  function vtext(code, kind) {
    switch (code) {
      case "correct": return "correct";
      case "not_as_labeled":
        return kind === "fall" ? "not a fall" : kind === "ride_start" ? "not a ride start" : "not what the label says";
      case "time_off": return "time is off";
      case "wrong_type": return kind === "ride_end" ? "it is a fall" : "wrong type";
      case "not_sure": return "not sure";
      default: return "unchecked";
    }
  }
  const allowed = (code, kind) => !(code === "wrong_type" && kind === "ride_start");
  const iso = () => new Date().toISOString();
  const r3 = (v) => Math.round(v * 1000) / 1000;
  const esc = R.esc;

  // ------------------------------------------------------------------ storage
  // Work is kept in localStorage under a key for this build. Every record carries the time it
  // was last changed, and a cleared verdict or a removed mark keeps the time it was removed.
  // So two open tabs, or an import, are combined record by record (the newest change wins)
  // instead of one copy overwriting the other.
  let storageOK = true;
  const ts = (x) => (x ? Date.parse(x) || 0 : 0);
  // The newer of two timestamps. Equal times are settled by the text, so every tab agrees.
  const later = (a, b) => (ts(a) !== ts(b) ? (ts(a) > ts(b) ? a : b) : String(a || "") >= String(b || "") ? a : b);
  const VPART = ["verdict", "set_at", "cleared_at", "corrected_frame", "corrected_t", "corrected_type"];
  const vStamp = (r) => Math.max(ts(r && r.set_at), ts(r && r.cleared_at));
  const mStamp = (m) => Math.max(ts(m.added_at), ts(m.moved_at), ts(m.note_at), ts(m.removed_at));
  function blankStore() {
    return {
      build_id: B.id, built_at: B.built_at, labels: B.labels, v: {}, missing: [], skimmed: {}, unskimmed: {}, unmatched: [],
      settings: { advance: true, starts: false, loop: false, mode: "check", ds: "all", kind: "all", status: "all",
        speed_check: 1, speed_skim: 4, last_item: null, last_seg: null, merged: {} },
      last_export: null, dirty_at: null, saved_at: null,
    };
  }
  function readRaw(key) {
    try {
      return localStorage.getItem(key);
    } catch (e) {
      storageOK = false;
      return null;
    }
  }
  function parse(raw) {
    try { return raw ? JSON.parse(raw) : null; } catch (e) { return null; }
  }
  function normalize(s) {
    const b = blankStore();
    if (!s || typeof s !== "object") return b;
    Object.keys(b).forEach((k) => { if (s[k] !== undefined && k !== "settings") b[k] = s[k]; });
    b.settings = Object.assign(b.settings, s.settings || {});
    if (!b.dirty_at && s.changes_since_export > 0) b.dirty_at = s.saved_at || null; // written by an earlier page version
    if (!s.labels) b.labels = null; // an earlier page version did not record its label files
    return b;
  }
  // Deterministic JSON (sorted keys and lists), to tell whether two copies hold the same work.
  function stable(x) {
    if (Array.isArray(x)) return x.map(stable);
    if (x && typeof x === "object") {
      const o = {};
      Object.keys(x).sort().forEach((k) => { if (x[k] !== undefined) o[k] = stable(x[k]); });
      return o;
    }
    return x;
  }
  function canon(s) {
    const missing = s.missing.slice().sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
    const unmatched = s.unmatched.map((u) => JSON.stringify(stable(u))).sort();
    return JSON.stringify(stable({ v: s.v, missing, skimmed: s.skimmed, unskimmed: s.unskimmed, unmatched, last_export: s.last_export, dirty_at: s.dirty_at }));
  }
  const partOf = (r, keys) => JSON.stringify(stable(keys.reduce((o, k) => { o[k] = r[k]; return o; }, {})));
  function mergeRecord(a, b) {
    if (!a) return Object.assign({}, b);
    if (!b) return a;
    const out = Object.assign({}, a);
    const va = vStamp(a);
    const vb = vStamp(b);
    if (vb > va || (vb === va && partOf(b, VPART) > partOf(a, VPART))) {
      VPART.forEach((k) => { if (b[k] !== undefined) out[k] = b[k]; else delete out[k]; });
    }
    const na = ts(a.note_at);
    const nb = ts(b.note_at);
    if (nb > na || (nb === na && partOf(b, ["note", "note_at"]) > partOf(a, ["note", "note_at"]))) {
      out.note = b.note;
      out.note_at = b.note_at;
    }
    if (b.label && (!a.label || JSON.stringify(stable(b.label)) > JSON.stringify(stable(a.label)))) out.label = b.label;
    return out;
  }
  // Combine the work in src into dst (dst keeps its own settings).
  function mergeInto(dst, src) {
    Object.keys(src.v || {}).forEach((k) => { dst.v[k] = mergeRecord(dst.v[k], src.v[k]); });
    const at = new Map(dst.missing.map((m, j) => [m.id, j]));
    (src.missing || []).forEach((m) => {
      const j = at.get(m.id);
      if (j == null) {
        at.set(m.id, dst.missing.length);
        dst.missing.push(Object.assign({}, m));
      } else {
        const d = dst.missing[j];
        if (mStamp(m) > mStamp(d) || (mStamp(m) === mStamp(d) && JSON.stringify(stable(m)) > JSON.stringify(stable(d)))) dst.missing[j] = Object.assign({}, m);
      }
    });
    const keys = new Set([dst.skimmed, dst.unskimmed, src.skimmed || {}, src.unskimmed || {}].flatMap((o) => Object.keys(o)));
    keys.forEach((k) => {
      const on = later(dst.skimmed[k], (src.skimmed || {})[k]);
      const off = later(dst.unskimmed[k], (src.unskimmed || {})[k]);
      if (on && ts(on) > ts(off)) { dst.skimmed[k] = on; delete dst.unskimmed[k]; } else { dst.unskimmed[k] = off; delete dst.skimmed[k]; }
    });
    const sigs = new Set(dst.unmatched.map((u) => JSON.stringify(stable([u.what, u.entry]))));
    (src.unmatched || []).forEach((u) => {
      const sig = JSON.stringify(stable([u.what, u.entry]));
      if (!sigs.has(sig)) { sigs.add(sig); dst.unmatched.push(u); }
    });
    dst.last_export = later(dst.last_export, src.last_export) || null;
    dst.dirty_at = later(dst.dirty_at, src.dirty_at) || null;
  }
  let store = normalize(parse(readRaw(STORE_KEY)));
  function writeStore() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(store));
      storageOK = true;
    } catch (e) {
      storageOK = false;
    }
  }
  // Read what other tabs saved, combine it with this tab's work, then write the result.
  function save(changed) {
    if (changed) store.dirty_at = iso();
    store.saved_at = iso();
    let fromOutside = false;
    const disk = parse(readRaw(STORE_KEY));
    if (disk) {
      const before = canon(store);
      mergeInto(store, normalize(disk));
      fromOutside = canon(store) !== before;
    }
    writeStore();
    if (fromOutside) refreshAll();
    else renderStorage();
  }
  const S = store.settings;
  const liveMissing = () => store.missing.filter((m) => !m.removed_at);

  // ------------------------------------------------------------------ ui state
  const ui = { mode: S.mode === "skim" ? "skim" : "check", item: -1, seg: -1 };
  const video = $("video");
  const vwrap = $("vwrap");
  const strip = $("strip");
  let V = null; // the segment loaded in the player
  let loadedSrc = null;
  let metaReady = false;
  const cur = { frame: 0 };
  let win = { a: 0, b: 0 }; // check mode: the 8 s around the label, in file frames
  let stopAt = 0; // playback pauses on this frame
  let selToken = 0;
  const skimPos = {}; // last frame shown per skim segment, this visit only

  window.AUDIT_STATE = () => ({
    mode: ui.mode, item: ui.item >= 0 ? ITEMS[ui.item].key : null, seg: V ? V.key : null,
    frame: cur.frame, paused: video.paused, win: Object.assign({}, win), stopAt, rate: video.playbackRate,
  });

  // ------------------------------------------------------------------ header and intro
  $("built").textContent = `built ${B.built_at.replace("T", " ").slice(0, 16)} from ${B.labels.length} label file${B.labels.length === 1 ? "" : "s"}`;
  (function about() {
    const rows = D.datasets.map((d) => `<tr><td>${esc(d.name)}${B.sealed.includes(d.name) ? " (sealed test set)" : ""}</td><td>${d.segments}</td><td>${d.fall}</td><td>${d.ride_end}</td><td>${d.ride_start}</td><td>${d.skim}</td><td>${d.fade_left_out}</td></tr>`);
    const tot = (k) => D.datasets.reduce((a, d) => a + d[k], 0);
    rows.push(`<tr><td><b>total</b></td><td>${tot("segments")}</td><td>${tot("fall")}</td><td>${tot("ride_end")}</td><td>${tot("ride_start")}</td><td>${tot("skim")}</td><td>${tot("fade_left_out")}</td></tr>`);
    const fade = tot("fade_left_out");
    $("aboutbody").innerHTML =
      `<table class="counts" id="counts"><tr><th>dataset</th><th>segments</th><th>falls</th><th>ride ends</th><th>ride starts</th><th>long segments to skim</th><th>falls in fade, left out</th></tr>${rows.join("")}</table>` +
      `<p>${fade} fall${fade === 1 ? " is" : "s are"} labeled inside the fade to black at the end of a competition pass (falls_in_fade). ${fade === 1 ? "It is" : "They are"} not on this page because ${fade === 1 ? "it lies" : "they lie"} after the scored footage ends.</p>` +
      `<p>A label time t is in seconds from the segment's first frame f0. It names file frame f0 + round(t × fps) and file time f0 / fps + t. A time exactly between two frames is shown on the later frame. A label that names the first frame after a segment (a ride the program cuts away from) is shown on the segment's last frame, and the item says so. Playback never leaves the segment's frames.</p>` +
      `<p>Built ${esc(B.built_at)} (build ${esc(B.id)}) from:</p><ul>${B.labels.map((f) => `<li class="mono">${esc(f.file)} <span class="muted">sha256 ${esc(f.sha256.slice(0, 16))}</span></li>`).join("")}</ul>` +
      (B.sealed.length ? `<p class="warnbox">This page includes the sealed test set ${esc(B.sealed.join(", "))} because it was named when the page was built.</p>` : "");
  })();

  // Entries changed after the last export (verdicts, notes, missing-fall marks, skim marks).
  function changedSinceExport() {
    const t = ts(store.last_export);
    let n = Object.values(store.v).filter((r) => Math.max(vStamp(r), ts(r.note_at)) > t).length;
    n += store.missing.filter((m) => mStamp(m) > t).length;
    n += [store.skimmed, store.unskimmed].reduce((a, o) => a + Object.values(o).filter((x) => ts(x) > t).length, 0);
    return n;
  }
  function renderStorage() {
    const nv = Object.values(store.v).filter((r) => r.verdict).length;
    const nn = Object.values(store.v).filter((r) => r.note).length;
    const nm = liveMissing().length;
    const ns = Object.keys(store.skimmed).length;
    const nc = changedSinceExport();
    const dirty = ts(store.dirty_at) > ts(store.last_export);
    const exp = store.last_export
      ? `last export ${store.last_export.replace("T", " ").slice(0, 16)}${nc ? `, <b>${nc} change${nc === 1 ? "" : "s"} since</b>` : dirty ? ", <b>changed since (imported work)</b>" : ", nothing changed since"}`
      : nv + nn + nm + ns ? "<b>not exported yet</b>" : "nothing to export yet";
    $("storage").innerHTML =
      `<span><b>Verdicts are kept in this browser until exported.</b> Export saves them to a file. Import loads a file to continue in another browser or after a rebuild.</span>` +
      `<span>Saved here: ${nv} verdict${nv === 1 ? "" : "s"}, ${nn} note${nn === 1 ? "" : "s"}, ${nm} missing fall${nm === 1 ? "" : "s"}, ${ns} skimmed segment${ns === 1 ? "" : "s"} · ${exp}</span>` +
      (storageOK ? "" : `<span class="warn">This browser is not saving (storage is blocked). Export before you close the page.</span>`);
  }

  // ------------------------------------------------------------------ notices
  function notice(html, cls, id) {
    const box = document.createElement("div");
    box.className = "notice " + (cls || "");
    if (id) {
      const old = document.getElementById(id);
      if (old) old.remove();
      box.id = id;
    }
    box.innerHTML = html + ` <button class="tbtn sm" type="button" data-close>Close</button>`;
    box.querySelector("[data-close]").addEventListener("click", () => box.remove());
    $("notices").prepend(box);
    return box;
  }
  function renderUnmatched() {
    const old = $("unmatched");
    if (old) old.remove();
    if (!store.unmatched.length) return;
    const box = document.createElement("div");
    box.className = "notice bad";
    box.id = "unmatched";
    const n = store.unmatched.length;
    box.innerHTML = `<b>${n} imported entr${n === 1 ? "y was" : "ies were"} not applied, because the label changed since ${n === 1 ? "it was" : "they were"} made or ${n === 1 ? "it matches" : "they match"} nothing on this page.</b> ${n === 1 ? "It is" : "They are"} kept here and ${n === 1 ? "goes" : "go"} into every export, so nothing is lost. Check ${n === 1 ? "that label" : "those labels"} again.` +
      `<ul>${store.unmatched.map((u) => `<li class="mono">${esc(u.what)}: ${esc(describeEntry(u.entry))}${u.reason ? ` <b>${esc(u.reason)}</b>` : ""} <span class="muted">(from ${esc(u.source)})</span></li>`).join("")}</ul>` +
      `<button class="tbtn sm" type="button" id="clearunmatched">Remove this list</button>`;
    $("notices").append(box);
    $("clearunmatched").addEventListener("click", () => {
      if (!window.confirm("Remove the unmatched entries from this browser? They will not be in later exports.")) return;
      store.unmatched = [];
      save(true);
      renderUnmatched();
    });
  }
  function describeEntry(e) {
    const t = e.label_t != null ? ` at ${e.label_t} s` : e.t != null ? ` at ${e.t} s` : "";
    const v = e.verdict ? `, ${e.verdict}${e.corrected_type ? " " + e.corrected_type : ""}` : "";
    const n = e.note ? `, note "${e.note}"` : "";
    return `${e.dataset || "?"} ${e.seg_id || "?"}${e.kind ? " " + e.kind : ""}${t}${v}${n}`;
  }

  // ------------------------------------------------------------------ filters and list
  function fillSelect(sel, opts, value) {
    sel.innerHTML = opts.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
    sel.value = opts.some(([v]) => v === value) ? value : opts[0][0];
  }
  const dsNames = D.datasets.map((d) => d.name);
  fillSelect($("fds"), [["all", "All datasets"], ...dsNames.map((d) => [d, d])], S.ds);
  function fillKind() {
    const opts = [["all", "All kinds"], ["fall", "Falls"], ["ride_end", "Ride ends with no fall"]];
    if (S.starts) opts.push(["ride_start", "Ride starts"]);
    fillSelect($("fkind"), opts, S.kind);
  }
  fillKind();
  fillSelect($("fstatus"), [
    ["unchecked", "Unchecked"], ["all", "All statuses"], ["checked", "Checked"], ["flagged", "Not marked correct"],
    ["correct", "Correct"], ["not_as_labeled", "Not a fall, or not what the label says"], ["time_off", "Time is off"],
    ["wrong_type", "Wrong type"], ["not_sure", "Not sure"], ["note", "Has a note"],
  ], S.status || "all");
  $("fstarts").checked = !!S.starts;

  const fmtClock = (t) => {
    const m = Math.floor(t / 60);
    const s = t - m * 60;
    return `${m}:${s.toFixed(2).padStart(5, "0")}`;
  };
  const fmtT = (t, long) => (long ? fmtClock(t) : `${t.toFixed(2)} s`);
  const fmtDur = (d) => (d >= 60 ? `${Math.floor(d / 60)} min ${Math.round(d % 60)} s` : `${d.toFixed(1)} s`);

  function statusOf(it) {
    const v = store.v[it.key];
    return v && v.verdict ? v.verdict : "unchecked";
  }
  function inScope(it) {
    return it.kind !== "ride_start" || S.starts;
  }
  function visible(i) {
    const it = ITEMS[i];
    if (!inScope(it)) return false;
    if (S.ds !== "all" && it.ds !== S.ds) return false;
    if (S.kind !== "all" && it.kind !== S.kind) return false;
    const st = statusOf(it);
    const v = store.v[it.key];
    switch (S.status) {
      case "all": return true;
      case "unchecked": return st === "unchecked";
      case "checked": return st !== "unchecked";
      case "flagged": return st !== "unchecked" && st !== "correct";
      case "note": return !!(v && v.note);
      default: return st === S.status;
    }
  }
  function rowStatusText(it) {
    const v = store.v[it.key];
    if (!v || !v.verdict) return v && v.note ? "note" : "";
    let s = vtext(v.verdict, it.kind);
    if (v.verdict === "time_off" && v.corrected_t != null) s += ` ${fmtSigned(v.corrected_t - it.t)} s`;
    if (v.verdict === "wrong_type" && v.corrected_type) s += ` → ${v.corrected_type}`;
    if (v.note) s += " · note";
    return s;
  }
  const fmtSigned = (x) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(3);
  function rowText(it) {
    if (it.kind === "fall") return `<span class="kindtag">fall</span>${esc(it.type || "?")}${it.conf ? ` · ${esc(it.conf)}` : ""}`;
    if (it.kind === "ride_end") return `<span class="kindtag">ride end</span>no fall${it.conf ? ` · ${esc(it.conf)}` : ""}`;
    return `<span class="kindtag">start</span>${it.ride ? `ride ${it.ride}` : "riding"}`;
  }

  (function buildList() {
    let html = "";
    let lastDs = null;
    let lastSeg = -1;
    ITEMS.forEach((it, i) => {
      if (it.ds !== lastDs) {
        html += `<div class="ghead ds" data-dshead="${esc(it.ds)}">${esc(it.ds)}<span class="n" data-dscount></span></div>`;
        lastDs = it.ds;
      }
      if (it.seg !== lastSeg) {
        const s = SEGS[it.seg];
        html += `<div class="ghead" data-seghead="${it.seg}">${esc(s.seg_id)}<span class="n">${fmtDur(s.dur)}${s.f0 ? ` · from frame ${s.f0}` : ""}</span></div>`;
        lastSeg = it.seg;
      }
      const long = SEGS[it.seg].dur >= 60;
      html += `<button class="arow" type="button" role="listitem" data-i="${i}" data-key="${esc(it.key)}" data-ds="${esc(it.ds)}" data-kind="${it.kind}" data-status="unchecked"><span class="g"></span><span class="tm">${fmtT(it.t, long)}</span><span class="tx">${rowText(it)}</span><span class="st"></span></button>`;
    });
    $("alist").innerHTML = html;
    $("alist").addEventListener("click", (e) => {
      const b = e.target.closest(".arow");
      if (b) selectItem(Number(b.dataset.i), { play: true });
    });
  })();
  const rowEls = Array.from($("alist").querySelectorAll(".arow"));
  function updateRow(i) {
    const it = ITEMS[i];
    const el = rowEls[i];
    const st = statusOf(it);
    el.dataset.status = st;
    el.querySelector(".g").textContent = GLYPH[st] || "";
    el.querySelector(".st").textContent = rowStatusText(it);
    el.title = `${KIND_TEXT[it.kind]} at ${it.t.toFixed(3)} s in ${it.seg_id}: ${vtext(st === "unchecked" ? null : st, it.kind)}`;
  }
  function applyFilters() {
    const segVisible = new Set();
    const dsVisible = {};
    rowEls.forEach((el, i) => {
      const on = visible(i);
      el.hidden = !on;
      if (on) {
        segVisible.add(ITEMS[i].seg);
        dsVisible[ITEMS[i].ds] = (dsVisible[ITEMS[i].ds] || 0) + 1;
      }
    });
    $("alist").querySelectorAll("[data-seghead]").forEach((h) => { h.hidden = !segVisible.has(Number(h.dataset.seghead)); });
    $("alist").querySelectorAll("[data-dshead]").forEach((h) => {
      const n = dsVisible[h.dataset.dshead] || 0;
      h.hidden = !n;
      h.querySelector("[data-dscount]").textContent = ` ${n} item${n === 1 ? "" : "s"}`;
    });
    renderProgress();
    renderSkimList();
  }
  function renderProgress() {
    if (ui.mode === "skim") {
      const long = SEGS.filter((s) => s.skim && (S.ds === "all" || s.ds === S.ds));
      const done = long.filter((s) => store.skimmed[s.key]).length;
      $("progress").innerHTML = `Skimmed <b>${done}</b> of <b>${long.length}</b> segments longer than ${B.skim_min_s} s · <b>${liveMissing().length}</b> missing fall${liveMissing().length === 1 ? "" : "s"} marked in all`;
      $("progbar").style.width = long.length ? `${(100 * done) / long.length}%` : "0";
      $("viewcount").textContent = "";
      return;
    }
    const scope = ITEMS.filter(inScope);
    const done = scope.filter((it) => statusOf(it) !== "unchecked").length;
    const kinds = ["fall", "ride_end"].concat(S.starts ? ["ride_start"] : []);
    const per = kinds.map((k) => {
      const all = scope.filter((it) => it.kind === k);
      return `${KIND_WORD[k]}s ${all.filter((it) => statusOf(it) !== "unchecked").length} of ${all.length}`;
    }).join(", ");
    $("progress").innerHTML = `Checked <b id="nchecked">${done}</b> of <b id="nscope">${scope.length}</b> <span class="muted small">(${per})</span>`;
    $("progbar").style.width = scope.length ? `${(100 * done) / scope.length}%` : "0";
    let nv = 0;
    let nd = 0;
    rowEls.forEach((el, i) => {
      if (el.hidden) return;
      nv++;
      if (statusOf(ITEMS[i]) !== "unchecked") nd++;
    });
    $("viewcount").textContent = `In this view: ${nv} item${nv === 1 ? "" : "s"}, ${nd} checked.`;
  }
  // Give the keys back to the page after a filter or setting changes.
  const release = () => { if (document.activeElement && document.activeElement.blur) document.activeElement.blur(); };
  function onFilter() {
    release();
    S.ds = $("fds").value;
    S.kind = $("fkind").value;
    S.status = $("fstatus").value;
    save(false);
    applyFilters();
  }
  $("fds").addEventListener("change", onFilter);
  $("fkind").addEventListener("change", onFilter);
  $("fstatus").addEventListener("change", onFilter);
  $("fstarts").addEventListener("change", () => {
    release();
    S.starts = $("fstarts").checked;
    if (!S.starts && S.kind === "ride_start") S.kind = "all";
    fillKind();
    save(false);
    applyFilters();
  });

  // ------------------------------------------------------------------ skim segment list
  function renderSkimList() {
    const box = $("slist");
    let html = "";
    let lastDs = null;
    SEGS.forEach((s, i) => {
      if (!s.skim || (S.ds !== "all" && s.ds !== S.ds)) return;
      if (s.ds !== lastDs) {
        html += `<div class="ghead ds">${esc(s.ds)}</div>`;
        lastDs = s.ds;
      }
      const nm = segMissing(s).length;
      html += `<button class="srow${i === ui.seg ? " cur" : ""}" type="button" role="listitem" data-s="${i}" data-key="${esc(s.key)}"><span class="g">${store.skimmed[s.key] ? "✓" : ""}</span><span>${esc(s.seg_id)}</span><span class="st">${fmtDur(s.dur)} · ${s.falls.length} fall${s.falls.length === 1 ? "" : "s"}${nm ? ` · ${nm} marked` : ""}</span></button>`;
    });
    box.innerHTML = html || '<p class="empty">No segment in this dataset is longer than 60 s.</p>';
  }
  $("slist").addEventListener("click", (e) => {
    const b = e.target.closest(".srow");
    if (b) selectSeg(Number(b.dataset.s));
  });

  // ------------------------------------------------------------------ video and frames
  function fitStage() {
    const ar = V && V.w && V.h ? V.w / V.h : 16 / 9;
    const maxH = Math.max(240, window.innerHeight * 0.46);
    const w = Math.round(maxH * ar) + "px";
    vwrap.style.aspectRatio = V && V.w && V.h ? `${V.w} / ${V.h}` : "16 / 9";
    vwrap.style.maxWidth = w;
    $("framebar").style.maxWidth = w;
  }
  window.addEventListener("resize", () => { fitStage(); drawStrip(); });

  function loadSegment(seg) {
    return new Promise((resolve, reject) => {
      if (!seg.video) {
        reject(new Error("No video for this segment (" + (seg.video_note || "missing") + ")."));
        return;
      }
      if (loadedSrc === seg.video && metaReady) {
        V = seg;
        fitStage();
        resolve();
        return;
      }
      metaReady = false;
      loadedSrc = seg.video;
      V = seg;
      fitStage();
      $("vmsg").style.display = "grid";
      $("vmsg").textContent = "Loading video…";
      const done = () => {
        cleanup();
        metaReady = true;
        if (!V.w && video.videoWidth) { V.w = video.videoWidth; V.h = video.videoHeight; fitStage(); }
        $("vmsg").style.display = "none";
        resolve();
      };
      const bad = () => {
        cleanup();
        reject(new Error("The video could not be played: " + decodeURI(seg.video)));
      };
      function cleanup() {
        video.removeEventListener("loadedmetadata", done);
        video.removeEventListener("error", bad);
      }
      video.addEventListener("loadedmetadata", done);
      video.addEventListener("error", bad);
      video.pause();
      video.src = seg.video;
    });
  }
  function showError(msg) {
    $("vmsg").style.display = "grid";
    $("vmsg").textContent = msg;
  }

  const clampF = (f) => Math.max(V.f0, Math.min(V.f1 - 1, f));
  const segT = (f) => (f - V.f0) / V.fps;
  const fileT = (f) => f / V.fps;
  const frameAt = (t) => V.f0 + Math.floor(t * V.fps + 0.5 + 1e-6);
  function seekFrame(f) {
    if (!V) return;
    f = clampF(Math.round(f));
    // Middle of the frame's interval, so every browser shows exactly frame f.
    video.currentTime = (f + 0.5) / V.vfps + (V.vstart || 0);
    cur.frame = f;
    gate.last = null; // a jump is not playing through the labeled frame
    drawAll();
  }
  function setRate(r) {
    video.defaultPlaybackRate = r;
    video.playbackRate = r;
    if (ui.mode === "check") S.speed_check = r; else S.speed_skim = r;
    renderSpeeds();
  }
  function curItem() { return ui.mode === "check" && ui.item >= 0 ? ITEMS[ui.item] : null; }
  // The current item, only once its own video is loaded in the player.
  function readyItem() {
    const it = curItem();
    return it && V && metaReady && SEGS[it.seg] === V ? it : null;
  }

  // A verdict is accepted only after the labeled frame of the current item has been on screen
  // (shown when paused, or played through) for GATE_MS. A held key or a fast second press
  // therefore cannot judge the next item before its video has even loaded.
  const GATE_MS = 300;
  const gate = { seen: 0, last: null, timer: null };
  function resetGate() {
    gate.seen = 0;
    gate.last = null;
    clearTimeout(gate.timer);
    renderGate();
  }
  function noteShown(f) {
    const it = readyItem();
    if (it && !gate.seen) {
      const passed = gate.last != null && !video.paused && gate.last < it.frame && f > it.frame;
      if (f === it.frame || passed) {
        gate.seen = performance.now();
        renderGate();
        clearTimeout(gate.timer);
        gate.timer = setTimeout(renderGate, GATE_MS + 30);
      }
    }
    gate.last = f;
  }
  const gateOpen = () => gate.seen > 0 && performance.now() - gate.seen >= GATE_MS;
  function renderGate() {
    const open = gateOpen();
    $("vbtns").classList.toggle("locked", !open);
    $("igate").textContent = open || !curItem() ? "" : "Verdicts open once the labeled frame has been on screen. Let it play, or press g.";
  }

  function play() {
    if (!V || !metaReady) return;
    const it = curItem();
    if (it && SEGS[it.seg] === V) {
      if (cur.frame >= V.f1 - 1 || cur.frame === win.b) {
        seekFrame(win.a);
        stopAt = win.b;
      } else {
        stopAt = cur.frame < win.b ? win.b : V.f1 - 1;
      }
    } else {
      if (cur.frame >= V.f1 - 1) seekFrame(V.f0);
      stopAt = V.f1 - 1;
    }
    video.playbackRate = video.defaultPlaybackRate;
    video.play().catch(() => {});
  }
  function pause() {
    if (!video.paused) video.pause();
    if (V) seekFrame(cur.frame); // keep the picture and the frame number in step
  }
  function togglePlay() { if (video.paused) play(); else pause(); }
  function step(n) { if (!V || !metaReady) return; pause(); seekFrame(cur.frame + n); }
  function replay() {
    const it = readyItem();
    if (!it) return;
    seekFrame(win.a);
    stopAt = win.b;
    video.play().catch(() => {});
  }
  function goLabel() {
    const it = readyItem();
    if (!it) return;
    pause();
    seekFrame(it.frame);
  }

  // Stop at stopAt without ever showing a frame past the segment end: at high speed several
  // frames pass per screen refresh, so near the segment end stop that many frames early and
  // then seek to the exact stop frame. Away from the end, stop on stopAt itself.
  function guard(f) {
    if (!V || video.paused || video.seeking) return;
    const ahead = Math.max(1, Math.ceil((3 * video.playbackRate * V.vfps) / 60));
    const room = Math.min(ahead, V.f1 - 1 - stopAt);
    if (f >= stopAt - ahead + room) {
      if (ui.mode === "check" && S.loop && stopAt === win.b && curItem()) {
        seekFrame(win.a);
        return;
      }
      video.pause();
      seekFrame(stopAt);
      if (ui.mode === "skim" && stopAt === V.f1 - 1) {
        $("ssaved").textContent = "Reached the end of this segment. Press e to mark it skimmed to the end.";
      }
      return;
    }
    if (f < V.f0) {
      video.pause();
      seekFrame(V.f0);
    }
  }
  function presented(mediaTime) {
    if (!V) return;
    const f = Math.round((mediaTime - (V.vstart || 0)) * V.vfps);
    vwrap.dataset.shown = String(f);
    noteShown(f);
    if (!video.paused && !video.seeking) {
      cur.frame = Math.max(V.f0, Math.min(V.f1 - 1, f));
      guard(f);
      drawAll();
    }
  }
  const HAS_RVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
  if (HAS_RVFC) {
    const cb = (now, meta) => {
      presented(meta.mediaTime);
      video.requestVideoFrameCallback(cb);
    };
    video.requestVideoFrameCallback(cb);
  }
  (function loop() {
    if (V && metaReady && !video.paused && !video.seeking) {
      const f = Math.floor((video.currentTime - (V.vstart || 0)) * V.vfps + 1e-4);
      if (!HAS_RVFC) {
        cur.frame = clampF(f);
        noteShown(cur.frame);
        drawAll();
      }
      guard(Math.max(f, cur.frame));
    }
    requestAnimationFrame(loop);
  })();
  // A new src drops the queued pause event, so the label follows video.paused, not the events.
  const syncPlay = () => { $("play").textContent = video.paused ? "Play" : "Pause"; };
  ["play", "pause", "emptied", "loadedmetadata", "ended"].forEach((n) => video.addEventListener(n, syncPlay));
  video.addEventListener("seeked", () => {
    if (!HAS_RVFC && !video.seeking) noteShown(cur.frame);
    drawAll();
  });

  // ------------------------------------------------------------------ selection
  function selectItem(i, opts) {
    opts = opts || {};
    if (i < 0 || i >= ITEMS.length) return;
    if (ui.mode !== "check") setMode("check", true);
    const it = ITEMS[i];
    const seg = SEGS[it.seg];
    ui.item = i;
    resetGate();
    S.last_item = it.key;
    save(false);
    rowEls.forEach((el) => el.classList.remove("cur"));
    rowEls[i].classList.add("cur");
    if (opts.scroll !== false) rowEls[i].scrollIntoView({ block: "nearest" });
    history.replaceState(null, "", "#item=" + encodeURIComponent(it.key));
    renderItemPanel();
    const token = ++selToken;
    video.pause();
    loadSegment(seg).then(() => {
      if (token !== selToken) return;
      const pre = Math.round(B.pre_s * seg.fps);
      const post = Math.round(B.post_s * seg.fps);
      win = { a: Math.max(seg.f0, it.frame - pre), b: Math.min(seg.f1 - 1, it.frame + post) };
      stopAt = win.b;
      setRate(S.speed_check || 1);
      if (opts.play) {
        seekFrame(win.a);
        video.play().catch(() => {});
      } else {
        seekFrame(it.frame);
      }
      renderItemPanel();
    }, (e) => { if (token === selToken) showError(e.message); });
  }
  function selectSeg(i, frame) {
    if (i < 0 || i >= SEGS.length) return;
    if (ui.mode !== "skim") setMode("skim", true);
    const seg = SEGS[i];
    ui.seg = i;
    S.last_seg = seg.key;
    save(false);
    history.replaceState(null, "", "#mode=skim&seg=" + encodeURIComponent(seg.key));
    renderSkimList();
    const token = ++selToken;
    if (V) skimPos[V.key] = cur.frame;
    video.pause();
    loadSegment(seg).then(() => {
      if (token !== selToken) return;
      win = { a: seg.f0, b: seg.f1 - 1 };
      stopAt = seg.f1 - 1;
      setRate(S.speed_skim || 4);
      seekFrame(frame != null ? frame : skimPos[seg.key] != null ? skimPos[seg.key] : seg.f0);
      renderSkimPanel();
    }, (e) => { if (token === selToken) showError(e.message); });
    renderSkimPanel();
  }
  function visibleOrder() { return rowEls.map((el, i) => (el.hidden ? -1 : i)).filter((i) => i >= 0); }
  function nextUnchecked(from) {
    const order = visibleOrder();
    const n = ITEMS.length;
    for (let k = 1; k <= n; k++) {
      const i = (from + k) % n;
      if (i === from) break;
      if (order.includes(i) && statusOf(ITEMS[i]) === "unchecked") return i;
    }
    return -1;
  }
  function neighbor(d) {
    const order = visibleOrder();
    if (!order.length) return;
    const pos = order.indexOf(ui.item);
    const next = pos < 0 ? order[d > 0 ? 0 : order.length - 1] : order[pos + d];
    if (next != null) selectItem(next, { play: true });
  }
  function neighborSeg(d) {
    const segs = SEGS.map((s, i) => i).filter((i) => SEGS[i].skim && (S.ds === "all" || SEGS[i].ds === S.ds));
    const pos = segs.indexOf(ui.seg);
    const next = pos < 0 ? segs[0] : segs[pos + d];
    if (next != null) selectSeg(next);
  }

  // ------------------------------------------------------------------ verdicts
  function setVerdict(code) {
    const it = curItem();
    if (!it || !allowed(code, it.kind)) return;
    if (!readyItem()) {
      flash("Not saved: the video for this item has not loaded yet.");
      return;
    }
    if (!gateOpen()) {
      flash(gate.seen
        ? "Not saved: give the labeled frame a moment on screen, then choose again."
        : "Not saved: the labeled frame has not been on screen yet. Let it play, or press g, then choose.");
      return;
    }
    if (code === "time_off") pause();
    const prev = store.v[it.key] || {};
    const rec = Object.assign({}, prev, { ds: it.ds, seg_id: it.seg_id, kind: it.kind, t: it.t, label: labelOf(it) });
    VPART.forEach((k) => delete rec[k]);
    rec.verdict = code;
    rec.set_at = iso();
    if (code === "time_off") {
      rec.corrected_frame = cur.frame;
      rec.corrected_t = r3(segT(cur.frame));
    }
    if (code === "wrong_type") {
      rec.corrected_type = prev.verdict === "wrong_type" && prev.corrected_type ? prev.corrected_type : defaultType(it);
    }
    store.v[it.key] = rec;
    save(true);
    const i = ui.item;
    updateRow(i);
    applyFilters();
    let msg = `Saved “${vtext(code, it.kind)}” on the ${KIND_WORD[it.kind]} at ${it.t.toFixed(3)} s in ${it.seg_id}`;
    if (code === "time_off") msg += `: corrected to ${rec.corrected_t.toFixed(3)} s, ${fmtSigned(rec.corrected_t - it.t)} s from the label`;
    if (code === "wrong_type") msg += `: corrected type ${rec.corrected_type}`;
    if (S.advance) {
      const n = nextUnchecked(i);
      if (n >= 0) {
        selectItem(n, { play: true });
        flash(msg + ". Moved to the next unchecked item.");
        return;
      }
      msg += ". Every item in this view is checked.";
    }
    renderItemPanel();
    flash(msg + ".");
  }
  function defaultType(it) {
    if (it.kind === "fall") return it.type === "drop" ? "wipeout" : "drop";
    return "fall";
  }
  // The label a verdict or note was made against. It is saved with the verdict and exported,
  // so an import into a later build can tell whether the label has changed since.
  function labelOf(it) {
    const s = SEGS[it.seg];
    return { path: s.path, f0: s.f0, fps: s.fps, frame: it.frame, named: it.named, type: it.type || null };
  }
  function labelDiff(a, b) {
    const out = [];
    if (a.path !== b.path) out.push(`video was ${a.path}, now ${b.path}`);
    if (Number(a.f0) !== Number(b.f0)) out.push(`segment start was frame ${a.f0}, now ${b.f0}`);
    if (Math.abs(Number(a.fps) - Number(b.fps)) > 1e-6) out.push(`fps was ${a.fps}, now ${b.fps}`);
    if (Number(a.frame) !== Number(b.frame) || (a.named != null && Number(a.named) !== Number(b.named))) {
      out.push(`labeled frame was ${a.named != null ? a.named : a.frame}, now ${b.named}`);
    }
    if ((a.type || null) !== (b.type || null)) out.push(`type was ${a.type || "none"}, now ${b.type || "none"}`);
    return out;
  }
  function clearVerdict() {
    const it = curItem();
    if (!it) return;
    const rec = store.v[it.key];
    if (!rec || !rec.verdict) return;
    VPART.forEach((k) => delete rec[k]);
    rec.cleared_at = iso(); // kept, so another tab or an older import cannot bring the verdict back
    save(true);
    updateRow(ui.item);
    applyFilters();
    renderItemPanel();
    flash("Verdict cleared.");
  }
  let noteTimer = null;
  function saveNote() {
    clearTimeout(noteTimer);
    const it = curItem();
    if (!it) return;
    const text = $("inote").value;
    const rec = store.v[it.key] || { ds: it.ds, seg_id: it.seg_id, kind: it.kind, t: it.t };
    if ((rec.note || "") === text) return;
    rec.note = text;
    rec.note_at = iso();
    rec.label = labelOf(it);
    store.v[it.key] = rec; // an emptied note is kept with its time, like a cleared verdict
    save(true);
    updateRow(ui.item);
    $("isaved").textContent = `Note saved ${rec.note_at.slice(11, 19)} UTC.`;
  }
  $("inote").addEventListener("input", () => {
    clearTimeout(noteTimer);
    noteTimer = setTimeout(saveNote, 300);
  });
  $("inote").addEventListener("blur", saveNote);
  let flashTimer = null;
  function flash(msg) {
    const el = ui.mode === "check" ? $("isaved") : $("ssaved");
    el.textContent = msg;
    el.classList.add("flash");
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => el.classList.remove("flash"), 1600);
  }

  function renderItemPanel() {
    const it = curItem();
    if (!it) {
      $("ititle").textContent = "Pick an item from the list";
      $("ifacts").innerHTML = "";
      $("iinfos").innerHTML = "";
      $("vbtns").innerHTML = "";
      $("corrrow").innerHTML = "";
      renderGate();
      return;
    }
    const s = SEGS[it.seg];
    const v = store.v[it.key] || {};
    const sib = itemsOfSeg[it.seg].filter((j) => inScope(ITEMS[j]) || j === ui.item);
    const pos = sib.indexOf(ui.item);
    const what = it.kind === "fall" ? `Fall: ${it.type || "?"}` : it.kind === "ride_end" ? "Ride end with no fall" : "Ride start";
    $("ititle").innerHTML = `${esc(what)}${it.conf ? ` <span class="muted small">confidence ${esc(it.conf)}</span>` : ""} <span class="muted small">${esc(it.ds)} · item ${pos + 1} of ${sib.length} in this segment</span>`;
    const facts = [
      ["Segment", `${esc(it.seg_id)}`],
      ["Video file", `<span class="mono">${esc(s.path)}</span>`],
      ["Segment frames", `${s.f0} to ${s.f1 - 1} of the file at ${s.fps} fps (${fmtDur(s.dur)})`],
      ["Label time", `<b>${it.t.toFixed(3)} s</b> in the segment`],
      ["File time", `<b>${it.file_t.toFixed(3)} s</b> (${fmtClock(it.file_t)})`],
      ["Frame shown", `<b>${it.frame}</b> in the file${it.named !== it.frame ? ` (the label names ${it.named})` : ""}`],
    ];
    if (it.kind === "fall") facts.push(["Annotator's note", esc(it.note || "(none)")]);
    else if (it.kind === "ride_end") facts.push(["Label says", esc(it.note)]);
    if (s.note) facts.push(["Segment note", esc(s.note)]);
    if (s.f0 > 0 && ((it.kind === "fall" && it.note) || s.note)) {
      facts.push(["Note times", `Times written in these notes are usually file times (seconds from the start of the video file). Here file time = label time + ${(s.f0 / s.fps).toFixed(3)} s.`]);
    }
    if (it.ride) facts.push(["Ride", String(it.ride)]);
    $("ifacts").innerHTML = facts.map(([k, val]) => `<dt>${k}</dt><dd>${val}</dd>`).join("");
    $("iinfos").innerHTML = (it.info || []).map((x) => `<li>${esc(x)}</li>`).join("");
    $("vbtns").innerHTML = VERDICTS.map((code, k) => {
      const ok = allowed(code, it.kind);
      return `<button class="vbtn" type="button" data-v="${code}" aria-pressed="${v.verdict === code}"${ok ? "" : " disabled title=\"Does not apply to a ride start\""}><kbd>${k + 1}</kbd>${esc(vtext(code, it.kind))}</button>`;
    }).join("");
    let corr = "";
    if (v.verdict === "time_off" && v.corrected_frame != null) {
      const df = v.corrected_frame - it.frame;
      corr = `<span>Corrected time: <span class="corr">${v.corrected_t.toFixed(3)} s</span> (file ${(v.corrected_frame / s.fps).toFixed(3)} s, frame ${v.corrected_frame}), <span class="corr">${fmtSigned(v.corrected_t - it.t)} s</span> from the label (${df >= 0 ? "+" : "−"}${Math.abs(df)} frame${Math.abs(df) === 1 ? "" : "s"}).</span>` +
        `<button class="tbtn sm" type="button" id="gocorr">Show it</button>` +
        (df === 0 ? `<span class="warn">This is the labeled frame itself.</span>` : "") +
        `<span class="muted">Step to another frame and press 3 again to change it.</span>`;
    } else if (v.verdict === "wrong_type") {
      const opts = it.kind === "fall" ? ["wipeout", "drop"] : ["fall", "wipeout", "drop"];
      corr = `<label>Corrected type <select class="sel" id="ctype">${opts.map((o) => `<option${o === v.corrected_type ? " selected" : ""}>${o}</option>`).join("")}</select></label>`;
    }
    $("corrrow").innerHTML = corr;
    if ($("gocorr")) $("gocorr").addEventListener("click", () => { pause(); seekFrame(v.corrected_frame); });
    if ($("ctype")) {
      $("ctype").addEventListener("change", () => {
        const rec = store.v[it.key];
        rec.corrected_type = $("ctype").value;
        rec.set_at = iso();
        save(true);
        updateRow(ui.item);
        flash(`Corrected type set to ${rec.corrected_type}.`);
      });
    }
    if (document.activeElement !== $("inote")) $("inote").value = v.note || "";
    renderGate();
  }
  $("vbtns").addEventListener("click", (e) => {
    const b = e.target.closest(".vbtn");
    if (b && !b.disabled) setVerdict(b.dataset.v);
  });
  $("clearv").addEventListener("click", clearVerdict);
  $("previtem").addEventListener("click", () => neighbor(-1));
  $("nextitem").addEventListener("click", () => neighbor(1));
  $("nextunchecked").addEventListener("click", () => {
    const n = nextUnchecked(ui.item < 0 ? ITEMS.length - 1 : ui.item);
    if (n >= 0) selectItem(n, { play: true });
    else flash("Every item in this view is checked.");
  });
  $("advance").checked = !!S.advance;
  $("advance").addEventListener("change", () => { release(); S.advance = $("advance").checked; save(false); });

  // ------------------------------------------------------------------ missing falls and skim
  function segMissing(seg) { return liveMissing().filter((m) => m.ds === seg.ds && m.seg_id === seg.seg_id); }
  function addMissing() {
    if (!V || !metaReady) return;
    pause();
    const f = cur.frame;
    const m = {
      id: "m" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
      ds: V.ds, seg_id: V.seg_id, video: V.path, frame: f, t: r3(segT(f)), file_t: r3(fileT(f)), note: "", added_at: iso(),
    };
    store.missing.push(m);
    save(true);
    drawAll();
    if (ui.mode === "skim") {
      renderSkimPanel();
      renderSkimList();
      const input = document.querySelector(`[data-mnote="${m.id}"]`);
      if (input) input.focus();
      flash(`Missing fall recorded at ${m.t.toFixed(3)} s (frame ${f}). Add a note, then press Esc to go on.`);
    } else {
      flash(`Missing fall recorded at ${m.t.toFixed(3)} s in ${V.seg_id} (frame ${f}). It is listed under Find missing falls.`);
    }
    renderProgress();
  }
  function renderSkimPanel() {
    const seg = ui.seg >= 0 ? SEGS[ui.seg] : null;
    if (!seg) {
      $("stitle").textContent = "Pick a segment from the list";
      $("sfacts").innerHTML = "";
      $("mlist").innerHTML = "";
      return;
    }
    const ride = seg.riding.reduce((a, [x, y]) => a + (y - x), 0);
    $("stitle").innerHTML = `${esc(seg.seg_id)} <span class="muted small">${esc(seg.ds)}</span>`;
    $("sfacts").innerHTML = [
      ["Video file", `<span class="mono">${esc(seg.path)}</span>`],
      ["Segment frames", `${seg.f0} to ${seg.f1 - 1} of the file at ${seg.fps} fps (${fmtDur(seg.dur)})`],
      ["Labeled", `${seg.riding.length} ride${seg.riding.length === 1 ? "" : "s"} (${(ride / 60).toFixed(1)} riding min), ${seg.falls.length} fall${seg.falls.length === 1 ? "" : "s"}, ${seg.ends.length} ride end${seg.ends.length === 1 ? "" : "s"} with no fall`],
      ["Skimmed", store.skimmed[seg.key] ? `marked skimmed to the end at ${store.skimmed[seg.key].replace("T", " ").slice(0, 16)}` : "not yet"],
    ].map(([k, val]) => `<dt>${k}</dt><dd>${val}</dd>`).join("");
    $("skimmed").textContent = store.skimmed[seg.key] ? "Skimmed to the end ✓ (e to undo)" : "Mark skimmed to the end (e)";
    $("skimmed").classList.toggle("on", !!store.skimmed[seg.key]);
    const ms = segMissing(seg).sort((a, b) => a.frame - b.frame);
    $("mlist").innerHTML = ms.length
      ? `<div class="muted small">Missing falls you marked in this segment: ${ms.length}</div>` + ms.map((m) =>
        `<div class="mrow" data-mid="${m.id}"><button class="tbtn sm tm" type="button" data-mgo="${m.id}" title="Show this frame">${fmtT(m.t, seg.dur >= 60)}</button>` +
        `<input type="text" data-mnote="${m.id}" value="${esc(m.note)}" placeholder="What happens here">` +
        `<span class="muted small">frame ${m.frame}</span>` +
        `<button class="tbtn sm" type="button" data-mmove="${m.id}" title="Move this mark to the frame shown now">Move here</button>` +
        `<button class="tbtn sm" type="button" data-mdel="${m.id}">Remove</button></div>`).join("")
      : `<div class="muted small">No missing falls marked in this segment.</div>`;
  }
  $("mlist").addEventListener("click", (e) => {
    const t = e.target;
    const id = t.dataset.mgo || t.dataset.mmove || t.dataset.mdel;
    if (!id) return;
    const m = store.missing.find((x) => x.id === id);
    if (!m) return;
    if (t.dataset.mgo) { pause(); seekFrame(m.frame); return; }
    if (t.dataset.mmove) {
      pause();
      m.frame = cur.frame;
      m.t = r3(segT(cur.frame));
      m.file_t = r3(fileT(cur.frame));
      m.moved_at = iso();
      save(true);
      renderSkimPanel();
      drawAll();
      flash(`Mark moved to ${m.t.toFixed(3)} s (frame ${m.frame}).`);
      return;
    }
    if (t.dataset.mdel) {
      m.removed_at = iso(); // kept as a removal, so another tab or an older import cannot bring it back
      save(true);
      renderSkimPanel();
      renderSkimList();
      renderProgress();
      drawAll();
      flash("Mark removed.");
    }
  });
  $("mlist").addEventListener("input", (e) => {
    const id = e.target.dataset.mnote;
    const m = id && store.missing.find((x) => x.id === id);
    if (!m) return;
    m.note = e.target.value;
    m.note_at = iso();
    save(true);
  });
  function toggleSkimmed() {
    const seg = ui.seg >= 0 ? SEGS[ui.seg] : null;
    if (!seg || ui.mode !== "skim") return;
    if (store.skimmed[seg.key]) {
      delete store.skimmed[seg.key];
      store.unskimmed[seg.key] = iso();
    } else {
      store.skimmed[seg.key] = iso();
      delete store.unskimmed[seg.key];
    }
    save(true);
    renderSkimPanel();
    renderSkimList();
    renderProgress();
    flash(store.skimmed[seg.key] ? "Marked skimmed to the end." : "Skimmed mark removed.");
  }
  $("addmissing").addEventListener("click", addMissing);
  $("skimmed").addEventListener("click", toggleSkimmed);

  // ------------------------------------------------------------------ modes
  function setMode(mode, quiet) {
    if (V) {
      if (ui.mode === "skim") skimPos[V.key] = cur.frame;
      video.pause();
    }
    ui.mode = mode;
    S.mode = mode;
    save(false);
    $("mode-check").setAttribute("aria-pressed", String(mode === "check"));
    $("mode-skim").setAttribute("aria-pressed", String(mode === "skim"));
    $("checkpanel").hidden = mode !== "check";
    $("skimpanel").hidden = mode !== "skim";
    $("alist").hidden = mode !== "check";
    $("slist").hidden = mode !== "skim";
    document.querySelectorAll("[data-check]").forEach((el) => { el.hidden = mode !== "check"; });
    ["replay", "golabel", "looplab"].forEach((id) => { $(id).hidden = mode !== "check"; });
    renderKeys();
    renderSpeeds();
    renderProgress();
    if (quiet) return;
    if (mode === "skim") {
      const it = ui.item >= 0 ? ITEMS[ui.item] : null;
      let si = it && SEGS[it.seg].skim ? it.seg : segByKey.has(S.last_seg) ? segByKey.get(S.last_seg) : SEGS.findIndex((s) => s.skim);
      if (si < 0) si = -1;
      if (si >= 0) selectSeg(si, it && it.seg === si ? it.frame : undefined);
      else renderSkimPanel();
    } else {
      const i = ui.item >= 0 ? ui.item : firstVisible();
      if (i >= 0) selectItem(i, { play: false });
    }
  }
  $("mode-check").addEventListener("click", () => { if (ui.mode !== "check") setMode("check"); });
  $("mode-skim").addEventListener("click", () => { if (ui.mode !== "skim") setMode("skim"); });
  function firstVisible() { return rowEls.findIndex((el) => !el.hidden); }

  // ------------------------------------------------------------------ transport
  function renderSpeeds() {
    const cur = video.playbackRate;
    $("speeds").innerHTML = SPEEDS[ui.mode].map((r) => `<button class="tbtn sm" type="button" data-r="${r}" aria-pressed="${Math.abs(cur - r) < 1e-6}">${r}x</button>`).join(" ");
  }
  $("speeds").addEventListener("click", (e) => {
    const b = e.target.closest("[data-r]");
    if (b) { setRate(Number(b.dataset.r)); save(false); }
  });
  function shiftSpeed(d) {
    const list = SPEEDS[ui.mode];
    let k = list.findIndex((r) => Math.abs(r - video.playbackRate) < 1e-6);
    k = Math.max(0, Math.min(list.length - 1, (k < 0 ? 0 : k) + d));
    setRate(list[k]);
    save(false);
  }
  $("play").addEventListener("click", togglePlay);
  $("replay").addEventListener("click", replay);
  $("golabel").addEventListener("click", goLabel);
  $("prevf").addEventListener("click", () => step(-1));
  $("nextf").addEventListener("click", () => step(1));
  $("loop").checked = !!S.loop;
  $("loop").addEventListener("change", () => { release(); S.loop = $("loop").checked; save(false); });

  // ------------------------------------------------------------------ drawing
  function drawAll() {
    syncPlay();
    if (!V) return;
    drawFrameBar();
    drawClock();
    drawStrip();
  }
  function labelFramesOf(seg) {
    const si = SEGS.indexOf(seg);
    return itemsOfSeg[si].map((i) => ITEMS[i]).filter((it) => it.kind !== "ride_start");
  }
  function drawFrameBar() {
    const bar = $("framebar");
    const it = curItem();
    let cls = "";
    let text = "";
    if (it && SEGS[it.seg] === V) {
      const v = store.v[it.key] || {};
      const d = cur.frame - it.frame;
      const word = KIND_WORD[it.kind];
      if (d === 0) {
        cls = "hit";
        text = `▶ LABELED ${word.toUpperCase()}: ${hitWhere(it)}`;
      } else if (v.verdict === "time_off" && cur.frame === v.corrected_frame) {
        cls = "mine";
        text = `Your corrected time: this frame (${fmtSigned(v.corrected_t - it.t)} s from the label)`;
      } else {
        text = `${(Math.abs(d) / V.fps).toFixed(3)} s (${Math.abs(d)} frame${Math.abs(d) === 1 ? "" : "s"}) ${d < 0 ? "before" : "after"} the labeled ${word}`;
      }
    } else {
      const hit = labelFramesOf(V).find((x) => x.frame === cur.frame);
      const mine = segMissing(V).find((m) => m.frame === cur.frame);
      if (hit) {
        cls = "hit";
        text = `▶ LABELED ${KIND_WORD[hit.kind].toUpperCase()}: ${hitWhere(hit)}`;
      } else if (mine) {
        cls = "mine";
        text = "Missing fall you marked: this frame";
      } else {
        text = `Skimming ${V.seg_id}: ${V.falls.length} labeled fall${V.falls.length === 1 ? "" : "s"} (red on the strip), ${segMissing(V).length} marked missing`;
      }
    }
    bar.className = "framebar " + cls;
    bar.textContent = text;
    vwrap.classList.toggle("hit", cls === "hit");
    vwrap.classList.toggle("mine", cls === "mine");
    vwrap.dataset.frame = String(cur.frame);
  }
  // Which frame the red bar is on. A label just past the segment end (a ride the program cuts
  // away from) is shown on the segment's last frame, and the bar says so.
  function hitWhere(it) {
    if (it.named > it.frame) return `LAST FRAME OF THE SEGMENT (${it.frame}). The label names ${it.named}, just past the end.`;
    if (it.named < it.frame) return `FIRST FRAME OF THE SEGMENT (${it.frame}). The label names ${it.named}, before the start.`;
    return `THIS FRAME (file frame ${it.frame}, ${it.t.toFixed(3)} s)`;
  }
  function drawClock() {
    const f = cur.frame;
    const it = curItem();
    $("clock").innerHTML =
      `<span>segment <b>${segT(f).toFixed(3)} s</b> of ${V.dur.toFixed(2)}</span>` +
      `<span>file <b>${fileT(f).toFixed(3)} s</b> (${fmtClock(fileT(f))})</span>` +
      `<span>file frame <b id="curframe">${f}</b></span>` +
      `<span>${video.playbackRate}x</span>` +
      (it && SEGS[it.seg] === V ? `<span class="muted">label ${it.t.toFixed(3)} s, frame ${it.frame}</span>` : "");
  }
  function niceStep(span, px) {
    const steps = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
    for (const s of steps) if ((s / span) * px >= 60) return s;
    return 1200;
  }
  function stripRange() {
    const it = curItem();
    if (!it || SEGS[it.seg] !== V) return [0, V.dur];
    const W = 20;
    let a = it.t - W / 2;
    let b = it.t + W / 2;
    if (a < 0) { b = Math.min(V.dur, b - a); a = 0; }
    if (b > V.dur) { a = Math.max(0, a - (b - V.dur)); b = V.dur; }
    return [a, b];
  }
  function drawStrip() {
    if (!V) return;
    const dpr = window.devicePixelRatio || 1;
    const Wc = strip.clientWidth || 800;
    const Hc = 70;
    if (strip.width !== Math.round(Wc * dpr)) strip.width = Math.round(Wc * dpr);
    strip.height = Math.round(Hc * dpr);
    strip.style.height = Hc + "px";
    const g = strip.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, Wc, Hc);
    const [a, b] = stripRange();
    const span = Math.max(b - a, 1e-3);
    const pad = 8;
    const x = (t) => pad + ((t - a) / span) * (Wc - 2 * pad);
    const top = 20;
    const trackH = 26;
    g.fillStyle = R.css("--panel-2");
    g.fillRect(pad, top, Wc - 2 * pad, trackH);
    g.fillStyle = R.css("--truth-ride");
    V.riding.forEach(([r0, r1]) => {
      if (r1 < a || r0 > b) return;
      g.fillRect(x(Math.max(a, r0)), top, Math.max(1, x(Math.min(b, r1)) - x(Math.max(a, r0))), trackH);
    });
    // ticks
    g.fillStyle = R.css("--muted");
    g.strokeStyle = R.css("--border");
    g.font = "11px -apple-system, Segoe UI, sans-serif";
    g.textAlign = "center";
    const st = niceStep(span, Wc - 2 * pad);
    for (let t = Math.ceil(a / st) * st; t <= b + 1e-9; t += st) {
      const xx = x(t);
      g.beginPath();
      g.moveTo(xx, top - 4);
      g.lineTo(xx, top);
      g.stroke();
      g.fillText(V.dur >= 60 ? fmtClock(t).replace(/\.00$/, "") : `${+t.toFixed(1)} s`, xx, top - 7);
    }
    const it = curItem();
    const own = it && SEGS[it.seg] === V;
    // the 8 s that play when an item is picked
    if (own) {
      g.fillStyle = R.css("--accent");
      g.globalAlpha = 0.35;
      g.fillRect(x(segT(win.a)), top + trackH + 3, Math.max(1, x(segT(win.b)) - x(segT(win.a))), 4);
      g.globalAlpha = 1;
    }
    // labeled falls and ride ends of this segment
    labelFramesOf(V).forEach((lab) => {
      // A label past the segment end is drawn on the frame the page shows for it.
      const lt = lab.named !== lab.frame ? segT(lab.frame) : lab.t;
      if (lt < a - 1e-9 || lt > b + 1e-9) return;
      const xx = x(lt);
      const mainOne = own && lab.key === it.key;
      g.fillStyle = lab.kind === "fall" ? R.css("--truth-fall") : R.css("--oc-false_alarm");
      g.globalAlpha = own && !mainOne ? 0.55 : 1;
      g.fillRect(xx - (mainOne ? 1.5 : 1), top - (mainOne ? 4 : 0), mainOne ? 3 : 2, trackH + (mainOne ? 8 : 0));
      g.beginPath();
      g.moveTo(xx - 6, top - 2);
      g.lineTo(xx + 6, top - 2);
      g.lineTo(xx, top + 7);
      g.closePath();
      g.fill();
      g.globalAlpha = 1;
    });
    // ride starts of the current item
    if (own && it.kind === "ride_start") {
      g.fillStyle = R.css("--st-starting");
      g.fillRect(x(it.t) - 1.5, top - 4, 3, trackH + 8);
    }
    // the owner's corrected time
    if (own) {
      const v = store.v[it.key];
      if (v && v.verdict === "time_off" && v.corrected_frame != null) {
        const xx = x(segT(v.corrected_frame));
        g.strokeStyle = R.css("--accent");
        g.lineWidth = 2;
        g.setLineDash([4, 3]);
        g.beginPath();
        g.moveTo(xx, top - 4);
        g.lineTo(xx, top + trackH + 4);
        g.stroke();
        g.setLineDash([]);
        g.lineWidth = 1;
      }
    }
    // missing falls the owner marked
    g.fillStyle = R.css("--oc-nobody_riding");
    segMissing(V).forEach((m) => {
      if (m.t < a || m.t > b) return;
      const xx = x(m.t);
      const y = top + trackH / 2;
      g.beginPath();
      g.moveTo(xx, y - 7);
      g.lineTo(xx + 6, y);
      g.lineTo(xx, y + 7);
      g.lineTo(xx - 6, y);
      g.closePath();
      g.fill();
    });
    // cursor
    const ct = segT(cur.frame);
    if (ct >= a - 1e-9 && ct <= b + 1e-9) {
      const xx = x(ct);
      g.fillStyle = R.css("--text");
      g.fillRect(xx - 1, top - 6, 2, trackH + 16);
    }
    strip.dataset.range = `${a.toFixed(3)},${b.toFixed(3)}`;
  }
  (function legend() {
    const sw = (v) => `<span class="sw" style="background:var(${v})"></span>`;
    $("legend").innerHTML = [
      `${sw("--truth-ride")}labeled riding`, `${sw("--truth-fall")}labeled fall`, `${sw("--oc-false_alarm")}ride end with no fall`,
      `${sw("--accent")}your corrected time (dashed), and the 8 s that play`, `${sw("--oc-nobody_riding")}missing fall you marked`, `${sw("--text")}frame shown`,
    ].map((x) => `<span>${x}</span>`).join("");
  })();
  function seekFromStrip(e) {
    if (!V) return;
    const rect = strip.getBoundingClientRect();
    const [a, b] = stripRange();
    const pad = 8;
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - pad) / Math.max(1, rect.width - 2 * pad)));
    pause();
    seekFrame(frameAt(a + frac * (b - a)));
  }
  let dragging = false;
  strip.addEventListener("pointerdown", (e) => {
    dragging = true;
    strip.setPointerCapture(e.pointerId);
    seekFromStrip(e);
  });
  strip.addEventListener("pointermove", (e) => { if (dragging) seekFromStrip(e); });
  strip.addEventListener("pointerup", () => { dragging = false; });

  // ------------------------------------------------------------------ keyboard
  function renderKeys() {
    const common = [
      ["Space", "play or pause"], ["← →", "one frame back or forward"], ["Shift ← →", ui.mode === "check" ? "1 s back or forward" : "10 s back or forward"],
      [", .", "slower or faster"], ["m", "a fall is missing here (records the frame shown)"],
    ];
    const check = [
      ["1", "correct"], ["2", "not a fall (ride end: not what the label says)"], ["3", "time is off: the frame shown is the right time"],
      ["4", "wrong type (wipeout against drop)"], ["5", "not sure"], ["0", "clear the verdict"],
      ["g", "show the labeled frame"], ["r", "replay the 8 s around the label"], ["l", "loop on or off"],
      ["n p", "next or previous item"], ["u", "next unchecked item"], ["Esc", "leave the note field"],
    ];
    const skim = [["e", "mark this segment skimmed to the end, or undo"], ["n p", "next or previous segment"], ["Esc", "leave a note field"]];
    $("keys").innerHTML = common.concat(ui.mode === "check" ? check : skim).map(([k, v]) => `<span>${k.split(" ").map((x) => `<kbd>${esc(x)}</kbd>`).join(" ")}</span><span>${esc(v)}</span>`).join("") +
      (ui.mode === "check" ? `<span></span><span class="muted">Verdict keys work once the labeled frame has been on screen. A held key counts once.</span>` : "");
  }
  const HANDLED = new Set([" ", ",", ".", "m", "M", "0", "1", "2", "3", "4", "5", "g", "r", "l", "n", "p", "u", "e"]);
  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    const typing = tag === "TEXTAREA" || tag === "SELECT" || (tag === "INPUT" && !["checkbox", "radio", "button"].includes(e.target.type));
    if (typing) {
      if (e.key === "Escape") e.target.blur();
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key;
    // A held key repeats. Only frame stepping may repeat, so a held verdict key counts once.
    if (e.repeat && k !== "ArrowLeft" && k !== "ArrowRight") {
      if (HANDLED.has(k)) e.preventDefault();
      return;
    }
    let used = true;
    if (k === " ") togglePlay();
    else if (k === "ArrowLeft") { if (e.shiftKey) { pause(); seekFrame(cur.frame - Math.round((ui.mode === "check" ? 1 : 10) * (V ? V.fps : 30))); } else step(-1); }
    else if (k === "ArrowRight") { if (e.shiftKey) { pause(); seekFrame(cur.frame + Math.round((ui.mode === "check" ? 1 : 10) * (V ? V.fps : 30))); } else step(1); }
    else if (k === ",") shiftSpeed(-1);
    else if (k === ".") shiftSpeed(1);
    else if (k === "m" || k === "M") addMissing();
    else if (ui.mode === "check" && k >= "1" && k <= "5") {
      const b = $("vbtns").querySelector(`[data-v="${VERDICTS[Number(k) - 1]}"]`);
      if (b && !b.disabled) b.click();
    } else if (ui.mode === "check" && k === "0") $("clearv").click();
    else if (ui.mode === "check" && k === "g") goLabel();
    else if (ui.mode === "check" && k === "r") replay();
    else if (ui.mode === "check" && k === "l") { $("loop").checked = !$("loop").checked; S.loop = $("loop").checked; save(false); }
    else if (ui.mode === "check" && k === "n") neighbor(1);
    else if (ui.mode === "check" && k === "p") neighbor(-1);
    else if (ui.mode === "check" && k === "u") $("nextunchecked").click();
    else if (ui.mode === "skim" && k === "e") toggleSkimmed();
    else if (ui.mode === "skim" && k === "n") neighborSeg(1);
    else if (ui.mode === "skim" && k === "p") neighborSeg(-1);
    else used = false;
    if (used) e.preventDefault();
  });

  // ------------------------------------------------------------------ export and import
  const segOf = (k) => { const si = segByKey.get(k); return si != null ? SEGS[si] : null; };
  const splitKey = (k) => [k.split("|")[0], k.split("|").slice(1).join("|")];
  function exportData() {
    return {
      format: D.format,
      exported_at: iso(),
      site: {
        build_id: B.id, built_at: B.built_at, root: B.root, labels: B.labels, sealed_included: B.sealed,
        datasets: D.datasets, page: decodeURI(location.pathname),
      },
      items: ITEMS.map((it) => {
        const s = SEGS[it.seg];
        const v = store.v[it.key] || {};
        const off = v.verdict === "time_off" && v.corrected_frame != null;
        return {
          dataset: it.ds, seg_id: it.seg_id, video: s.path, kind: it.kind, label_t: it.t, file_t: it.file_t,
          frame: it.frame, frame_named: it.named, fps: s.fps, f0: s.f0, f1: s.f1,
          type: it.type, confidence: it.conf, annotator_note: it.note,
          verdict: v.verdict || null, verdict_text: v.verdict ? vtext(v.verdict, it.kind) : null,
          corrected_t: off ? v.corrected_t : null,
          corrected_file_t: off ? r3(v.corrected_frame / s.fps) : null,
          corrected_frame: off ? v.corrected_frame : null,
          corrected_minus_label_s: off ? r3(v.corrected_t - it.t) : null,
          corrected_type: v.verdict === "wrong_type" ? v.corrected_type || null : null,
          note: v.note || "", set_at: v.set_at || null, cleared_at: v.cleared_at || null, note_at: v.note_at || null,
          judged_label: v.verdict || v.note ? v.label || null : null,
        };
      }),
      missing_falls: liveMissing().map((m) => {
        const s = segOf(m.ds + "|" + m.seg_id);
        return {
          id: m.id, dataset: m.ds, seg_id: m.seg_id, video: s ? s.path : m.video || null, t: m.t, file_t: m.file_t,
          frame: m.frame, note: m.note || "", added_at: m.added_at, moved_at: m.moved_at || null, note_at: m.note_at || null,
        };
      }),
      removed_missing_falls: store.missing.filter((m) => m.removed_at).map((m) => ({
        id: m.id, dataset: m.ds, seg_id: m.seg_id, frame: m.frame, t: m.t, note: m.note || "", added_at: m.added_at, removed_at: m.removed_at,
      })),
      skimmed_segments: Object.keys(store.skimmed).map((k) => {
        const s = segOf(k);
        const [ds, sid] = splitKey(k);
        return { dataset: ds, seg_id: sid, video: s ? s.path : null, duration_s: s ? s.dur : null, at: store.skimmed[k] };
      }),
      unskimmed_segments: Object.keys(store.unskimmed).map((k) => {
        const [ds, sid] = splitKey(k);
        return { dataset: ds, seg_id: sid, at: store.unskimmed[k] };
      }),
      unmatched_imports: store.unmatched,
    };
  }
  $("export").addEventListener("click", () => {
    if (document.activeElement === $("inote")) saveNote();
    const data = exportData();
    const stamp = data.exported_at.replace(/[-:]/g, "").slice(0, 15);
    const name = `label-audit-${B.id}-${stamp}.json`;
    const blob = new Blob([JSON.stringify(data, null, 1)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
    store.last_export = data.exported_at;
    save(false);
    notice(`Exported <span class="mono">${esc(name)}</span> to your downloads folder: ${data.items.filter((x) => x.verdict).length} verdicts, ${data.items.filter((x) => x.note).length} notes, ${data.missing_falls.length} missing falls, ${data.skimmed_segments.length} skimmed segments.`, "", "exportnote");
  });
  $("import").addEventListener("click", () => $("importfile").click());
  $("importfile").addEventListener("change", async (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    const text = await f.text();
    e.target.value = "";
    importText(text, f.name);
  });
  function importText(text, source) {
    let data = null;
    try { data = JSON.parse(text); } catch (err) { data = null; }
    if (!data || data.format !== D.format || !Array.isArray(data.items)) {
      notice(`<b>${esc(source)} is not a label audit export.</b> Nothing was changed.`, "bad", "importnote");
      return null;
    }
    const res = merge(data, source);
    save(true);
    refreshAll();
    const n = (k, one, many) => `${k} ${k === 1 ? one : many}`;
    const parked = res.changed + res.unmatched;
    notice(`Imported <span class="mono">${esc(source)}</span>: ${n(res.items, "verdict or note", "verdicts or notes")}, ${n(res.missing, "missing fall", "missing falls")}, ${n(res.skimmed, "skimmed segment", "skimmed segments")}.` +
      (res.kept ? ` ${res.kept} item${res.kept === 1 ? "" : "s"} already had the same or a newer change in this browser and ${res.kept === 1 ? "was" : "were"} kept as ${res.kept === 1 ? "it was" : "they were"}.` : "") +
      (res.changed ? ` <b>${n(res.changed, "entry was", "entries were")} not applied because the label changed since ${res.changed === 1 ? "it was" : "they were"} made.</b>` : "") +
      (res.unmatched ? ` <b>${n(res.unmatched, "entry matches", "entries match")} nothing on this page.</b>` : "") +
      (parked ? ` ${parked === 1 ? "It is" : "They are"} listed below.` : " Every entry matched a label that has not changed."),
    parked ? "bad" : "", "importnote");
    return res;
  }
  function findItem(ds, segId, kind, t) {
    return ITEMS.findIndex((it) => it.ds === ds && it.seg_id === segId && it.kind === kind && Math.abs(it.t - Number(t)) < 5e-4);
  }
  // The label an exported verdict was made against: recorded with the verdict, or else the
  // label fields the exporting page carried for that item.
  function snapshotOf(e) {
    if (e.judged_label) return e.judged_label;
    if (e.video !== undefined && e.f0 !== undefined && e.frame !== undefined) {
      return { path: e.video, f0: e.f0, fps: e.fps, frame: e.frame, named: e.frame_named, type: e.type || null };
    }
    return null;
  }
  function merge(data, source) {
    const res = { items: 0, kept: 0, missing: 0, skimmed: 0, unmatched: 0, changed: 0 };
    const srcLabels = (data.site || {}).labels;
    // Whether the label file holding this dataset is byte for byte the one this page was built from.
    const fileSame = (ds) => {
      if (!Array.isArray(srcLabels)) return false;
      const a = srcLabels.find((f) => (f.datasets || []).includes(ds));
      const b = B.labels.find((f) => (f.datasets || []).includes(ds));
      return !!(a && b && a.sha256 === b.sha256);
    };
    const sigs = new Set(store.unmatched.map((u) => JSON.stringify(stable([u.what, u.entry]))));
    const park = (what, entry, reason, changed) => {
      const sig = JSON.stringify(stable([what, entry]));
      if (!sigs.has(sig)) { sigs.add(sig); store.unmatched.push({ what, source, entry, reason }); }
      if (changed) res.changed++; else res.unmatched++;
    };
    const gone = (ds, sid) => (segByKey.has(ds + "|" + sid) ? null : "this segment is not on this page");
    (data.items || []).forEach((e) => {
      if (!e.verdict && !e.note && !e.cleared_at && !e.note_at) return;
      const i = findItem(e.dataset, e.seg_id, e.kind, e.label_t);
      if (i < 0) {
        park("item", e, gone(e.dataset, e.seg_id) || `no ${KIND_TEXT[e.kind] || e.kind} at ${Number(e.label_t).toFixed(3)} s in this segment now`);
        return;
      }
      const it = ITEMS[i];
      const s = SEGS[it.seg];
      const cur = labelOf(it);
      const snap = snapshotOf(e);
      if (snap) {
        const d = labelDiff(snap, cur);
        if (d.length) { park("item", e, "label changed since: " + d.join(", "), true); return; }
      } else if (!fileSame(it.ds)) {
        park("item", e, "the label it judged was not recorded, and this dataset's label file is not the one it was made on", true);
        return;
      }
      if (e.verdict === "time_off" && e.corrected_frame != null && !(Number(e.corrected_frame) >= s.f0 && Number(e.corrected_frame) < s.f1)) {
        park("item", e, "its corrected frame is outside this segment now", true);
        return;
      }
      const local = store.v[it.key] || {};
      const rec = Object.assign({}, local, { ds: it.ds, seg_id: it.seg_id, kind: it.kind, t: it.t, label: cur });
      let took = false;
      const eV = Math.max(ts(e.set_at), ts(e.cleared_at));
      const lV = vStamp(local);
      if (e.verdict && VERDICTS.includes(e.verdict) && allowed(e.verdict, it.kind) && (eV > lV || (!lV && !local.verdict))) {
        VPART.forEach((k) => delete rec[k]);
        rec.verdict = e.verdict;
        rec.set_at = e.set_at || iso();
        if (e.verdict === "time_off" && e.corrected_frame != null) {
          rec.corrected_frame = Number(e.corrected_frame);
          rec.corrected_t = r3((rec.corrected_frame - s.f0) / s.fps);
        }
        if (e.verdict === "wrong_type") rec.corrected_type = e.corrected_type || defaultType(it);
        took = local.verdict !== rec.verdict || local.set_at !== rec.set_at;
      } else if (!e.verdict && e.cleared_at && eV > lV) {
        VPART.forEach((k) => delete rec[k]);
        rec.cleared_at = e.cleared_at;
        took = !!local.verdict;
        store.v[it.key] = rec; // keep the newer clear even when nothing shows
      } else if ((e.verdict || e.cleared_at) && lV) {
        res.kept++;
      }
      const eN = ts(e.note_at);
      if ((e.note || e.note_at) && (eN > ts(local.note_at) || (!local.note_at && !local.note && e.note))) {
        if ((local.note || "") !== (e.note || "")) took = true;
        rec.note = e.note || "";
        rec.note_at = e.note_at || iso();
        store.v[it.key] = rec;
      }
      if (took) { store.v[it.key] = rec; res.items++; }
    });
    (data.missing_falls || []).forEach((m) => {
      const why = gone(m.dataset, m.seg_id);
      if (why) { park("missing fall", m, why); return; }
      const s = segOf(m.dataset + "|" + m.seg_id);
      if (m.video ? m.video !== s.path : !fileSame(s.ds)) {
        park("missing fall", m, m.video ? `video was ${m.video}, now ${s.path}` : "the video it was marked on was not recorded, and this dataset's label file changed", true);
        return;
      }
      const frame = Number(m.frame);
      if (!(frame >= s.f0 && frame < s.f1)) { park("missing fall", m, "its frame is outside this segment now", true); return; }
      const rec = {
        id: m.id || "m" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
        ds: s.ds, seg_id: s.seg_id, video: s.path, frame, t: r3((frame - s.f0) / s.fps), file_t: r3(frame / s.fps),
        note: m.note || "", added_at: m.added_at || iso(),
      };
      if (m.moved_at) rec.moved_at = m.moved_at;
      if (m.note_at) rec.note_at = m.note_at;
      const j = store.missing.findIndex((x) => x.id === rec.id);
      if (j >= 0) {
        if (mStamp(rec) > mStamp(store.missing[j])) { store.missing[j] = rec; res.missing++; }
        return;
      }
      if (liveMissing().some((x) => x.ds === s.ds && x.seg_id === s.seg_id && x.frame === frame)) return;
      store.missing.push(rec);
      res.missing++;
    });
    (data.removed_missing_falls || []).forEach((m) => {
      if (!m.id || !m.removed_at) return;
      const j = store.missing.findIndex((x) => x.id === m.id);
      if (j < 0) {
        store.missing.push({ id: m.id, ds: m.dataset, seg_id: m.seg_id, frame: m.frame, t: m.t, note: m.note || "", added_at: m.added_at, removed_at: m.removed_at });
      } else if (ts(m.removed_at) > mStamp(store.missing[j])) {
        store.missing[j] = Object.assign({}, store.missing[j], { removed_at: m.removed_at });
      }
    });
    const skimAt = (k) => Math.max(ts(store.skimmed[k]), ts(store.unskimmed[k]));
    (data.skimmed_segments || []).forEach((x) => {
      const why = gone(x.dataset, x.seg_id);
      if (why) { park("skimmed segment", x, why); return; }
      const k = x.dataset + "|" + x.seg_id;
      const s = segOf(k);
      const moved = x.video ? x.video !== s.path : false;
      const resized = x.duration_s != null ? Math.abs(Number(x.duration_s) - s.dur) > 0.002 : !fileSame(s.ds);
      if (moved || resized) {
        park("skimmed segment", x, x.duration_s != null ? `segment changed (was ${x.duration_s} s of ${x.video || "?"}, now ${s.dur} s of ${s.path})` : "this dataset's label file changed, so the segment may have changed", true);
        return;
      }
      const at = x.at || iso();
      if (ts(at) > skimAt(k) || (!store.skimmed[k] && !store.unskimmed[k])) {
        store.skimmed[k] = at;
        delete store.unskimmed[k];
        res.skimmed++;
      }
    });
    (data.unskimmed_segments || []).forEach((x) => {
      const k = x.dataset + "|" + x.seg_id;
      if (!segByKey.has(k) || !x.at || ts(x.at) <= skimAt(k)) return;
      delete store.skimmed[k];
      store.unskimmed[k] = x.at;
    });
    (data.unmatched_imports || []).forEach((u) => {
      const sig = JSON.stringify(stable([u.what, u.entry]));
      if (!sigs.has(sig)) { sigs.add(sig); store.unmatched.push(u); }
    });
    return res;
  }

  // Work saved by another build of this page in this browser (a rebuild gets a new storage key).
  function otherBuilds() {
    const out = [];
    try {
      for (let i = 0; i < localStorage.length; i++) {
        const k = localStorage.key(i);
        if (!k || !k.startsWith(PREFIX) || k === STORE_KEY) continue;
        const s = normalize(parse(localStorage.getItem(k)));
        // Offered again when that build saved more work after it was brought in (a tab still open on it).
        if (mergedAt(k) && ts(s.saved_at) <= ts(mergedAt(k))) continue;
        const n = Object.values(s.v).filter((r) => r.verdict || r.note).length + s.missing.filter((m) => !m.removed_at).length + Object.keys(s.skimmed).length;
        if (n) out.push({ key: k, s, n });
      }
    } catch (e) { /* storage blocked */ }
    return out;
  }
  // When the work of another build was last brought in (an earlier page version kept a list).
  function mergedAt(k) {
    const m = S.merged;
    if (Array.isArray(m)) return m.includes(k) ? "9999-12-31T00:00:00Z" : null;
    return (m || {})[k] || null;
  }
  function asExport(s) {
    return {
      format: D.format,
      site: { labels: s.labels || null },
      items: Object.values(s.v).map((r) => ({
        dataset: r.ds, seg_id: r.seg_id, kind: r.kind, label_t: r.t, verdict: r.verdict || null,
        corrected_frame: r.corrected_frame, corrected_type: r.corrected_type, note: r.note || "",
        set_at: r.set_at || null, cleared_at: r.cleared_at || null, note_at: r.note_at || null, judged_label: r.label || null,
      })),
      missing_falls: s.missing.filter((m) => !m.removed_at).map((m) => ({
        id: m.id, dataset: m.ds, seg_id: m.seg_id, video: m.video || null, frame: m.frame, t: m.t, note: m.note,
        added_at: m.added_at, moved_at: m.moved_at || null, note_at: m.note_at || null,
      })),
      removed_missing_falls: s.missing.filter((m) => m.removed_at).map((m) => ({ id: m.id, dataset: m.ds, seg_id: m.seg_id, frame: m.frame, t: m.t, removed_at: m.removed_at })),
      skimmed_segments: Object.keys(s.skimmed).map((k) => { const [ds, sid] = splitKey(k); return { dataset: ds, seg_id: sid, at: s.skimmed[k] }; }),
      unskimmed_segments: Object.keys(s.unskimmed || {}).map((k) => { const [ds, sid] = splitKey(k); return { dataset: ds, seg_id: sid, at: s.unskimmed[k] }; }),
      unmatched_imports: s.unmatched || [],
    };
  }
  function offerOtherBuilds() {
    otherBuilds().forEach((o) => {
      const when = (o.s.built_at || "").replace("T", " ").slice(0, 16) || "unknown time";
      const box = notice(`This browser also holds work from another build of this page (built ${esc(when)}): ${o.n} saved entr${o.n === 1 ? "y" : "ies"}. ` +
        `<button class="tbtn sm" type="button" data-bring>Bring it into this page</button>`, "", "other-" + o.key.slice(PREFIX.length));
      box.querySelector("[data-bring]").addEventListener("click", () => {
        if (!S.merged || Array.isArray(S.merged)) S.merged = {};
        S.merged[o.key] = o.s.saved_at || iso();
        importText(JSON.stringify(asExport(o.s)), "the build of " + when);
        box.remove();
      });
    });
  }

  // ------------------------------------------------------------------ other tabs
  // Redraw everything that shows saved work (after another tab or an import changed it).
  function refreshAll() {
    rowEls.forEach((el, i) => updateRow(i));
    applyFilters();
    renderItemPanel();
    if (!$("mlist").contains(document.activeElement)) renderSkimPanel();
    renderUnmatched();
    renderStorage();
    drawAll();
  }
  // Another tab of this page saved: combine its work with this tab's, and write the result back
  // when this tab holds something the other did not have, so both end up with everything.
  let otherTabNoted = false;
  window.addEventListener("storage", (e) => {
    if (e.key && e.key.startsWith(PREFIX) && e.key !== STORE_KEY) {
      offerOtherBuilds(); // a tab still open on another build saved work
      return;
    }
    if (e.key !== STORE_KEY || !e.newValue) return;
    const raw = parse(e.newValue);
    if (!raw) return;
    const other = normalize(raw);
    const before = canon(store);
    mergeInto(store, other);
    const now = canon(store);
    if (now !== before) refreshAll();
    if (now !== canon(other)) writeStore();
    if (!otherTabNoted) {
      otherTabNoted = true;
      notice("This page is also open in another tab or window. Work from both is combined as you go, so nothing is lost. Filters and settings stay separate in each tab.", "", "othertab");
    }
  });

  // ------------------------------------------------------------------ start
  rowEls.forEach((el, i) => updateRow(i));
  renderStorage();
  renderUnmatched();
  offerOtherBuilds();
  setMode(ui.mode, true);
  applyFilters();
  renderSpeeds();
  renderKeys();
  // A link to one item (#item=KEY, add &play=0 to open on the labeled frame) or segment (#seg=KEY).
  function route() {
    const h = new URLSearchParams(location.hash.slice(1));
    if (h.get("item")) {
      const i = ITEMS.findIndex((it) => it.key === h.get("item"));
      if (i >= 0) { selectItem(i, { play: h.get("play") !== "0" }); return true; }
    }
    if (h.get("seg")) {
      const si = segByKey.get(h.get("seg"));
      if (si != null) {
        const f = Number(h.get("frame"));
        selectSeg(si, Number.isFinite(f) && h.get("frame") ? f : undefined);
        return true;
      }
    }
    return false;
  }
  window.addEventListener("hashchange", route);
  (function start() {
    if (route()) { document.body.dataset.ready = "1"; return; }
    if (ui.mode === "skim") {
      const si = segByKey.has(S.last_seg) ? segByKey.get(S.last_seg) : SEGS.findIndex((s) => s.skim);
      if (si >= 0) selectSeg(si);
      else setMode("check");
    } else {
      const last = ITEMS.findIndex((it) => it.key === S.last_item);
      const i = last >= 0 ? last : firstVisible();
      if (i >= 0) selectItem(i, { play: false });
    }
    document.body.dataset.ready = "1";
  })();
})();
