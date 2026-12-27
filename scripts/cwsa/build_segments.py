"""CWSA pass labels -> evaluation segments (the schema of data/labels/eval/cwsa.segments.json).

usage: .venv/bin/python scripts/cwsa/build_segments.py [--labels data/labels/eval/cwsa2.labels.json]
           [--passes data/cwsa/passes.csv] [--out data/labels/eval/cwsa2.segments.json]
           [--cache runs/cache/yolov8n-960] [--dataset cwsa2] [--check]

One segment per usable pass: frames [f_start, f_end) from passes.csv (f_end is the hard cut, exclusive), every time in
seconds from frame f0. Label times in the labels file are absolute video seconds (frame / fps).

Falls: the final event (fall_t) plus `other_falls`. end_type wipeout -> "wipeout"; deliberate_drop -> "drop";
unclear with a fall_t -> "drop" with its confidence (a rider-down event either way); unclear without fall_t and
upright_at_cut -> no event. post_s = footage after the fall: to the segment end for the final fall, to the other
fall's end_t (the dissolve or cut that ends that footage) otherwise. pre_ride_s = riding before the fall inside its
riding interval. Riding intervals keep not_visible time inside them; not_visible is carried as its own field.
rider_size / rider_height_frac_median are measured from the detection cache (median height of the tallest person box,
conf >= 0.25, over riding frames: small < 0.15, medium 0.15-0.35, large >= 0.35), as for the first CWSA set.
--check only validates the labels and prints problems, writing nothing.
When data/cwsa/cwsa2_split.csv exists (scripts/cwsa/split_cwsa2.py), the output is two files, cwsa2dev.segments.json
(for tuning) and cwsa2test.segments.json (sealed: score it once, with settings already chosen).
After writing, scripts/cwsa/cut_fades.py ends each pass before its fade to black (--no-fade-cut skips this).
"""
import argparse, csv, json, os, statistics as st, sys

FALL_TYPE = {"wipeout": "wipeout", "deliberate_drop": "drop", "unclear": "drop"}


def r2(x):
    return round(x + 0.0, 2)


def build(L, P, cache, dataset, problems):
    vid = L["id"]
    row = P[vid]
    fps = float(row["fps"]); f0 = int(row["f_start"]); f1 = int(row["f_end"])
    t0 = f0 / fps; dur = (f1 - f0) / fps
    rel = lambda t: r2(min(max(t - t0, 0.0), dur))

    if L.get("riding"):
        riding_abs = [list(iv) for iv in L["riding"]]
    else:
        riding_abs = [[L["riding_start_t"], L["riding_end_t"]]]
    riding = [[rel(a), rel(b)] for a, b in riding_abs]
    for a, b in riding:
        if b <= a:
            problems.append(f"{vid}: empty riding interval {a}-{b}")
    starts_riding = bool(riding and riding[0][0] <= 0.2)

    events = []
    for o in L.get("other_falls") or []:
        if "end_t" not in o:
            problems.append(f"{vid}: other fall at {o['t']} has no end_t (footage end); using the segment end")
        events.append(dict(t=o["t"], type=o.get("type", "wipeout"), confidence=o.get("confidence", "medium"),
                           rider_visible_after=o.get("rider_visible_after", True), end=o.get("end_t"),
                           note=o.get("note", "")))
    et = L.get("end_type")
    if L.get("fall_t") is not None:
        if et == "upright_at_cut":
            problems.append(f"{vid}: fall_t given but end_type upright_at_cut; fall ignored")
        else:
            note = "End of pass." if et != "unclear" else "End of pass; fall vs deliberate sink not decidable (end_type unclear)."
            events.append(dict(t=L["fall_t"], type=FALL_TYPE[et], confidence=L.get("fall_confidence", "medium"),
                               rider_visible_after=L.get("rider_visible_after", True), end=None, note=note))
    elif et in ("wipeout", "deliberate_drop"):
        problems.append(f"{vid}: end_type {et} without fall_t")

    falls = []
    for e in sorted(events, key=lambda e: e["t"]):
        t = rel(e["t"])
        end = dur if e["end"] is None else rel(e["end"])
        k = next((j for j, (a, b) in enumerate(riding) if a - 0.3 <= t <= b + 0.6), None)
        if k is None:
            problems.append(f"{vid}: fall at {e['t']} is outside every riding interval")
        if e["t"] < t0 or e["t"] > f1 / fps:
            problems.append(f"{vid}: fall at {e['t']} outside the frame bounds {t0:.2f}-{f1 / fps:.2f}")
        falls.append({"t": t, "type": e["type"], "confidence": e["confidence"],
                      "rider_visible_after": e["rider_visible_after"], "post_s": r2(max(end - t, 0.0)),
                      "pre_ride_s": None if k is None else r2(t - riding[k][0]),
                      "starts_riding": bool(k == 0 and starts_riding), "note": e["note"]})
    if L.get("fall_t") is not None and L.get("footage_after_s") is not None and falls:
        fin = [f for f in falls if f["t"] == rel(L["fall_t"])]
        if fin and abs(fin[0]["post_s"] - L["footage_after_s"]) > 0.35:
            problems.append(f"{vid}: footage_after_s {L['footage_after_s']} vs computed post_s {fin[0]['post_s']}")

    size, med = "unknown", None
    cp = os.path.join(cache, vid + ".json") if cache else None
    if cp and os.path.exists(cp):
        fr = json.load(open(cp))["frames"]
        H = int(row["height"]); hs = []
        for a, b in riding_abs:
            for i in range(max(int(a * fps), f0), min(int(b * fps), f1, len(fr))):
                p = [d[3] - d[1] for d in fr[i] if d[5] == "person" and d[4] >= 0.25]
                if p:
                    hs.append(max(p) / H)
        if hs:
            med = round(st.median(hs), 3)
            size = "small" if med < 0.15 else ("medium" if med < 0.35 else "large")

    rope = L.get("rope_until_t")
    rel_nv = [[rel(a), rel(b)] for a, b in (L.get("not_visible") or [])]
    reviewed = "reviewed against detections and by eye" + (f"; {len(L['changes'])} edit(s)" if L.get("changes") else "")
    agreement = L.get("agreement") or f"single annotator ({L.get('labeled_by', 'unknown')}), {reviewed}"
    return {"seg_id": vid, "clip_id": vid, "source": "cwsa-" + vid, "path": f"data/raw/cwsa/{vid}.mp4",
            "f0": f0, "f1": f1, "fps": fps, "duration_s": r2(dur), "kind": "wakesurf", "camera": L.get("camera", ""),
            "slow_motion": False, "rider_size": size, "rider_height_frac_median": med,
            "other_people": bool(L.get("other_people", False)), "holding_rope": False,
            "rope_until_s": None if rope is None else rel(rope),
            "discipline": "skim" if row.get("skim") == "1" else "surf", "riding": riding, "falls": falls,
            "starts": [rel(s) for s in L.get("starts", [])], "swimming": [], "starts_riding": starts_riding,
            "agreement": agreement, "note": L.get("note", ""), "dataset": dataset, "batch": f"batch{L.get('batch', '?')}",
            "stratum": row["stratum"], "not_visible": rel_nv, "backlit": bool(L.get("backlit_or_dark", False))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels/eval/cwsa2.labels.json")
    ap.add_argument("--passes", default="data/cwsa/passes.csv")
    ap.add_argument("--out", default="data/labels/eval/cwsa2.segments.json")
    ap.add_argument("--cache", default="runs/cache/yolov8n-960")
    ap.add_argument("--dataset", default="cwsa2")
    ap.add_argument("--split", default="data/cwsa/cwsa2_split.csv",
                    help="id,split table from split_cwsa2.py; when the file exists, write <dataset>dev and "
                         "<dataset>test segment files next to --out in place of the single file")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-fade-cut", action="store_true",
                    help="keep the end-of-pass fade frames (default: scripts/cwsa/cut_fades.py removes them)")
    a = ap.parse_args()
    doc = json.load(open(a.labels))
    labels = doc["passes"] if isinstance(doc, dict) else doc
    P = {r["id"]: r for r in csv.DictReader(open(a.passes))}
    problems, segs, seen = [], [], set()
    for L in labels:
        if L["id"] in seen:
            problems.append(f"{L['id']}: duplicate entry"); continue
        seen.add(L["id"])
        if L["id"] not in P:
            problems.append(f"{L['id']}: not in {a.passes}"); continue
        if not L.get("usable", True):
            continue
        segs.append(build(L, P, a.cache, a.dataset, problems))
    for p in problems:
        print("PROBLEM", p)
    if a.check:
        sys.exit(1 if problems else 0)
    outputs = {a.out: segs}
    if os.path.exists(a.split):
        side = {r["id"]: r["split"] for r in csv.DictReader(open(a.split))}
        missing = [s["clip_id"] for s in segs if s["clip_id"] not in side]
        if missing:
            sys.exit(f"{a.split} has no row for {missing}: rerun scripts/cwsa/split_cwsa2.py")
        outputs = {}
        for name in ("dev", "test"):
            part = [dict(s, dataset=a.dataset + name) for s in segs if side[s["clip_id"]] == name]
            outputs[os.path.join(os.path.dirname(a.out), f"{a.dataset}{name}.segments.json")] = part
        if os.path.exists(a.out):
            os.remove(a.out)  # two files holding the same segments would collide in evalkit
    for out, part in outputs.items():
        with open(out, "w") as fh:
            json.dump(part, fh, indent=1, ensure_ascii=False); fh.write("\n")
        ride = sum(b - a for s in part for a, b in s["riding"])
        ev = [f for s in part for f in s["falls"]]
        print(f"{out}: {len(part)} segments; riding {ride / 60:.2f} min; events {len(ev)} "
              f"({sum(f['type'] == 'wipeout' for f in ev)} wipeouts, {sum(f['type'] == 'drop' for f in ev)} drops)")
    print(f"{len(problems)} problem(s)")
    if not a.check and not a.no_fade_cut:
        # End every pass before the editor's fade to black (see cut_fades.py for why).
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        subprocess.run([sys.executable, os.path.join(here, "cut_fades.py"), *outputs], check=True)


if __name__ == "__main__":
    main()
