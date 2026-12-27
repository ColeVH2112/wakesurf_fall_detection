"""Score replay events against the labeled falls and riding time.

Scene clips from fail compilations cut away about 1.3 s (median) after each
fall, so full alerts can only be judged on the few falls with enough footage
afterwards. The headline score therefore has two layers (ported unchanged from
the prototype harness):

TRIGGER (well powered): did a fall_suspected start within [fall - slack, fall + 1.0 s],
    on wipeouts with >= 1.0 s of footage after and a rider who could have been
    riding (warm-started shot, or >= 1.6 s of labeled riding before the fall)?
    Plus spurious suspicions: those starting inside labeled riding with no
    wipeout in [s - 1.0, s + slack].
ALERT (small n): rider_down within [fall - slack, fall + 3.0 s] on wipeouts with
    >= 2.0 s of footage after. Every unmatched alert is a false alarm; one up to
    3 s before a fall is PREMATURE and still a false alarm.

Only wipeouts on wakesurf, non-slow-motion shots count in those layers. On top
of them this module adds what the held-out test needed: false alarms per riding
hour with an exact Poisson interval and a bootstrap over whole videos, Wilson
intervals, per-dataset and per-source breakdowns, a recall-first view that asks,
for every labeled fall of any type, whether ANY warning was raised and when, and

ALERT_recall_enough_footage: rider_down on wipeouts where the label alone says an
    alert was possible: a rider who could have been riding and at least the
    configured machine's fastest fall-to-alert path of footage after the fall
    (see replay.min_alert_delay_s). A hit needs a matched alert before the
    footage ends. Whether the system raised a suspicion plays no part, so a
    fall the detector missed entirely is a miss here, not a dropped fall.

The layers above count wipeouts only and call an alert next to a drop a false
alarm. A driver needs the alert either way (the rider is in the water), so a
second view matches alerts to every labeled fall:

ALERT_recall_any_type: rider_down within [fall - slack, fall + 3.0 s] on falls of
    any type with a rider who could have been riding and >= 2.0 s of footage after.
false_alarms_while_riding: alerts left over from that matching that start inside
    a labeled riding interval. These are the alarms a driver would learn to ignore.
alerts_outside_riding: the other leftovers (rider waiting in the water, on the
    platform, boat idle, footage after the last ride), per session hour.
alerts_after_rider_left: the part of alerts_outside_riding within LEFT_S after a
    rider rode out of the picture. The labeled riding ends there, but the rider
    is still up, so to the driver these are false alarms during a ride.
"""

from __future__ import annotations

from statistics import median

from .stats import bootstrap_rate_per_hour, poisson_rate_ci, wilson

PRE_MIN, POST_MIN, WINDOW, TRIG_WINDOW, TRIG_POST = 1.6, 2.0, 3.0, 1.0, 1.0
WARN_WINDOW = 3.0  # recall-first view: a warning this long after the fall still counts
PREMATURE_S = 3.0  # an unmatched alert this close before a fall is "premature"
NEAR_EVENT_S = 10.0  # an alert this long after a non-wipeout event is reported as near it
LEFT_S = 10.0  # an unmatched alert this long after a rider left the picture is about that rider


def _group() -> dict:
    return dict(trig_hit=0, trig_n=0, spurious=0, riding_s=0.0, fa=0, tp=0, fn=0,
                warned=0, falls=0, videos={})


def _group_summary(v: dict) -> dict:
    return {
        "trigger": f"{v['trig_hit']}/{v['trig_n']}",
        "spurious": v["spurious"],
        "riding_s": round(v["riding_s"], 1),
        "alerts": f"{v['tp']}/{v['tp'] + v['fn']}",
        "false_alarms": v["fa"],
    }


def _fa_when(t: float, seg: dict, wipe: list[dict], others: list[dict], slack: float) -> str:
    """Why an unmatched alert happened, by where it falls on the label timeline."""
    if any(f["t"] - PREMATURE_S <= t < f["t"] - slack for f in wipe):
        return "premature"
    if any(f["t"] - slack <= t <= f["t"] + NEAR_EVENT_S for f in others):
        return "near_non_wipeout_event"
    riding = seg["riding"]
    if any(a <= t <= b for a, b in riding):
        return "during_riding"
    if not riding:
        return "no_riding_labeled"
    if t > max(b for _, b in riding):
        return "after_visible_ride"
    if t < min(a for a, _ in riding):
        return "before_riding"
    return "gap_between_riding"


def score(
    run: dict,
    segs: list[dict],
    slack: float = 0.3,
    include_slow: bool = False,
    min_alert_delay_s: float | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[dict, list[dict]]:
    """(summary, rows) for a results dict {"results": [{"seg_id","warm","events"}]}.

    The keys from the prototype (TRIGGER_*, ALERT_*, spurious_*, false_alarms,
    by_source, ...) keep their exact definitions and values. `min_alert_delay_s`
    (the machine's fastest fall-to-alert path) sets which falls count toward
    ALERT_recall_enough_footage; without it that layer is left empty.
    """
    by_id = {s["seg_id"]: s for s in segs}
    rows, lat, trig_lat, warn_lat = [], [], [], []
    T = dict(tp=0, fn=0, fa=0, premature=0, short_alert=0, offdomain=0, riding_s=0.0,
             trig_hit=0, trig_n=0, spurious=0, by_source={})
    by_dataset: dict[str, dict] = {}
    videos: dict[str, list] = {}  # video id -> [false alarms, riding s]
    fa_when: dict[str, int] = {}
    ev = dict(n=0, hit=0)  # wipeouts with enough footage for the machine to alert
    # Any-type view: alerts matched to every labeled fall, leftovers split by riding.
    at = dict(n=0, hit=0, by_type={}, lat=[], fa_riding=0, fa_riding_near_fall=0, outside=0,
              after_left=0, session_s=0.0)
    rf = dict(n=0, warned=0, pre_n=0, pre_warned=0, trig=0, by_type={})
    for r in run["results"]:
        s = by_id.get(r["seg_id"])
        if s is None:
            continue
        alerts = sorted(e["t"] for e in r["events"] if e["kind"] == "rider_down")
        susp = sorted(e["t"] for e in r["events"] if e["kind"] == "fall_suspected")
        if s["kind"] != "wakesurf" or (s["slow_motion"] and not include_slow):
            T["offdomain"] += len(alerts)
            continue
        src = T["by_source"].setdefault(s["source"], _group())
        dset = by_dataset.setdefault(s.get("dataset", "?"), _group())
        groups = (src, dset)
        ride = sum(b - a for a, b in s["riding"])
        T["riding_s"] += ride
        for g in groups:
            g["riding_s"] += ride
        vid = videos.setdefault(s["clip_id"], [0, 0.0])
        vid[1] += ride
        end_t = (s["f1"] - s["f0"]) / s["fps"]
        at["session_s"] += end_t
        used_any = [False] * len(alerts)
        wipe = sorted((f for f in s["falls"] if f["type"] == "wipeout"), key=lambda x: x["t"])
        others = [f for f in s["falls"] if f["type"] != "wipeout"]
        used = [False] * len(alerts)
        frow = []
        for f in wipe:
            pre_ok = (r.get("warm") and f.get("starts_riding")) or (
                f["pre_ride_s"] is not None and f["pre_ride_s"] >= PRE_MIN
            )
            hit = None
            for i, t in enumerate(alerts):
                if not used[i] and f["t"] - slack <= t <= f["t"] + WINDOW:
                    used[i] = True
                    hit = t
                    break
            first_susp = next(
                (t for t in susp if f["t"] - slack <= t <= f["t"] + TRIG_WINDOW), None
            )
            status = "not_evaluable"
            if pre_ok and f["post_s"] >= TRIG_POST:
                T["trig_n"] += 1
                for g in groups:
                    g["trig_n"] += 1
                if first_susp is not None:
                    T["trig_hit"] += 1
                    for g in groups:
                        g["trig_hit"] += 1
                    trig_lat.append(max(first_susp - f["t"], 0.0))
            if pre_ok and f["post_s"] >= POST_MIN:
                if hit is not None:
                    T["tp"] += 1
                    for g in groups:
                        g["tp"] += 1
                    lat.append(max(hit - f["t"], 0.0))
                    status = "TP"
                else:
                    T["fn"] += 1
                    for g in groups:
                        g["fn"] += 1
                    status = "FN"
            elif hit is not None:
                T["short_alert"] += 1
                status = "alert_on_short_clip"
            # Alert-evaluable from the labels and the config only: the rider
            # could have been riding and the footage after the fall is at least
            # the machine's fastest fall-to-alert path. What the system did
            # (suspected or not) never removes a fall from this denominator.
            evaluable = bool(
                pre_ok and min_alert_delay_s is not None
                and f["post_s"] >= min_alert_delay_s - 1e-6
            )
            alert_in_footage = hit is not None and hit <= f["t"] + f["post_s"] + 1e-6
            if evaluable:
                ev["n"] += 1
                ev["hit"] += alert_in_footage
            # Diagnostic only: how much footage the suspicion left for confirming.
            after_susp = (
                None if first_susp is None else round(f["t"] + f["post_s"] - first_susp, 3)
            )
            frow.append({"t": f["t"], "status": status, "alert": hit, "first_suspicion": first_susp,
                         "pre": f["pre_ride_s"], "post": f["post_s"], "pre_ok": bool(pre_ok),
                         "footage_after_suspicion_s": after_susp, "alert_evaluable": evaluable,
                         "alert_in_footage": alert_in_footage})
        fa = [t for i, t in enumerate(alerts) if not used[i]]
        prem = [t for t in fa if any(f["t"] - PREMATURE_S <= t < f["t"] - slack for f in wipe)]
        T["fa"] += len(fa)
        T["premature"] += len(prem)
        for g in groups:
            g["fa"] += len(fa)
        vid[0] += len(fa)
        fa_detail = []
        for t in fa:
            when = _fa_when(t, s, wipe, others, slack)
            fa_when[when] = fa_when.get(when, 0) + 1
            fa_detail.append({"t": t, "when": when})
        # A suspicion is spurious if it starts inside labeled riding and no
        # wipeout follows within slack..+TRIG_WINDOW.
        spur = [
            t for t in susp
            if any(a <= t <= b for a, b in s["riding"])
            and not any(f["t"] - slack <= t <= f["t"] + TRIG_WINDOW for f in wipe)
        ]
        T["spurious"] += len(spur)
        for g in groups:
            g["spurious"] += len(spur)

        # Recall-first view: every labeled fall, any type, any footage length.
        warnings = sorted(
            [(t, "fall_suspected") for t in susp] + [(t, "rider_down") for t in alerts]
        )
        rf_rows = []
        for f in sorted(s["falls"], key=lambda x: x["t"]):
            pre_ok = bool((r.get("warm") and f.get("starts_riding")) or (
                f.get("pre_ride_s") is not None and f["pre_ride_s"] >= PRE_MIN
            ))
            first = next(
                ((t, k) for t, k in warnings if f["t"] - slack <= t <= f["t"] + WARN_WINDOW), None
            )
            trig = next((t for t in susp if f["t"] - slack <= t <= f["t"] + TRIG_WINDOW), None)
            alert = next(
                (t for t in alerts if f["t"] - slack <= t <= min(f["t"] + NEAR_EVENT_S, end_t)),
                None,
            )
            hit_any = None
            for i, t in enumerate(alerts):
                if not used_any[i] and f["t"] - slack <= t <= f["t"] + WINDOW:
                    used_any[i] = True
                    hit_any = t
                    break
            alert_scorable = bool(pre_ok and f["post_s"] >= POST_MIN)
            if alert_scorable:
                at_typ = at["by_type"].setdefault(f["type"], [0, 0])
                at_typ[1] += 1
                at["n"] += 1
                if hit_any is not None:
                    at_typ[0] += 1
                    at["hit"] += 1
                    at["lat"].append(max(hit_any - f["t"], 0.0))
            typ = rf["by_type"].setdefault(f["type"], [0, 0])
            typ[1] += 1
            rf["n"] += 1
            rf["pre_n"] += pre_ok
            rf["trig"] += trig is not None
            for g in groups:
                g["falls"] += 1
            if first is not None:
                rf["warned"] += 1
                rf["pre_warned"] += pre_ok
                typ[0] += 1
                warn_lat.append(round(first[0] - f["t"], 3))
                for g in groups:
                    g["warned"] += 1
            rf_rows.append({
                "t": f["t"], "type": f["type"], "post": f["post_s"], "pre_ok": pre_ok,
                "warned": first is not None,
                "first_warning": None if first is None else first[0],
                "first_warning_kind": None if first is None else first[1],
                "warning_latency_s": None if first is None else round(first[0] - f["t"], 3),
                "suspicion_within_1s": trig is not None,
                "alert_before_footage_ends": alert,
                "alert_within_3s": hit_any,
                "alert_scorable": alert_scorable,
            })
        left = [t for i, t in enumerate(alerts) if not used_any[i]]
        fa_riding = [t for t in left if any(a <= t <= b for a, b in s["riding"])]
        outside = [t for t in left if t not in fa_riding]
        at["fa_riding"] += len(fa_riding)
        at["fa_riding_near_fall"] += sum(
            any(f["t"] - PREMATURE_S <= t < f["t"] - slack for f in s["falls"]) for t in fa_riding
        )
        at["outside"] += len(outside)
        after_left = [
            t for t in outside if any(
                e["t"] < t <= e["t"] + LEFT_S and not any(e["t"] < a <= t for a, _ in s["riding"])
                for e in s.get("left_frame") or []
            )
        ]
        at["after_left"] += len(after_left)
        rows.append({"seg": s["seg_id"], "video": s["clip_id"], "dataset": s.get("dataset"),
                     "source": s["source"], "warm": bool(r.get("warm")), "falls": frow,
                     "events": rf_rows, "false_alarms": fa, "false_alarm_details": fa_detail,
                     "false_alarms_while_riding": fa_riding, "alerts_outside_riding": outside,
                     "alerts_after_rider_left": after_left, "spurious_suspicions": spur, "riding_s": round(ride, 2)})
    n = T["tp"] + T["fn"]
    mins = T["riding_s"] / 60
    boot = bootstrap_rate_per_hour([tuple(v) for v in videos.values()], n_boot=n_boot, seed=seed)
    hours = T["riding_s"] / 3600
    summary = {
        "TRIGGER_recall": f"{T['trig_hit']}/{T['trig_n']}",
        "TRIGGER_recall_ci95": wilson(T["trig_hit"], T["trig_n"]),
        "TRIGGER_median_latency_s": round(median(trig_lat), 2) if trig_lat else None,
        "spurious_suspicions": T["spurious"],
        "spurious_suspicions_per_riding_min": round(T["spurious"] / mins, 2) if mins else None,
        "ALERT_recall": f"{T['tp']}/{n}",
        "ALERT_recall_ci95": wilson(T["tp"], n),
        "ALERT_median_latency_s": round(median(lat), 2) if lat else None,
        "false_alarms": T["fa"],
        "of_which_premature": T["premature"],
        "false_alarms_per_riding_hour": (
            round(T["fa"] / (T["riding_s"] / 3600), 1) if T["riding_s"] else None
        ),
        "false_alarms_per_riding_hour_ci95_exact": poisson_rate_ci(T["fa"], hours),
        "false_alarms_per_riding_hour_ci95_video_bootstrap": boot["ci95"],
        "video_bootstrap_degenerate": boot["degenerate"],
        "false_alarm_free_resample_share": boot["zero_share"],
        "videos": boot["n_units"],
        "false_alarms_by_when": dict(sorted(fa_when.items())),
        "riding_minutes": round(mins, 2),
        "alerts_on_falls_with_short_footage": T["short_alert"],
        "alerts_on_offdomain_or_slowmo_shots": T["offdomain"],
        "min_alert_delay_s": min_alert_delay_s,
        "ALERT_recall_enough_footage": f"{ev['hit']}/{ev['n']}",
        "ALERT_recall_enough_footage_ci95": wilson(ev["hit"], ev["n"]),
        "ALERT_recall_any_type": f"{at['hit']}/{at['n']}",
        "ALERT_recall_any_type_ci95": wilson(at["hit"], at["n"]),
        "ALERT_any_type_median_latency_s": round(median(at["lat"]), 2) if at["lat"] else None,
        "ALERT_any_type_max_latency_s": round(max(at["lat"]), 2) if at["lat"] else None,
        "ALERT_any_type_by_type": {
            k: f"{v[0]}/{v[1]}" for k, v in sorted(at["by_type"].items())
        },
        "false_alarms_while_riding": at["fa_riding"],
        "false_alarms_while_riding_within_3s_before_a_fall": at["fa_riding_near_fall"],
        "false_alarms_while_riding_per_riding_hour": (
            round(at["fa_riding"] / hours, 1) if hours else None
        ),
        "false_alarms_while_riding_per_riding_hour_ci95_exact": poisson_rate_ci(
            at["fa_riding"], hours
        ),
        "alerts_outside_riding": at["outside"],
        "alerts_after_rider_left": at["after_left"],
        "alerts_outside_riding_per_session_hour": (
            round(at["outside"] / (at["session_s"] / 3600), 1) if at["session_s"] else None
        ),
        "session_minutes": round(at["session_s"] / 60, 2),
        "ANY_WARNING_recall": f"{rf['warned']}/{rf['n']}",
        "ANY_WARNING_recall_ci95": wilson(rf["warned"], rf["n"]),
        "ANY_WARNING_recall_rider_could_ride": f"{rf['pre_warned']}/{rf['pre_n']}",
        "ANY_WARNING_median_latency_s": round(median(warn_lat), 2) if warn_lat else None,
        "ANY_WARNING_max_latency_s": round(max(warn_lat), 2) if warn_lat else None,
        "ANY_WARNING_by_type": {k: f"{v[0]}/{v[1]}" for k, v in sorted(rf["by_type"].items())},
        "suspicion_within_1s_all_falls": f"{rf['trig']}/{rf['n']}",
        "by_dataset": {
            k: {**_group_summary(v), "any_warning": f"{v['warned']}/{v['falls']}"}
            for k, v in by_dataset.items()
        },
        "by_source": {k: _group_summary(v) for k, v in T["by_source"].items()},
    }
    return summary, rows


def flat_summary(summary: dict) -> dict:
    """Scalar columns for a sweep CSV: CIs split into _lo/_hi, "k/n" kept as text
    plus a numeric fraction, nested breakdowns dropped (except by_dataset)."""
    out: dict = {}

    def put(key: str, v) -> None:
        if isinstance(v, list) and len(v) == 2:
            out[f"{key}_lo"], out[f"{key}_hi"] = v
        elif isinstance(v, str) and "/" in v and v.replace("/", "").isdigit():
            k, n = (int(x) for x in v.split("/"))
            out[key] = v
            out[f"{key}_frac"] = round(k / n, 4) if n else None
        elif isinstance(v, dict):
            return
        else:
            out[key] = v

    for key, v in summary.items():
        if key == "by_dataset":
            for d, g in v.items():
                for k2, v2 in g.items():
                    put(f"{d}.{k2}", v2)
        elif key == "false_alarms_by_when":
            for k2, v2 in v.items():
                out[f"fa_when.{k2}"] = v2
        else:
            put(key, v)
    return out
