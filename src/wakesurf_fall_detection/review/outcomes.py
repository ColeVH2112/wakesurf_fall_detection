"""Per-segment outcomes (missed fall, late alert, false alarm, ...) and plain-word explanations.

The viewer scores every run itself with one fixed definition, so runs written by
different scorers can be compared on the same page. The definitions follow the
prototype harness (runs/scratch_backup_2026-11-17/harness/scripts/metrics.py):

- a fall is WARNED when a suspicion or an alert starts in [t - SLACK, t + WARN_WINDOW].
- an alert MATCHES a fall of any type when it fires in [t - SLACK, t + MATCH_WINDOW]. It is
  LATE when it comes more than ALERT_WINDOW after the fall. The evalkit scorer matches only
  up to ALERT_WINDOW, so there a late alert leaves the fall not alerted and the alert unmatched.
- a fall is judged only when the system could have been riding-armed (warm start on a
  shot that opens mid-ride, or >= PRE_MIN of labeled riding before it) and enough
  footage follows it (WARN_POST for the warning, ALERT_POST for the alert).
- an unmatched alert on an in-domain shot is a FALSE ALARM WHILE RIDING when it starts
  inside a labeled riding interval (the kind that teaches a driver to ignore alarms),
  and an ALERT WITH NOBODY RIDING otherwise (rider in the water after a fall, waiting
  for a start, people on the swim platform, idle boat). This is the split the evalkit
  scorer uses (false_alarms_while_riding and alerts_outside_riding).
- a suspicion that starts inside labeled riding with no fall in [s - WARN_WINDOW, s + SLACK]
  is SPURIOUS.
Shots that are not wake surfing, or are slow motion, are off-domain and not scored.
"""

from __future__ import annotations

from bisect import bisect_right
from statistics import median

SLACK = 0.3
WARN_WINDOW = 1.0
ALERT_WINDOW = 3.0
MATCH_WINDOW = 10.0
PRE_MIN = 1.6
WARN_POST = 1.0
ALERT_POST = 2.0
PREMATURE_S = 3.0

# Outcome codes, most severe first. The overview sorts and filters on these.
SEVERITY = [
    "missed",
    "false_alarm",
    "late",
    "nobody_riding",
    "spurious",
    "unjudged",
    "warned",
    "caught",
    "clean",
]
OUTCOME_LABELS = {
    "missed": "Missed fall",
    "false_alarm": "False alarm while riding",
    "late": "Late alert",
    "nobody_riding": "Alert with nobody riding",
    "spurious": "Spurious suspicion",
    "unjudged": "Fall not judged",
    "warned": "Warned (footage too short to alert)",
    "caught": "Fall caught",
    "clean": "Correct (no fall, no alarm)",
    "offdomain": "Off-domain",
}
FAILURES = {"missed", "false_alarm", "late", "nobody_riding", "spurious"}

# The player's "What to look at" list, one group per kind in this order. Falls that could
# not be judged sit before the spurious suspicions so a fall is never buried under them.
ITEM_GROUPS = [
    ("missed", "Missed falls"),
    ("false_alarm", "False alarms while riding"),
    ("late", "Late alerts"),
    ("nobody_riding", "Alerts with nobody riding"),
    ("warned", "Falls warned, footage too short to alert"),
    ("unjudged", "Falls not judged"),
    ("spurious", "Spurious suspicions"),
    ("caught", "Falls caught"),
]
GROUP_ORDER = [c for c, _ in ITEM_GROUPS]
OPEN_GROUPS = {"missed", "false_alarm", "late"}
SHORT_LIST = 12  # a list this short opens every group, so short clips show everything

# States in which the dwell machine can raise a suspicion or an alert.
ARMED_STATES = {"RIDING", "FALL_SUSPECTED"}
UNARMED_STATES = {"IDLE", "STARTING", "RECOVERY"}


def event_class(kind: str) -> str | None:
    """Map an event kind to 'alert', 'suspicion' or None, tolerating new names."""
    k = kind.lower()
    if any(w in k for w in ("suppress", "clear", "cancel", "recover", "complete")):
        return None
    if k in ("rider_down", "alert", "alarm") or "rider_down" in k or k.endswith("alert"):
        return "alert"
    if any(w in k for w in ("suspect", "trigger", "suspicion", "warning")):
        return "suspicion"
    return None


def _in_riding(t: float, riding: list) -> bool:
    return any(a <= t <= b for a, b in riding)


def in_domain(seg: dict) -> bool:
    return seg.get("kind", "wakesurf") == "wakesurf" and not seg.get("slow_motion", False)


def session_seconds(seg: dict) -> float:
    """Length of the footage the run saw (the scorer's end_t)."""
    f0, f1 = int(seg.get("f0") or 0), int(seg.get("f1") or 0)
    fps = float(seg.get("fps") or 0.0)
    if f1 > f0 and fps > 0:
        return (f1 - f0) / fps
    return float(seg.get("duration_s") or 0.0)


def _idle_context(a: float, riding: list, falls: list) -> dict:
    """Where an alert with nobody riding sits on the label timeline."""
    before = [r for r in riding if r[1] < a]
    after = [r for r in riding if r[0] > a]
    if not riding:
        when = "no_riding_labeled"
    elif not before:
        when = "before_riding"
    elif not after:
        when = "after_ride_ended"
    else:
        when = "between_rides"
    prev_end = max((b for _, b in before), default=None)
    prev_fall = max((f for f in falls if f["t"] <= a), key=lambda f: f["t"], default=None)
    return {
        "when": when,
        "prev_ride_end": prev_end,
        "prev_fall": None if prev_fall is None else prev_fall["t"],
        "prev_fall_type": None if prev_fall is None else prev_fall.get("type", "fall"),
        "next_ride_start": min((s for s, _ in after), default=None),
    }


def score_segment(seg: dict, events: list[dict], warm: bool) -> dict:
    """Outcome record for one segment under one run (see module docstring)."""
    riding = seg.get("riding") or []
    falls = sorted(seg.get("falls") or [], key=lambda f: f["t"])
    alerts = sorted(e["t"] for e in events if event_class(e.get("kind", "")) == "alert")
    warns = sorted(e["t"] for e in events if event_class(e.get("kind", "")) is not None)
    susp = sorted(e["t"] for e in events if event_class(e.get("kind", "")) == "suspicion")
    ride_s = sum(b - a for a, b in riding)
    rec = {
        "in_domain": in_domain(seg),
        "riding_s": round(ride_s, 3),
        "session_s": round(session_seconds(seg), 3),
        "falls": [],
        "false_alarms": [],  # unmatched alerts that start inside labeled riding
        "nobody_riding": [],  # unmatched alerts with nobody riding
        "spurious": [],
    }
    used: set[int] = set()
    for f in falls:
        t = f["t"]
        pre = f.get("pre_ride_s")
        post = f.get("post_s")
        post = float(post) if post is not None else float(seg.get("duration_s", 1e9)) - t
        pre_ok = bool((warm and f.get("starts_riding")) or (pre is not None and pre >= PRE_MIN))
        warn = next((w for w in warns if t - SLACK <= w <= t + WARN_WINDOW), None)
        alert = None
        for i, a in enumerate(alerts):
            if i not in used and t - SLACK <= a <= t + MATCH_WINDOW:
                used.add(i)
                alert = a
                break
        warn_ok = pre_ok and post >= WARN_POST
        alert_ok = pre_ok and post >= ALERT_POST
        if alert is not None and alert - t <= ALERT_WINDOW:
            status = "caught"
        elif alert is not None:
            status = "late"
        elif alert_ok or (warn_ok and warn is None):
            status = "missed"
        elif warn_ok:
            status = "warned"
        else:
            status = "unjudged"
        why_not = None
        if not pre_ok:
            why_not = f"only {pre or 0:.1f} s of riding before the fall (needs {PRE_MIN} s)"
        elif not warn_ok:
            why_not = f"only {post:.1f} s of footage after the fall"
        rec["falls"].append(
            {
                "t": t,
                "type": f.get("type", "fall"),
                "status": status,
                "warn": warn,
                "alert": alert,
                "post_s": round(post, 2),
                "warn_latency": None if warn is None else round(max(warn - t, 0.0), 3),
                "alert_latency": None if alert is None else round(max(alert - t, 0.0), 3),
                "judged_warn": warn_ok,
                "judged_alert": alert_ok,
                "not_judged_reason": why_not,
                "note": f.get("note", ""),
            }
        )
    for i, a in enumerate(alerts):
        if i in used:
            continue
        if _in_riding(a, riding):
            premature = any(f["t"] - PREMATURE_S <= a < f["t"] - SLACK for f in falls)
            rec["false_alarms"].append({"t": a, "when": "premature" if premature else "riding"})
        else:
            rec["nobody_riding"].append({"t": a, **_idle_context(a, riding, falls)})
    for s in susp:
        if _in_riding(s, riding) and not any(
            f["t"] - SLACK <= s <= f["t"] + WARN_WINDOW for f in falls
        ):
            rec["spurious"].append({"t": s})
    rec["outcomes"] = outcome_codes(rec)
    return rec


def outcome_codes(rec: dict) -> list[str]:
    """Distinct outcome codes for a scored segment, most severe first."""
    if not rec["in_domain"]:
        return ["offdomain"]
    codes = {f["status"] for f in rec["falls"]}
    if rec["false_alarms"]:
        codes.add("false_alarm")
    if rec.get("nobody_riding"):
        codes.add("nobody_riding")
    if rec["spurious"]:
        codes.add("spurious")
    if not codes:
        codes.add("clean")
    return sorted(codes, key=SEVERITY.index)


def summarize(recs: list[dict]) -> dict:
    """Run-level numbers in the units the owner reads (counts, per hour, per minute)."""
    dom = [r for r in recs if r["in_domain"]]
    falls = [f for r in dom for f in r["falls"]]
    ride_s = sum(r["riding_s"] for r in dom)
    session_s = sum(r.get("session_s", 0.0) for r in dom)
    fa = sum(len(r["false_alarms"]) for r in dom)
    nr = sum(len(r.get("nobody_riding", [])) for r in dom)
    spur = sum(len(r["spurious"]) for r in dom)
    warn_judged = [f for f in falls if f["judged_warn"]]
    alert_judged = [f for f in falls if f["judged_alert"]]
    # Medians over judged falls only, as the harness does: an unjudged fall (too little
    # footage, or not armed) is not a fair test of how fast the system reacts.
    wl = [f["warn_latency"] for f in warn_judged if f["warn_latency"] is not None]
    al = [f["alert_latency"] for f in alert_judged if f["alert_latency"] is not None]
    hours = ride_s / 3600
    session_h = session_s / 3600
    return {
        "segments": len(recs),
        "segments_in_domain": len(dom),
        "falls_labeled": len(falls),
        "falls_warn_judged": len(warn_judged),
        "falls_warned": sum(1 for f in warn_judged if f["warn"] is not None),
        "falls_warned_any": sum(1 for f in falls if f["warn"] is not None),
        "falls_alert_judged": len(alert_judged),
        "falls_alerted": sum(1 for f in alert_judged if f["alert"] is not None),
        "falls_alerted_any": sum(1 for f in falls if f["alert"] is not None),
        "falls_missed": sum(1 for f in falls if f["status"] == "missed"),
        "falls_late": sum(1 for f in falls if f["status"] == "late"),
        "false_alarms": fa,
        "false_alarms_per_riding_hour": round(fa / hours, 1) if hours > 0 else None,
        "alerts_nobody_riding": nr,
        "alerts_nobody_riding_per_session_hour": (
            round(nr / session_h, 1) if session_h > 0 else None
        ),
        "unmatched_alerts": fa + nr,
        "spurious_suspicions": spur,
        "spurious_per_riding_min": round(spur / (ride_s / 60), 2) if ride_s > 0 else None,
        "riding_minutes": round(ride_s / 60, 2),
        "session_minutes": round(session_s / 60, 2),
        "warn_latency_median_s": round(median(wl), 2) if wl else None,
        "alert_latency_median_s": round(median(al), 2) if al else None,
    }


# ---------------------------------------------------------------- explanations


class TraceView:
    """Time-indexed access to a per-frame trace with tolerant field reads."""

    def __init__(self, trace: list[dict] | None):
        self.rows = trace or []
        self.ts = [float(r.get("t", 0.0)) for r in self.rows]

    def __bool__(self) -> bool:
        return bool(self.rows)

    def index(self, t: float) -> int:
        return bisect_right(self.ts, t + 1e-6) - 1

    def at(self, t: float) -> dict | None:
        i = self.index(t)
        return self.rows[i] if 0 <= i < len(self.rows) else None

    def window(self, t0: float, t1: float) -> list[dict]:
        i0 = bisect_right(self.ts, t0 - 1e-6)
        i1 = bisect_right(self.ts, t1 + 1e-6)
        return self.rows[i0:i1]

    def state_since(self, t: float) -> tuple[str, float] | None:
        """(state at t, time that state run began), or None before the trace starts."""
        i = self.index(t)
        if i < 0 or i >= len(self.rows):
            return None
        st = _state(self.rows[i])
        j = i
        while j > 0 and _state(self.rows[j - 1]) == st:
            j -= 1
        return st, self.ts[j]


def _present(r: dict) -> bool:
    if "track_present" in r:
        return bool(r["track_present"])
    return r.get("primary") is not None


def _longest_gap(rows: list[dict]) -> float:
    best, start = 0.0, None
    for r in rows:
        if not _present(r):
            start = r["t"] if start is None else start
            best = max(best, r["t"] - start)
        else:
            start = None
    return best


def _state(r: dict | None) -> str:
    return str(r.get("state", "?")).upper() if r else "UNKNOWN (no trace)"


def _ids(rows: list[dict]) -> list:
    out: list = []
    for r in rows:
        pid = r.get("primary_id")
        if pid is not None and (not out or out[-1] != pid):
            out.append(pid)
    return out


REASON_TEXT = {
    "class_flip": "class_flip, the box shape read as a swimmer",
    "track_lost": "track_lost, the rider box disappeared",
    "height_collapse": "height_collapse, the box shrank fast",
    "board_loose": "board_loose, a loose board was seen",
    "vanish": "vanish, the rider box disappeared",
    "shrink": "shrink, the rider box shrank well below its height before",
    "absence": "absence, the rider box disappeared",
}


def _reason_text(r: str) -> str:
    return REASON_TEXT.get(r, r)


def _reason(events: list[dict], t: float) -> str | None:
    """`meta.reason` of the latest suspicion/alert at or before t (within 5 s)."""
    best = None
    for e in events:
        if event_class(e.get("kind", "")) and t - 5.0 <= e["t"] <= t + 1e-6:
            r = (e.get("meta") or {}).get("reason")
            if r:
                best = str(r)
    return best


def _sentence(s: str) -> str:
    return s[:1].upper() + s[1:] + ("" if s.endswith(".") else ".")


def _ride_of(t: float, riding: list) -> tuple[float, float] | None:
    """The labeled ride a fall at t ends or interrupts (latest ride starting by t)."""
    rides = [(a, b) for a, b in riding if a <= t + SLACK and b >= t - SLACK]
    return max(rides, key=lambda r: r[0]) if rides else None


def _armed_seconds(trace: TraceView, t0: float, t1: float) -> float:
    rows = trace.window(t0, t1)
    if len(rows) < 2:
        return 0.0
    dt = (rows[-1]["t"] - rows[0]["t"]) / (len(rows) - 1)
    return sum(dt for r in rows if _state(r) in ARMED_STATES)


def _entry_event(events: list[dict], since: float) -> str | None:
    """How the state run at `since` began: the alert behind it, or the transition's name."""
    near = [e for e in events if abs(float(e.get("t", -1e9)) - since) <= 0.12 and e.get("kind")]
    if not near:
        return None
    kind = str(near[-1]["kind"])
    if kind == "recovery_started":
        alert = [
            e["t"]
            for e in events
            if event_class(e.get("kind", "")) == "alert" and since - 0.3 <= e["t"] <= since
        ]
        if alert:
            return f"after the alert at {alert[-1]:.1f} s"
    return f"on {kind}"


def state_story(fall: dict, trace: TraceView, events: list[dict], riding: list) -> str | None:
    """What state the system was in at the fall and for how long, in plain words."""
    t = fall["t"]
    got = trace.state_since(t) if trace else None
    if got is None:
        return None
    st, since = got
    ride = _ride_of(t, riding)
    entry = _entry_event(events, since) if since > 1e-6 else None
    how = f" {entry}" if entry else ""
    if ride and since <= ride[0] + 0.1:
        text = (
            f"in {st} for the whole ride (entered at {since:.1f} s{how}, "
            f"the ride began at {ride[0]:.1f} s)"
        )
    else:
        tail = f", entered{how}" if entry else ""
        text = f"in {st} since {since:.1f} s ({t - since:.1f} s before the fall{tail})"
    if st in UNARMED_STATES:
        text += ", so the system was not armed (not in RIDING) and could not warn"
        if ride and since > ride[0] + 0.1:
            armed = _armed_seconds(trace, ride[0], t)
            text += f". It was armed for {armed:.1f} s of the {t - ride[0]:.1f} s ride"
    return text


def explain_missed(
    fall: dict, trace: TraceView, events: list[dict], riding: list | None = None
) -> str:
    t = fall["t"]
    span = min(fall.get("post_s") or 2.0, ALERT_WINDOW)
    head = f"Missed {fall['type']} at {t:.1f} s."
    if not trace:
        return f"{head} No warning or alert, and no trace was recorded for this run."
    st = _state(trace.at(t))
    rows = trace.window(t, t + span)
    seen = sum(_present(r) for r in rows) / max(len(rows), 1)
    gap = _longest_gap(rows)
    cleared = [e["t"] for e in events if "clear" in e.get("kind", "") and t <= e["t"] <= t + span]
    story = state_story(fall, trace, events, riding or [])
    parts = [story or f"state {st} at the fall"]
    if "SUSPECT" in st:
        since = max(
            (
                e["t"]
                for e in events
                if event_class(e.get("kind", "")) == "suspicion" and e["t"] <= t
            ),
            default=None,
        )
        end = _state(rows[-1]) if rows else st
        if since is not None and end == st:
            parts.append(
                f"it had been suspicious since {since:.1f} s and never escalated to an alert"
            )
    if story is None and st in UNARMED_STATES:
        parts.append("the system was not armed (not in RIDING), so it could not warn")
    parts.append(f"rider box seen on {seen:.0%} of the next {span:.1f} s (longest gap {gap:.1f} s)")
    if seen > 0.6:
        parts.append("the box stayed, so nothing looked like the rider vanishing")
    ids = _ids(rows)
    if len(ids) > 1:
        parts.append(f"rider lock moved between tracks {ids[:4]}")
    if fall.get("warn") is not None and fall.get("alert") is None:
        parts.append(f"a warning came at {fall['warn']:.1f} s but no alert followed")
    if cleared:
        parts.append(f"suspicion cleared at {cleared[0]:.1f} s")
    return head + " " + " ".join(_sentence(p) for p in parts)


def _alert_scene(t: float, trace: TraceView, events: list[dict]) -> list[str]:
    """What the trace shows around an alert: box in view, how much it was seen, lock moves."""
    reason = _reason(events, t)
    parts = []
    if trace:
        r = trace.at(t)
        rows = trace.window(t - 3.0, t)
        seen = sum(_present(x) for x in rows) / max(len(rows), 1)
        if r is not None:
            tst = r.get("time_since_track") or 0.0
            parts.append(
                "rider box still in view at the alert"
                if _present(r)
                else f"rider box missing for {tst:.2f} s at the alert"
            )
        parts.append(f"box seen on {seen:.0%} of the 3 s before")
        ids = _ids(trace.window(t - 3.0, t + 1.0))
        if len(ids) > 1:
            parts.append(f"rider lock moved between tracks {ids[:4]}")
    if reason:
        parts.append(f"trigger reason {_reason_text(reason)}")
    return parts


def explain_false_alarm(fa: dict, trace: TraceView, events: list[dict]) -> str:
    t = fa["t"]
    note = " (within 3 s before a fall)" if fa.get("when") == "premature" else ""
    head = f"False alarm at {t:.1f} s while the rider was riding{note}."
    return " ".join([head] + [_sentence(p) for p in _alert_scene(t, trace, events)])


def _armed_at(trace: TraceView, t: float) -> float | None:
    """When the system last armed (entered RIDING) before an alert at t, if it stayed armed."""
    i = trace.index(t - 1e-3)
    live = ARMED_STATES | {"RIDER_DOWN"}
    if i < 0 or _state(trace.rows[i]) not in live:
        return None
    while i > 0 and _state(trace.rows[i - 1]) in live:
        i -= 1
    return trace.ts[i]


def explain_nobody_riding(al: dict, trace: TraceView, events: list[dict]) -> str:
    t = al["t"]
    where = []
    if al.get("when") == "no_riding_labeled":
        where.append("no riding is labeled on this segment")
    if al.get("prev_fall") is not None:
        pf = al["prev_fall"]
        where.append(f"{t - pf:.1f} s after the {al['prev_fall_type']} at {pf:.1f} s")
    elif al.get("prev_ride_end") is not None:
        pe = al["prev_ride_end"]
        where.append(f"{t - pe:.1f} s after the ride that ended at {pe:.1f} s")
    if al.get("next_ride_start") is not None:
        nxt = al["next_ride_start"]
        where.append(f"{nxt - t:.1f} s before the next ride starts at {nxt:.1f} s")
    elif al.get("when") == "after_ride_ended":
        where.append("no ride follows it")
    head = f"Alert at {t:.1f} s with nobody riding"
    head += (": " + ", ".join(where) + ".") if where else "."
    parts = [head]
    armed = _armed_at(trace, t) if trace else None
    if armed is not None:
        lead = t - armed
        parts.append(
            f"The system armed (entered RIDING) at {armed:.1f} s, {lead:.1f} s before the alert."
        )
    return " ".join(parts + [_sentence(p) for p in _alert_scene(t, trace, events)])


def explain_spurious(sp: dict, trace: TraceView, events: list[dict]) -> str:
    t = sp["t"]
    reason = _reason(events, t)
    after = [e for e in events if e["t"] > t and e.get("kind") != "fall_suspected"]
    nxt = after[0] if after else None
    parts = [f"Spurious suspicion at {t:.1f} s while the rider was riding."]
    if reason:
        parts.append(_sentence(f"reason {_reason_text(reason)}"))
    r = trace.at(t) if trace else None
    if r is not None:
        tst = r.get("time_since_track") or 0.0
        parts.append(_sentence("rider box in view" if _present(r) else f"box missing {tst:.2f} s"))
    if nxt:
        parts.append(_sentence(f"then {nxt['kind'].replace('_', ' ')} at {nxt['t']:.1f} s"))
    return " ".join(parts)


def explain_fall(
    fall: dict, trace: TraceView, events: list[dict], riding: list | None = None
) -> str:
    st = fall["status"]
    t = fall["t"]
    if st == "missed":
        return explain_missed(fall, trace, events, riding)
    if st in ("caught", "late"):
        w = "" if fall["warn"] is None else f"warned {fall['warn_latency']:.2f} s after, "
        lab = "Caught" if st == "caught" else "Late alert on"
        tail = f"{w}alert {fall['alert_latency']:.2f} s after the fall"
        if st == "late":
            tail += f" (more than {ALERT_WINDOW:.0f} s)"
            return (
                f"{lab} {fall['type']} at {t:.1f} s: {tail}. The evalkit scorer (scored.json) "
                f"matches alerts only up to {ALERT_WINDOW:.0f} s after a fall, so it does not "
                "count this fall as alerted and counts the alert as unmatched."
            )
        return f"{lab} {fall['type']} at {t:.1f} s: {tail}."
    if st == "warned":
        return (
            f"{fall['type'].capitalize()} at {t:.1f} s warned after {fall['warn_latency']:.2f} s. "
            f"Footage ends {fall['post_s']:.1f} s after the fall, before an alert is due."
        )
    return f"{fall['type'].capitalize()} at {t:.1f} s not judged: {fall['not_judged_reason']}."


def failure_items(
    rec: dict,
    trace: TraceView,
    events: list[dict],
    include_falls: bool,
    riding: list | None = None,
) -> list[dict]:
    """One item per failure (and optionally per fall) with its time and explanation."""
    items = []
    for f in rec["falls"]:
        if f["status"] in FAILURES or include_falls:
            t_ev = f["alert"] if f["status"] == "late" else f["t"]
            items.append(
                {
                    "code": f["status"],
                    "t": f["t"],
                    "t_event": t_ev,
                    "text": explain_fall(f, trace, events, riding),
                    "fall": f,
                }
            )
    for fa in rec["false_alarms"]:
        items.append(
            {
                "code": "false_alarm",
                "t": fa["t"],
                "t_event": fa["t"],
                "text": explain_false_alarm(fa, trace, events),
            }
        )
    for al in rec.get("nobody_riding", []):
        items.append(
            {
                "code": "nobody_riding",
                "t": al["t"],
                "t_event": al["t"],
                "text": explain_nobody_riding(al, trace, events),
            }
        )
    for sp in rec["spurious"]:
        items.append(
            {
                "code": "spurious",
                "t": sp["t"],
                "t_event": sp["t"],
                "text": explain_spurious(sp, trace, events),
            }
        )
    items.sort(key=item_order)
    return items


def item_order(item: dict) -> tuple:
    """Group order of the player's list (see ITEM_GROUPS), then time."""
    code = item["code"]
    return (GROUP_ORDER.index(code) if code in GROUP_ORDER else len(GROUP_ORDER), item["t"])


def group_items(items_by_run: list[list[dict] | None]) -> list[dict]:
    """The player's grouped list: every run's items merged, one group per kind.

    Each group is {code, label, n, failure, open, items: [[run index, item index], ...]}
    with items in time order. The failure groups are what "next failure" walks, in
    group order, so missed falls and false alarms while riding come before alerts with
    nobody riding.
    """
    total = sum(len(x or []) for x in items_by_run)
    labels = dict(ITEM_GROUPS)
    groups = []
    for code in GROUP_ORDER + sorted(
        {i["code"] for x in items_by_run for i in x or []} - set(GROUP_ORDER)
    ):
        refs = sorted(
            (
                (it["t"], k, i)
                for k, x in enumerate(items_by_run)
                for i, it in enumerate(x or [])
                if it["code"] == code
            ),
        )
        if not refs:
            continue
        groups.append(
            {
                "code": code,
                "label": labels.get(code, OUTCOME_LABELS.get(code, code)),
                "n": len(refs),
                "failure": code in FAILURES,
                "open": code in OPEN_GROUPS or total <= SHORT_LIST,
                "items": [[k, i] for _, k, i in refs],
            }
        )
    if groups and not any(g["open"] for g in groups):
        groups[0]["open"] = True
    return groups
