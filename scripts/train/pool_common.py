"""Shared helpers for the pseudo-label training scripts in scripts/train/.

Rider-name parsing for CWSA titles, the pool CSV schema, and paths. Imported by select_pool.py, download_pool.py,
pool_bounds.py, pseudo_label.py and build_dataset.py.
"""
import csv, os, re, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CWSA_SCRIPTS = ROOT / "scripts" / "cwsa"
POOL_CSV = ROOT / "data" / "cwsa" / "train_pool.csv"
POOL_VIDEOS = ROOT / "data" / "raw" / "cwsa_pool"
TRAIN_RUNS = ROOT / "runs" / "train"

COLUMNS = ["id", "group", "event", "rider", "rank", "duration_s", "year", "skim", "title", "status", "split",
           "fps", "n_frames", "width", "height", "f_start", "f_end", "t_start", "t_end", "bounds_flag", "split_v1"]
# split: held out by family (last name), used from ft3 on. split_v1: the earlier split held out by rider only, which
# ft1 and ft2 were trained with (build_dataset.py --split-col split_v1 reproduces them).

DIV_WORDS = {"amateur", "amateurs", "masters", "master", "pro", "professional", "outlaw", "outlaws", "junior", "juniors",
             "men", "mens", "women", "womens", "male", "female", "boys", "girls", "surf", "skim", "open", "division",
             "run", "skimboard", "wakesurf", "wake"}
EVENT_WORDS = {"series", "event", "championship", "championships", "qualifier", "tour", "wrs", "online", "world",
               "nationals", "national", "cwsa", "wakesurfing", "surfing", "competition", "stop", "fall"}


def norm(s):
    """Lowercase ASCII letters and single spaces (accents folded)."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _strip_division(words):
    """Drop leading and trailing division words ("amateur women surf margie mcknight" -> "margie mcknight")."""
    while words and words[0] in DIV_WORDS:
        words = words[1:]
    while words and words[-1] in DIV_WORDS:
        words = words[:-1]
    return words


def parse_title(title):
    """(event, rider) from a CWSA single-pass title; rider is '' when the title does not follow a known pattern.

    Patterns seen in channel_videos.csv:
      "2020 Online WRS Series Event #3 - Masters Men Surf - Kazuya Iwakoshi"
      "2020 Online WRS Series Event #1 - Amateur Women Surf Margie McKnight"
      "2019 - World Wake Surf Championship - Outlaw Women Surf - Alexandra Tunenko"
      "2020 CWSA North American Wake Surfing Championship - Pro Men Surf - Chad Carlson"
      "Stanislav Korolkov   Amateur Men Surf"                     (no event in the title)
    """
    t = title.replace("–", "-").replace("—", "-").strip()
    if re.search(r"\s{2,}", t) and " - " not in t:
        name, rest = re.split(r"\s{2,}", t, maxsplit=1)
        words = _strip_division(norm(name).split())
        ok = 2 <= len(words) <= 4 and set(norm(rest).split()) <= DIV_WORDS
        return "unknown-event", (" ".join(words) if ok else "")
    parts = [p.strip() for p in re.split(r"\s*-\s+|\s+-\s*|(?<=\d)-(?=[A-Za-z])", t) if p.strip()]
    if len(parts) < 2:
        return "", ""
    keep = lambda p: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9# ]+", " ", unicodedata.normalize("NFKD", p).encode(
        "ascii", "ignore").decode().lower())).strip()
    # the rider is the last part that is 2-4 words after dropping division words, with no digits or event words
    # ("Adriane Ohrum - Masters Women Surf" puts the name first)
    for k in range(len(parts) - 1, -1, -1):
        words = _strip_division(norm(parts[k]).split())
        if 2 <= len(words) <= 4 and not set(words) & EVENT_WORDS and not re.search(r"\d", parts[k]):
            event = " ".join(keep(p) for j, p in enumerate(parts) if j != k and not set(norm(p).split()) <= DIV_WORDS)
            return event.strip(), " ".join(words)
    return " ".join(keep(p) for p in parts), ""


def name_key(rider):
    """(first, last) tokens used to match a rider across titles."""
    w = rider.split()
    return (w[0], w[-1]) if len(w) >= 2 else None


def same_rider(a, b):
    """Fuzzy match of two (first, last) keys: titles misspell names ("Feierbend" / "Feierabend") and shorten first
    names ("Caro" / "Caroline"). First names equal, a prefix of 3+ letters, or 80% similar; last names 80% similar."""
    from difflib import SequenceMatcher as SM
    if a is None or b is None:
        return False
    fa, fb = a[0], b[0]
    first = fa == fb or (min(len(fa), len(fb)) >= 3 and (fa.startswith(fb) or fb.startswith(fa))) or \
        SM(None, fa, fb).ratio() >= 0.8
    return first and (a[1] == b[1] or SM(None, a[1], b[1]).ratio() >= 0.8)


def same_family(a, b):
    """Two (first, last) keys share a last name (equal or 80% similar): families share boats, so they are held out
    together."""
    from difflib import SequenceMatcher as SM
    if a is None or b is None:
        return False
    return a[1] == b[1] or SM(None, a[1], b[1]).ratio() >= 0.8


def title_mentions(title, key):
    """True when both tokens of a rider key appear as words in the title (catches titles parse_title cannot parse)."""
    w = set(norm(title).split())
    return key is not None and key[0] in w and key[1] in w


def read_pool(path=POOL_CSV):
    if not os.path.exists(path):
        return []
    return list(csv.DictReader(open(path)))


def write_pool(rows, path=POOL_CSV):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    os.replace(tmp, path)
