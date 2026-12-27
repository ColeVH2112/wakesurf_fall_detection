"""Train the rider check and score every person crop of the held-out videos.

usage: .venv/bin/python scripts/rider/train.py --name NAME [--holdout VIDEO ...] [--train VIDEO ...] [--arch resnet18]
                                               [--epochs 4] [--size 112] [--context 1.6] [--score VIDEO ...]

Trains on every labeled video except the held-out ones (no --holdout: on all of them) and writes
runs/rider/models/<name>.pt and, for each held-out or --score video, P(riding) for each crop of
runs/rider/crops/<video>.npz, in the same order, to runs/cache/<tag>/rider/<name>/<video>.npy, where the evaluation
harness reads it (evalkit --tag <tag>+<name>). --out-name puts several folds under one name. export.py turns checkpoints
into the file the live pipeline loads. --init CHECKPOINT --own VIDEO --steps 300 tunes a trained model to one boat.

Sampling: each step draws half riders and half others. Both halves hold the same share of each kind of footage (GROUPS),
so that the look of the footage says nothing about the answer. Within that, videos are weighted by the square root of their
sample count. Of the others 30% are boxes near the rider's last position in the 3.5 s after a ride ends (the fallen rider), 45% are at least 0.4
rider heights tall (crew, the next rider on the platform, jet skis close by) and 25% are smaller.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from wakesurf_fall_detection.rider import build_model, normalize, view  # noqa: E402

CROPS = REPO / "runs/rider/crops"
cv2.setNumThreads(1)
POOL = ThreadPoolExecutor(6)


class Crops:
    """The JPEG crops of one video, read through a memory map."""

    def __init__(self, vid):
        z = np.load(CROPS / f"{vid}.npz")
        self.id, self.frame, self.box, self.conf = vid, z["frame"], z["box"], z["conf"]
        self.offset, self.length, self.size = z["offset"], z["length"], z["size"]
        jpgs = CROPS / f"{vid}.jpgs"  # empty when the detector found nobody in the video
        self.buf = np.memmap(jpgs, np.uint8, "r") if jpgs.stat().st_size else np.empty(0, np.uint8)
        p = CROPS / f"{vid}.labels.npz"
        self.label = self.after = None
        if p.exists():
            q = np.load(p)
            self.label, self.after, self.group = q["label"], q["after"], str(q["group"])

    def __len__(self):
        return len(self.frame)

    def get(self, i, size, context):
        o = int(self.offset[i])
        im = cv2.imdecode(np.asarray(self.buf[o:o + int(self.length[i])]), cv2.IMREAD_COLOR)
        return view(im, size, context)


def cut(x, share, context, tall):
    """Cut some people off at a frame edge: gray beyond a line through the person, and the view moved and scaled to the
    box that is left (the detector's box ends at the frame edge). Half are cut at the bottom (a zoomed-in camera), the
    rest at the top (a rider drifting back under a tower camera), left or right. x is (N, 3, H, W) with the person's box
    in the middle, `context` box sides wide. `tall` (N): box width / height."""
    n, dev = x.shape[0], x.device
    on = torch.rand(n, device=dev) < share
    keep = torch.rand(n, device=dev) * 0.5 + 0.45  # share of the person left in the picture
    side = torch.randint(0, 6, (n,), device=dev)  # 0..2 bottom, 3 top, 4 left, 5 right
    vert = side < 4
    sgn = torch.where((side == 3) | (side == 4), -1.0, 1.0)  # which way the cut-off part lies
    long = tall.clamp(min=1.0)  # box height and width in units of the longer side
    bh, bw = 1.0 / long, tall / long
    size = torch.where(vert, torch.maximum(keep * bh, bw), torch.maximum(bh, keep * bw))
    # view coordinates run from -1 to 1 and the longer box side is 2 / context of them
    half = torch.where(vert, bh, bw) / context
    line = (2 * keep - 1) * half  # where the frame ends, along the cut
    mid = sgn * (keep - 1) * half  # middle of the box that is left
    th = torch.zeros(n, 2, 3, device=dev)
    th[:, 0, 0] = th[:, 1, 1] = torch.where(on, size, torch.ones_like(size))
    th[:, 1, 2] = torch.where(on & vert, mid, torch.zeros_like(mid))
    th[:, 0, 2] = torch.where(on & ~vert, mid, torch.zeros_like(mid))
    g = F.affine_grid(th, x.shape, align_corners=False)
    y = F.grid_sample(x, g, align_corners=False, padding_mode="border")
    v = lambda t: t.view(-1, 1, 1)  # noqa: E731
    along = torch.where(v(vert), g[..., 1], g[..., 0])
    out = (v(sgn) * along > v(line)) & v(on)
    return torch.where(out.unsqueeze(1), torch.full_like(y, 114 / 255), y)


def bars(x, share, context, tall):
    """Gray bars somewhere between the person and the edge of the view, on any of the four sides: what a person near the
    frame edge, or bigger than half the frame, looks like. Riders and others get them alike, so they say nothing."""
    n, _, H, W = x.shape
    dev = x.device
    long, u = tall.clamp(min=1.0), 1.0 / context
    hh, hw = u / long, u * tall / long  # half the box, in view coordinates (-1 to 1)
    gy, gx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij")
    on = torch.rand(n, device=dev) < share
    out = torch.zeros(n, H, W, dtype=torch.bool, device=dev)
    for g, half in ((gy, hh), (-gy, hh), (gx, hw), (-gx, hw)):
        line = half + torch.rand(n, device=dev) * (1 - half)
        out |= (g > line.view(-1, 1, 1)) & (on & (torch.rand(n, device=dev) < 0.5)).view(-1, 1, 1)
    return torch.where(out.unsqueeze(1), torch.full_like(x, 114 / 255), x)


def erase(x, share):
    """Cover part of some crops with a flat patch of random color: a name banner, a rope, an arm in front of the lens."""
    n, _, H, W = x.shape
    dev = x.device

    def r(lo, hi):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    wide = torch.rand(n, device=dev) < 0.5  # half of them are bands across the whole crop
    w, h = torch.where(wide, r(1.5, 2.5), r(0.15, 0.6)), r(0.12, 0.45)
    cx, cy = r(0.1, 0.9), r(0.2, 1.0)
    gy, gx = torch.meshgrid(torch.linspace(0, 1, H, device=dev), torch.linspace(0, 1, W, device=dev), indexing="ij")
    v = lambda t: t.view(-1, 1, 1)  # noqa: E731
    hit = ((gx - v(cx)).abs() < v(w / 2)) & ((gy - v(cy)).abs() < v(h / 2)) & v(torch.rand(n, device=dev) < share)
    return torch.where(hit.unsqueeze(1), torch.rand(n, 3, 1, 1, device=dev), x)


def augment(x, rng):
    """Flip, scale, shift, color and gray-box augmentation on a float batch (N, 3, H, W) in 0..1."""
    n, dev = x.shape[0], x.device

    def r(lo, hi):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    def v(t):
        return t.view(-1, 1, 1, 1)

    s, a = r(0.8, 1.25), r(-0.12, 0.12)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    th = torch.zeros(n, 2, 3, device=dev)
    th[:, 0, 0], th[:, 0, 1], th[:, 0, 2] = flip * s * torch.cos(a), -s * torch.sin(a), r(-0.15, 0.15)
    th[:, 1, 0], th[:, 1, 1], th[:, 1, 2] = flip * s * torch.sin(a), s * torch.cos(a), r(-0.15, 0.15)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False, padding_mode="border")
    x = (x - 0.5) * v(r(0.65, 1.35)) + 0.5 + v(r(-0.18, 0.18))
    g = x.mean(1, keepdim=True)
    x = g + (x - g) * v(r(0.3, 1.5))
    x = x * (1 + (torch.rand(n, 3, 1, 1, device=dev) - 0.5) * 0.2)
    lo = F.interpolate(F.interpolate(x, scale_factor=0.5, mode="bilinear"), size=x.shape[-2:], mode="bilinear")
    x = torch.where(v(torch.rand(n, device=dev) < 0.3), lo, x)
    return x.clamp(0, 1)


MIX = {"fallen": 0.30, "big": 0.45, "small": 0.25}  # of the others
GROUPS = {"stream": 0.55, "pass": 0.30, "clip": 0.15}  # of the riders and of the others


def sample_index(vids, stride, rng):
    """(video, row, label, weight) of the training crops: every stride-th frame of each video."""
    rows, kinds = [], []
    for c in vids:
        h = c.box[:, 3] - c.box[:, 1]
        big = h >= 0.4 * (np.median(h[c.label == 1]) if (c.label == 1).any() else 0.3 * c.size[1])
        fallen = np.isfinite(c.after)
        every = c.frame % stride == int(rng.integers(stride))
        for kind, sel in (("rider", (c.label == 1) & (c.conf >= 0.08)), ("fallen", (c.label == 0) & fallen),
                          ("big", (c.label == 0) & ~fallen & big), ("small", (c.label == 0) & ~fallen & ~big)):
            on = c.frame % 2 == 0 if kind == "fallen" else every  # there are few fallen riders
            s = np.where(sel & on & (c.conf >= (0.08 if kind in ("rider", "fallen") else 0.12)))[0]
            rows += [(c, int(i), int(kind == "rider"), 1 / np.sqrt(len(s))) for i in s]
            kinds += [kind] * len(s)
    kinds, groups = np.array(kinds), np.array([r[0].group for r in rows])
    w = np.array([r[3] for r in rows])
    rider = kinds == "rider"
    for _ in range(30):  # fit both sets of shares at once (iterative proportional fitting)
        for names, shares, sides in ((kinds, MIX, [~rider]), (groups, GROUPS, [rider, ~rider])):
            for side in sides:
                have = [k for k in shares if (side & (names == k)).any()]
                for k in have:
                    s = side & (names == k)
                    w[s] *= shares[k] / sum(shares[j] for j in have) / w[s].sum()
    print("  crops " + "  ".join(f"{k} {int((kinds == k).sum())}" for k in ("rider", *MIX)), flush=True)
    return [(c, i, y, float(q)) for (c, i, y, _), q in zip(rows, w)]


@torch.no_grad()
def score(model, c, size, context, dev, bs=512):
    model.eval()
    out = np.zeros(len(c), np.float32)
    starts, ahead = list(range(0, len(c), bs)), []
    for k, a in enumerate(starts):
        while len(ahead) < 6 and k + len(ahead) < len(starts):
            ahead.append(POOL.submit(batch_raw, c, starts[k + len(ahead)], bs, size, context))
        x = ahead.pop(0).result()
        x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).flip(1).float() / 255
        out[a:a + len(x)] = torch.sigmoid(model(normalize(x)).squeeze(1)).float().cpu().numpy()
    return out


def batch_raw(c, a, bs, size, context):
    return np.stack([c.get(i, size, context) for i in range(a, min(a + bs, len(c)))])


def auc(p, y):
    o = np.argsort(p)
    r = np.empty(len(p))
    r[o] = np.arange(1, len(p) + 1)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-name", help="cache name for the probabilities (default: --name)")
    ap.add_argument("--tag", default="yolo11s-960")
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--fold", help="hold out this fold of runs/rider/folds.json (make_folds.py)")
    ap.add_argument("--train", nargs="*")
    ap.add_argument("--streams-only", action="store_true", help="leave out the single passes and the YouTube clips")
    ap.add_argument("--score", nargs="*", default=[])
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--steps", type=int, help="total steps instead of epochs")
    ap.add_argument("--bs", type=int, default=192)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--context", type=float, default=1.6)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cut", type=float, default=0.0, help="share of crops cut off at a frame edge")
    ap.add_argument("--bars", type=float, default=0.0, help="share of crops with gray bars around the person")
    ap.add_argument("--erase", type=float, default=0.0, help="share of crops partly covered by a flat patch")
    ap.add_argument("--init", help="start from this checkpoint instead of ImageNet weights")
    ap.add_argument("--own", nargs="*", default=[], help="videos from your own boat: together they get half of every step")
    a = ap.parse_args()
    if a.fold:
        a.holdout = [*a.holdout, *json.loads((REPO / "runs/rider/folds.json").read_text())[a.fold]]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    allv = sorted(p.name[: -len(".labels.npz")] for p in CROPS.glob("*.labels.npz"))
    tr = [Crops(v) for v in (a.train or allv) if v not in a.holdout]
    if a.streams_only:
        tr = [c for c in tr if c.group == "stream"]
    if a.own:
        for c in tr:
            c.group = "own" if c.id in a.own else c.group
        missing = set(a.own) - {c.id for c in tr}
        if missing:
            raise SystemExit(f"--own videos without labeled crops, or held out: {sorted(missing)}")
        for k in GROUPS:
            GROUPS[k] /= 2
        GROUPS["own"] = 0.5
    rows = sample_index(tr, a.stride, rng)
    pos = [r for r in rows if r[2] == 1]
    neg = [r for r in rows if r[2] == 0]
    pw, nw = (np.array([r[3] for r in q]) for q in (pos, neg))
    pw, nw = pw / pw.sum(), nw / nw.sum()
    steps = a.steps or int(a.epochs * 2 * len(pos) / a.bs)
    print(f"{a.name}: train on {len(tr)} videos, {len(pos)} rider and {len(neg)} other crops, {steps} steps", flush=True)
    model = build_model(a.arch, pretrained=not a.init)
    if a.init:
        state = torch.load(a.init, map_location="cpu", weights_only=False)["state"]
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.15)
    t0 = time.time()

    def load(it):
        b = np.stack([c.box[i] for c, i, _, _ in it])
        tall = (b[:, 2] - b[:, 0]) / np.maximum(b[:, 3] - b[:, 1], 1)
        return (np.stack([c.get(i, a.size, a.context) for c, i, _, _ in it]), np.array([r[2] for r in it], np.float32),
                tall.astype(np.float32))

    def draw():  # the draw happens here, in order; only the decoding runs in the pool
        it = [pos[i] for i in rng.choice(len(pos), a.bs // 2, p=pw)]
        it += [neg[i] for i in rng.choice(len(neg), a.bs - a.bs // 2, p=nw)]
        return POOL.submit(load, it)

    ahead = []
    model.train()
    for s in range(steps):
        while len(ahead) < 5 and s + len(ahead) < steps:
            ahead.append(draw())
        x, y, tall = ahead.pop(0).result()
        x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).flip(1).float() / 255
        y = torch.from_numpy(y).to(dev)
        tall = torch.from_numpy(tall).to(dev)
        if a.bars > 0:
            x = bars(x, a.bars, a.context, tall)
        if a.cut > 0:
            x = cut(x, a.cut, a.context, tall)
        if a.erase > 0:
            x = erase(x, a.erase)
        loss = F.binary_cross_entropy_with_logits(model(normalize(augment(x, rng))).squeeze(1), y * 0.96 + 0.02)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if s % 100 == 0 or s == steps - 1:
            print(f"  step {s} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    md = REPO / "runs/rider/models"
    md.mkdir(parents=True, exist_ok=True)
    torch.save(dict(arch=a.arch, size=a.size, context=a.context, state=model.state_dict(), train=[c.id for c in tr],
                    holdout=a.holdout, args=vars(a)), md / f"{a.name}.pt")
    pd = REPO / f"runs/cache/{a.tag}/rider/{a.out_name or a.name}"
    pd.mkdir(parents=True, exist_ok=True)
    allp, ally = [], []
    for v in [*a.holdout, *[v for v in a.score if v not in a.holdout]]:
        if not (CROPS / f"{v}.npz").exists():
            print(f"  {v}: no crops yet, not scored", flush=True)
            continue
        c = Crops(v)
        t1 = time.time()
        p = score(model, c, a.size, a.context, dev)
        np.save(pd / f"{v}.npy", p)
        msg = ""
        if len(c) < 20000 and c.label is not None:  # a short clip: one line for all of them, below
            m = (c.label >= 0) & (c.conf >= 0.25)
            allp.append(p[m])
            ally.append(c.label[m])
            continue
        if c.label is not None:
            m = (c.label >= 0) & (c.conf >= 0.25)
            msg = (f"AUC {auc(p[m], c.label[m]):.4f}  riders p<0.5: {(p[m & (c.label == 1)] < 0.5).mean():.3%}  "
                   f"others p>0.5: {(p[m & (c.label == 0)] > 0.5).mean():.3%}")
        print(f"  {v}: {len(c)} crops {time.time() - t1:.0f}s  {msg}", flush=True)
    if allp:
        p, y = np.concatenate(allp), np.concatenate(ally)
        print(f"  {len(allp)} clips and passes: {len(p)} crops  AUC {auc(p, y):.4f}  riders p<0.5: "
              f"{(p[y == 1] < 0.5).mean():.3%}  others p>0.5: {(p[y == 0] > 0.5).mean():.3%}", flush=True)


if __name__ == "__main__":
    main()
