"""Teachers -> Joint-Train baseline -> G2D (loss + SMP) on the CREMA-D cache. CPU-friendly.

  python train_g2d.py --data cremad_cache.npz --teacher_epochs 15 --epochs 30 --tau1 15
  python train_g2d.py --synthetic --teacher_epochs 2 --epochs 3 --tau1 1      # quick smoke test
"""
import argparse, json, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F, torchvision
from g2d_core import confidence, g2d_loss, smp_masks, apply_smp

C = 6  # emotion classes


def encoder(in_ch):
    m = torchvision.models.resnet18(weights=None)
    if in_ch != 3: m.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
    m.fc = nn.Identity()
    return m  # 512-d features


class Teacher(nn.Module):
    def __init__(s, in_ch):
        super().__init__(); s.enc = encoder(in_ch); s.fc = nn.Linear(512, C)
    def forward(s, x):
        f = s.enc(x); return f, s.fc(f)


class Student(nn.Module):
    """Two modality encoders + late fusion (linear head on concatenated features)."""
    def __init__(s):
        super().__init__(); s.enc = nn.ModuleDict({"a": encoder(1), "v": encoder(3)}); s.fc = nn.Linear(1024, C)
    def forward(s, xa, xv):
        f = {"a": s.enc["a"](xa), "v": s.enc["v"](xv)}
        return f, s.fc(torch.cat([f["a"], f["v"]], 1))
    def partial_logits(s, f):  # each modality's own share of the fused logits
        W, b = s.fc.weight, s.fc.bias
        return {"a": f["a"] @ W[:, :512].T + b / 2, "v": f["v"] @ W[:, 512:].T + b / 2}


def load(args):
    if args.synthetic:  # tiny fake data: audio carries a strong class signal, video a weak one
        g = torch.Generator().manual_seed(0); N = 300
        y = torch.randint(0, C, (N,), generator=g)
        xa = torch.randn(N, 1, 64, 121, generator=g) + 1.0 * y.view(-1, 1, 1, 1)
        xv = torch.randn(N, 3, 64, 64, generator=g) + 0.3 * y.view(-1, 1, 1, 1)
    else:
        d = np.load(args.data)
        xa = torch.from_numpy(d["audio"]); xv = torch.from_numpy(d["video"]).permute(0, 3, 1, 2).float() / 255.0
        y = torch.from_numpy(d["y"])
    # stratified 80/20 split with a fixed seed
    g = torch.Generator().manual_seed(args.seed); tr, te = [], []
    for c in range(C):
        idx = (y == c).nonzero().flatten(); idx = idx[torch.randperm(len(idx), generator=g)]
        k = int(0.8 * len(idx)); tr += idx[:k].tolist(); te += idx[k:].tolist()
    tr, te = torch.tensor(tr), torch.tensor(te)
    ma, sa = xa[tr].mean(), xa[tr].std(); mv, sv = xv[tr].mean((0, 2, 3), keepdim=True), xv[tr].std((0, 2, 3), keepdim=True)
    xa, xv = (xa - ma) / sa, (xv - mv) / sv
    return {"a": xa, "v": xv}, y, tr, te


def batches(idx, bs, shuffle):
    idx = idx[torch.randperm(len(idx))] if shuffle else idx
    for i in range(0, len(idx), bs): yield idx[i:i + bs]


@torch.no_grad()
def eval_student(S, X, y, te, bs=64):
    S.eval(); ok = {"fused": 0, "a": 0, "v": 0}
    for b in batches(te, bs, False):
        f, z = S(X["a"][b], X["v"][b]); p = S.partial_logits(f)
        ok["fused"] += (z.argmax(1) == y[b]).sum().item()
        for m in "av": ok[m] += (p[m].argmax(1) == y[b]).sum().item()
    return {k: round(100 * v / len(te), 2) for k, v in ok.items()}


def train_teacher(m, X, y, tr, te, args):
    torch.manual_seed(args.seed); T = Teacher(1 if m == "a" else 3)
    opt = torch.optim.SGD(T.parameters(), lr=args.lr, momentum=0.9)
    for ep in range(1, args.teacher_epochs + 1):
        T.train()
        for b in batches(tr, args.bs, True):
            _, z = T(X[m][b]); loss = F.cross_entropy(z, y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        acc = eval_teacher(T, X[m], y, te)
        print(f"[teacher {m}] epoch {ep}/{args.teacher_epochs} test acc {acc:.2f}", flush=True)
    return T, acc


@torch.no_grad()
def eval_teacher(T, x, y, te, bs=64):
    T.eval(); ok = 0
    for b in batches(te, bs, False): ok += (T(x[b])[1].argmax(1) == y[b]).sum().item()
    return 100 * ok / len(te)


@torch.no_grad()
def teacher_cache(T, x, tr, bs=64):  # teachers are frozen, so their outputs on the training set are computed once
    T.eval(); F_, Z_ = [], []
    for b in batches(tr, bs, False):
        f, z = T(x[b]); F_.append(f); Z_.append(z)
    return torch.cat(F_), torch.cat(Z_)


def train_student(mode, X, y, tr, te, cache, args):
    torch.manual_seed(args.seed); S = Student()
    opt = torch.optim.SGD(S.parameters(), lr=args.lr, momentum=0.9)  # no weight decay: kappa=0 must mean "no update"
    pos = {int(i): k for k, i in enumerate(tr)}  # sample id -> row in the teacher cache
    rho = {m: confidence(cache[m][1], y[tr]).item() for m in "av"}  # dataset-level confidence (Eq. 5)
    taus = [args.tau1, args.epochs - args.tau1]
    if mode == "g2d": print("teacher confidence rho:", {k: round(v, 3) for k, v in rho.items()}, "weakest first:", sorted(rho, key=rho.get))
    log = []
    for ep in range(1, args.epochs + 1):
        kappa = smp_masks(rho, ep, taus) if mode == "g2d" else {"a": 1.0, "v": 1.0}
        S.train()
        for b in batches(tr, args.bs, True):
            f, z = S(X["a"][b], X["v"][b])
            if mode == "g2d":
                rows = torch.tensor([pos[int(i)] for i in b])
                loss, _ = g2d_loss(z, f, {m: cache[m][1][rows] for m in "av"}, {m: cache[m][0][rows] for m in "av"},
                                   y[b], args.alpha, args.beta, args.feat_reduce)
            else:
                loss = F.cross_entropy(z, y[b])
            opt.zero_grad(); loss.backward(); apply_smp(S.enc, kappa); opt.step()
        r = eval_student(S, X, y, te); log.append(r)
        print(f"[{mode}] epoch {ep}/{args.epochs} kappa={kappa} test acc {r}", flush=True)
    return log[-1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cremad_cache.npz"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--teacher_epochs", type=int, default=15); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tau1", type=int, default=15, help="epochs the weakest modality trains alone (tau_2 = epochs - tau1)")
    ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--feat_reduce", default="mean", choices=["mean", "sum"], help="mean is stable for 512-d features")
    ap.add_argument("--lr", type=float, default=0.01); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads: torch.set_num_threads(args.threads)

    t0 = time.time(); X, y, tr, te = load(args)
    print("train/test clips:", len(tr), len(te))
    res, cache = {}, {}
    for m in "av":
        T, acc = train_teacher(m, X, y, tr, te, args)
        res[f"teacher_{m}"] = round(acc, 2); cache[m] = teacher_cache(T, X[m], tr)
    res["joint"] = train_student("joint", X, y, tr, te, cache, args)
    res["g2d"] = train_student("g2d", X, y, tr, te, cache, args)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    print(json.dumps(res, indent=2)); json.dump(res, open("results.json", "w"), indent=2)
