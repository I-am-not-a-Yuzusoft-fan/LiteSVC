"""Fit the articulation decoder on clean target recordings."""

import json
from pathlib import Path
import torch
from torch.nn import functional as F
from .articulation import Articulation, inputs, spectrum


def fit(features, bundle, train_count, device="cuda", steps=1400):
    torch.set_num_threads(3)
    torch.manual_seed(71)
    files = sorted(features.glob("[0-9][0-9][0-9].pt"))
    if not 1 < train_count < len(files):
        raise ValueError("Need separate train and validation sets")
    data = [torch.load(p, map_location="cpu", weights_only=True) for p in files]
    bank = torch.cat([d["c"].T for d in data[:train_count]]).to(device).float()
    seq = []
    offset = 0
    for i, d in enumerate(data):
        c = d["c"].T.contiguous().to(device).float()
        f = d["pitch"].to(device)
        y = d["audio"].to(device)
        target = spectrum(y)[0][: len(f)]
        skip = slice(offset, offset + len(c)) if i < train_count else None
        seq.append((inputs(c, f, bank, skip), f, target))
        offset += len(c)
    net = Articulation().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)

    def batches(i, j):
        return [
            torch.cat([t.unfold(0, 96, 24).movedim(-1, 1) for t in a])
            for a in zip(*seq[i:j])
        ]

    tr = batches(0, train_count)
    va = batches(train_count, None)

    def loss(batch):
        c, f, t = batch
        pred = net(c, f)
        return F.smooth_l1_loss(pred, t) + 0.5 * F.l1_loss(
            pred.diff(dim=1), t.diff(dim=1)
        )

    curve = []
    best = float("inf")
    meta = json.loads((bundle / "voice.json").read_text())
    for i in range(steps + 1):
        if i % 200 == 0 or i == steps:
            net.eval()
            with torch.no_grad():
                score = float(loss(va))
            curve.append([i, score])
            print(i, score, flush=True)
            if score < best:
                best = score
                state = dict(
                    voice=meta["voice"],
                    base=meta["sha256"]["best.pt"],
                    weights={k: v.cpu().clone() for k, v in net.state_dict().items()},
                    step=i,
                )
            net.train()
        if i == steps:
            break
        idx = torch.randint(len(tr[0]), (24,), device=device)
        opt.zero_grad(set_to_none=True)
        loss([x[idx] for x in tr]).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
    state.update(bank=bank.half().cpu(), curve=curve)
    tmp = bundle / "articulation.tmp"
    torch.save(state, tmp)
    tmp.replace(bundle / "articulation.pt")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("train_count", type=int)
    args = parser.parse_args()
    fit(args.features, args.bundle, args.train_count)
