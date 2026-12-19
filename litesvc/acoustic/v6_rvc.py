"""Character-local RVC training on the same clips and split as V6."""

import hashlib
import json
import sys
import torch
from torch.nn import functional as F
from scipy.signal import resample_poly
from .features import verify
from .spectral_loss import SpectralLoss
from .v6_export import Synth
from .v6_decode import coarse

G_SHA = "3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb"
D_SHA = "6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09"


def source(root):
    # Older installations kept public pretraining files under this name.
    return root / "rvc" if (root / "rvc").is_dir() else root / "rvc-rin"


def build(root):
    for name, sha in (("f0G40k.pth", G_SHA), ("f0D40k.pth", D_SHA)):
        verify(root / name, sha)
    sys.path.insert(0, str(root.resolve()))
    from infer.lib.infer_pack.models import (
        SynthesizerTrnMs768NSFsid,
        MultiPeriodDiscriminatorV2,
    )
    from infer.lib.train.losses import kl_loss

    cfg = json.loads((root / "configs/v1/40k.json").read_text())
    cfg["model"]["spk_embed_dim"] = 1
    gen = SynthesizerTrnMs768NSFsid(1025, 24, **cfg["model"], sr=40000, is_half=False)
    disc = MultiPeriodDiscriminatorV2()
    for model, file in [(gen, "f0G40k.pth"), (disc, "f0D40k.pth")]:
        state = torch.load(root / file, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        if model is gen:
            state["emb_g.weight"] = state["emb_g.weight"].mean(0, keepdim=True)
        model.load_state_dict(state, strict=True)
    return gen, disc, kl_loss


def dataset(folder):
    rows = {"train": [], "val": []}
    for path in sorted(folder.glob("*.pt")):
        r = torch.load(path, map_location="cpu", weights_only=True)
        f = r["f"].float()
        c = F.interpolate(r["c"].float().T[None], size=len(f), mode="nearest")[0].T
        y = torch.from_numpy(resample_poly(r["audio"].numpy(), 400, 441)).float()
        n = min(len(f), len(y) // 400)
        if n < 32:
            raise ValueError("RVC needs 320 ms per recording")
        rows[r["split"]].append((c[:n], f[:n], y[: n * 400]))
    if not rows["val"] or len(rows["train"]) < 2:
        raise ValueError("Invalid RVC split")
    return rows


def crop(rows, device, random=True):
    n = min(64, *(len(r[1]) for r in rows))
    clips = []
    for c, f, y in rows:
        a = int(torch.randint(len(f) - n + 1, ())) if random else (len(f) - n) // 2
        clips.append((c[a : a + n], f[a : a + n], y[a * 400 : (a + n) * 400]))
    c, f, y = [torch.stack(v).to(device) for v in zip(*clips)]
    return (
        c,
        f,
        y,
        torch.full((len(c),), n, device=device),
        torch.zeros(len(c), dtype=torch.long, device=device),
    )


def update(opt, loss, params):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
    opt.step()


def fit(folder, root, dest, device, steps, seed=51, batch_size=1):
    if steps < 1:
        raise ValueError("RVC steps must be positive")
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    rows = dataset(folder)
    m, d, kl = build(root)
    m = m.to(device).train()
    d = d.to(device).train()
    spectral = SpectralLoss(device)
    opt = torch.optim.AdamW(
        [
            dict(params=m.emb_g.parameters(), lr=0.005),
            dict(
                params=[
                    p for k, p in m.named_parameters() if not k.startswith("emb_g.")
                ],
                lr=0.000045,
            ),
        ],
        betas=(0.8, 0.99),
        foreach=False,
    )
    judge = torch.optim.AdamW(
        d.parameters(), lr=0.00004, betas=(0.8, 0.99), foreach=False
    )
    curve = []
    best = float("inf")
    print("RVC 独立声学训练", steps, len(rows["train"]), len(rows["val"]), flush=True)

    @torch.no_grad()
    def validate():
        m.eval()
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if device == "cuda" else []
        ):
            torch.manual_seed(52)
            scores = []
            for row in rows["val"]:
                c, f, y, lengths, sid = crop([row], device, False)
                pred = m.infer(c, lengths, coarse(f), f, sid)[0][:, 0]
                mel, delta, stft = spectral.waveform(pred, y)
                scores.append(mel + 0.8 * delta + 0.55 * stft)
        m.train()
        return float(torch.stack(scores).mean())

    for step in range(1, steps + 1):
        c, f, y, lengths, sid = crop(
            [
                rows["train"][i]
                for i in torch.randint(len(rows["train"]), (batch_size,))
            ],
            device,
        )
        spec = torch.stft(
            F.pad(y, (824, 824), mode="reflect"),
            2048,
            400,
            window=spectral.windows[2048],
            center=False,
            return_complex=True,
        ).abs()
        wave, ids, _, mask, (_, zp, mp, lp, _, lq) = m(
            c, lengths, coarse(f), f, spec, lengths, sid
        )
        real = y.gather(
            1, ids[:, None] * 400 + torch.arange(wave.shape[-1], device=device)
        )[:, None]
        # Cycle through all period branches, with the scale discriminator at three resolutions.
        period = d.discriminators[1 + (step - 1) % (len(d.discriminators) - 1)]
        scale = 2 ** ((step - 1) % 3)

        def assess(audio):
            return [period(audio), d.discriminators[0](F.avg_pool1d(audio, scale))]

        d.requires_grad_(True)
        dl = 0
        for logits, _ in assess(torch.cat((real, wave.detach()))):
            a, b = logits.chunk(2)
            dl = dl + (a - 1).square().mean() + b.square().mean()
        update(judge, dl, d.parameters())
        judge.zero_grad(set_to_none=True)
        d.requires_grad_(False)
        adv = 0
        fm = 0
        for logits, layers in assess(torch.cat((real, wave))):
            adv = adv + (1 - logits[batch_size:]).square().mean()
            for layer in layers:
                fm = fm + F.l1_loss(layer[batch_size:], layer[:batch_size].detach())
        rec = F.l1_loss(spectral.logmel(wave[:, 0]), spectral.logmel(real[:, 0]))
        divergence = kl(zp, lq, mp, lp, mask)
        total = 45 * rec + divergence + adv + 2 * fm
        update(opt, total, m.parameters())
        if step == 1 or step % 20 == 0:
            print(
                "rvc",
                step,
                "mel",
                float(rec),
                "kl",
                float(divergence),
                "disc",
                float(dl),
                flush=True,
            )
        if step % 80 == 0 or step == steps:
            score = validate()
            curve.append([step, score])
            print("rvc val", step, score, flush=True)
            if score < best:
                best = score
                chosen = step
                weights = {
                    k: v.detach().cpu().clone() for k, v in m.state_dict().items()
                }
    if best == float("inf"):
        raise ValueError("No valid RVC checkpoint")
    m.load_state_dict(weights)
    m.cpu().eval()
    m.remove_weight_norm()
    del m.enc_q
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "generator.ts"
    with path.open("wb") as stream:
        torch.jit.save(torch.jit.script(Synth(m).eval()), stream)
    meta = dict(
        format="rvc-v2-f0-40k",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_sha256=G_SHA,
        discriminator_sha256=D_SHA,
        rvc_step=chosen,
        validation=curve,
    )
    (dest / "base.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print("RVC 最优步数", chosen, flush=True)
