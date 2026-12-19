"""Export a single generic F0 RVC v2 generator without loading character data."""

import json
import sys
import hashlib
from pathlib import Path
import torch


class Synth(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, c, coarse, f):
        return self.model.infer(
            c,
            torch.full((c.size(0),), c.size(1), device=c.device, dtype=torch.long),
            coarse,
            f,
            torch.zeros((c.size(0),), device=c.device, dtype=torch.long),
        )[0]


def export(root, dest):
    from .features import verify

    src = root / "f0G40k.pth"
    verify(src, "3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb")
    sys.path.insert(0, str(root.resolve()))
    from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid

    torch.set_num_threads(3)
    cfg = json.loads((root / "configs/v1/40k.json").read_text())
    cfg["model"]["spk_embed_dim"] = 1
    m = SynthesizerTrnMs768NSFsid(1025, 20, **cfg["model"], sr=40000, is_half=False)
    g = torch.load(src, map_location="cpu", weights_only=True)
    g = g.get("model", g)
    g["emb_g.weight"] = g["emb_g.weight"].mean(0, keepdim=True)
    m.load_state_dict(g, strict=True)
    m.eval()
    m.remove_weight_norm()
    del m.enc_q
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "generator.ts"
    if path.exists():
        raise FileExistsError(path)
    with path.open("wb") as stream:
        torch.jit.save(torch.jit.script(Synth(m).eval()), stream)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (dest / "base.json").write_text(
        json.dumps(dict(format="rvc-v2-f0-40k", sha256=digest))
    )
    print(digest)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path("tools/v6"))
