import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from torch.nn.functional import normalize
from litesvc.acoustic.styles import (
    StyleNet,
    SingingStyle,
    check_labels,
    contrastive,
    identity,
    describe,
)


class TestStyles(unittest.TestCase):
    def test_separation(self):
        z = torch.eye(2).repeat_interleave(2, dim=0)
        y = torch.tensor([0, 0, 1, 1])
        self.assertLess(contrastive(z, y), contrastive(z, y.roll(1)))

    def test_labels(self):
        labels = {str(i): str(i // 3) for i in range(6)}
        rows = [dict(digest=k, split="train") for k in labels]
        self.assertEqual(check_labels(rows, labels), ["0", "1"])
        with self.assertRaises(ValueError):
            check_labels(rows + rows[:1], labels)
        rows[0]["split"] = "val"
        with self.assertRaises(ValueError):
            check_labels(rows, labels)

    def test_exclusion(self):
        net = StyleNet()
        x = torch.randn(4, 136)
        g = torch.ones(4, 4) / 4
        emb = normalize(torch.rand(2, 32))
        values = torch.randn(4, 20)
        mem = (x, values, torch.tensor([0, 0, 1, 1]), emb)

        def predict():
            return net(
                x, g, emb[:1].expand(4, -1), mem, torch.zeros(4, dtype=torch.long)
            )

        before = predict()
        values[:2] += 10
        torch.testing.assert_close(before, predict())

    def test_inference(self):
        cfg = dict(voice="Test", sha256={"best.pt": "a", "bank.pt": "b"})
        z = normalize(torch.randn(96, 128))
        f = torch.ones(96) * 300
        f[:10] = 0
        r = torch.ones_like(f) * 0.08
        x, g, d, _, _ = describe(f, r, z)
        emb = torch.eye(2, 32)
        ids = torch.arange(96) % 2
        values = torch.cat([torch.zeros(96, 16), d + 0.3], 1)
        values[:, 0] = ids.float()
        net = StyleNet()
        for p in net.parameters():
            p.data.zero_()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "styles.pt"
            torch.save(
                dict(
                    version=36,
                    center=300,
                    identity=identity(cfg),
                    names=["a", "b"],
                    prototypes=emb,
                    state=net.state_dict(),
                    classes=ids,
                    mem=(x, values, ids, emb),
                ),
                path,
            )
            for name, voice in [("a", "Wrong"), ("c", "Test")]:
                with self.assertRaises(ValueError):
                    SingingStyle(path, dict(cfg, voice=voice), name, "cpu")
            with self.assertRaises(ValueError):
                SingingStyle(path, cfg, "a", "cpu", energy=float("nan"))
            a = SingingStyle(path, cfg, "a", "cpu")
            b = SingingStyle(path, cfg, "b", "cpu")
            pitch, rms, env, gain = a.apply(f, r, z)
            self.assertTrue(torch.isfinite(a.retrieve(z, z, (f > 0).float())).all())
            self.assertGreater((b.apply(f, r, z)[2] - env).abs().max(), 0.3)
            for u, v in ((pitch, f), (rms, r), (env, torch.zeros_like(env))):
                torch.testing.assert_close(u[:10], v[:10])
                self.assertFalse(torch.equal(u, v))
            self.assertLessEqual(
                (1200 * torch.log2(pitch[10:] / 300)).abs().max(), 32.01
            )
            off = SingingStyle(path, cfg, "a", "cpu", 0, 0, 0)
            for u, v in zip(off.apply(f, r, z), (f, r, env * 0, gain * 0)):
                self.assertTrue((u == v).all())
