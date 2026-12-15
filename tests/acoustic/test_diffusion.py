import unittest
import torch
from litesvc.acoustic.diffusion import Denoiser, refine, validate


class Shallow(unittest.TestCase):
    def test_sampler_repeats_seed_and_preserves_silence(self):
        net = Denoiser(width=16, layers=2).eval()
        torch.nn.init.normal_(net.end[-1].weight, std=0.1)
        mel = torch.randn(24, 128)
        ctrl = torch.zeros(24, 131)
        ctrl[:4, 2] = -10
        codes = torch.randn_like(mel)
        y = refine(net, mel, ctrl, codes, steps=3)
        torch.testing.assert_close(y, refine(net, mel, ctrl, codes, steps=3))
        torch.testing.assert_close(y[:4], mel[:4])
        self.assertGreater(float((y - mel).abs().mean()), 0)
        self.assertLessEqual(float((y - mel).abs().max()), 0.43)
        with self.assertRaises(ValueError):
            refine(net, mel, ctrl, codes, steps=0)

    def test_zero_residual_does_not_change_mel(self):
        model = Denoiser(width=16, layers=2).eval()
        mel = torch.randn(32, 128)
        ctrl = torch.ones(32, 131)
        result = refine(model, mel, ctrl, torch.randn_like(mel), steps=3)
        torch.testing.assert_close(result, mel)

    def test_rejects_other_voice_and_other_base(self):
        meta = dict(voice="a", sha256={"best.pt": "first", "bank.pt": "original"})
        validate(meta, meta)
        for other in (
            dict(meta, voice="b"),
            dict(meta, sha256={"best.pt": "second", "bank.pt": "original"}),
        ):
            with self.assertRaises(ValueError):
                validate(meta, other)
