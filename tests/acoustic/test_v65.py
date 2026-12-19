"""Synthetic checks for the independent RVC consonant path and forced lyrics."""

import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn

from litesvc.acoustic.v63_phrase import supported_lyrics
from litesvc.acoustic.v64_phone import condition
from litesvc.acoustic import v65_generator as gen
from litesvc.acoustic.v6_lyrics import VOCAB, timed_phones


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.guide = condition(
            timed_phones("0.03 0.13 a\n0.13 0.20 d\n0.20 0.35 i", 40), None
        )[None]
        self.net = gen.ConsonantGenerator()
        self.units = torch.randn(1, 40, 768)
        self.f = torch.full((1, 40), 310.0)
        self.carrier = SimpleNamespace(
            model=SimpleNamespace(
                emb_g=nn.Embedding(1, 16),
                enc_p=lambda u, p, lengths: (
                    u.transpose(1, 2)[:, :192],
                    torch.zeros(1, 192, 40),
                    torch.ones(1, 1, 40),
                ),
                flow=lambda x, mask, g, reverse: x * mask,
                dec=SimpleNamespace(
                    upp=400,
                    lrelu_slope=0.1,
                    num_kernels=2,
                    m_source=lambda f, k: (f.new_zeros((len(f), f.size(1) * k, 1)),),
                    conv_pre=nn.Conv1d(192, 512, 1),
                    cond=nn.Conv1d(16, 512, 1),
                    ups=nn.ModuleList(
                        [
                            nn.ConvTranspose1d(512, 256, 10, 10),
                            nn.ConvTranspose1d(256, 1, 40, 40),
                        ]
                    ),
                    noise_convs=nn.ModuleList(
                        [nn.Conv1d(1, 256, 40, 40), nn.Conv1d(1, 1, 1)]
                    ),
                    resblocks=nn.ModuleList([nn.Identity() for _ in range(4)]),
                    conv_post=nn.Identity(),
                ),
            )
        )

    def render(self, guide):
        torch.manual_seed(70)
        return self.net.render(self.carrier, self.units, self.f, guide)[0]

    def test_exact_bypass_and_counterfactual_with_fixed_pitch(self):
        no_hint = torch.zeros_like(self.guide)
        first = self.render(self.guide)
        self.assertEqual(first.shape, (1, 16000))
        torch.testing.assert_close(self.render(no_hint), first, rtol=0, atol=0)
        with torch.no_grad():
            self.net.location.weight.normal_(0, 0.02)
            self.net.release[-1].weight.normal_(0, 0.02)
        a = self.render(self.guide)
        changed = self.guide.clone()
        changed[changed == VOCAB["d"]] = VOCAB["k"]
        b = self.render(changed)
        self.assertGreater((a - b).abs().max(), 0)
        torch.testing.assert_close(self.render(no_hint), first, rtol=0, atol=0)
        torch.testing.assert_close(a[:, :3000], b[:, :3000])

    def test_wave_gradients_reach_prior_and_both_decoder_stages(self):
        x = self.render(self.guide)
        y = torch.randn_like(x)
        loss = gen.transient(x, y, self.guide, torch.hann_window(512))
        loss.backward()
        for mod in (
            self.net.location,
            self.net.noise,
            self.net.pre,
            self.net.release[-1],
        ):
            self.assertTrue(torch.isfinite(mod.weight.grad).all())
            self.assertGreater(mod.weight.grad.norm(), 0)

    def test_silent_missing_or_vowel_guide_has_no_onset_loss(self):
        guide = self.guide.clone()
        guide[:, :, 0] = VOCAB["i"]
        self.assertFalse(gen.envelope(guide).any())
        x = torch.randn(1, 192, 40)
        self.assertEqual(gen.recovery(x, -x, guide), 0)
        guide = self.guide.clone()
        guide[:, 10:25, 1] = 0
        self.assertFalse(gen.envelope(guide).any())
        with self.assertRaisesRegex(ValueError, "100 Hz"):
            self.net(x, guide[:, :, :4])

    def test_alignment_requires_local_anchors_and_an_active_lead(self):
        guide = self.guide[0, :, :4].clone()
        guide[13:20, 1] = 0.07
        match = np.ones(40)
        match[13:20] = 0
        active = np.ones(40, bool)
        selected, strength = supported_lyrics(guide, match, active)
        self.assertTrue(selected[16])
        self.assertGreater(strength[16], 0.07)
        active[15] = False
        self.assertFalse(supported_lyrics(guide, match, active)[0][16])
        self.assertFalse(supported_lyrics(guide, np.zeros(40), active)[0].any())

    def test_reader_is_frozen_but_passing_gradient_to_wave_features(self):
        reader = gen.LocalReader().eval().requires_grad_(False)
        mel = torch.randn(1, 40, 80, requires_grad=True)
        loss = reader.readback(mel, torch.randn_like(mel), self.guide)
        loss.backward()
        self.assertGreater(mel.grad.norm(), 0)
        for p in reader.parameters():
            self.assertIsNone(p.grad)
