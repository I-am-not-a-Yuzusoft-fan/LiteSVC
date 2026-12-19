"""Synthetic checks for role-bound consonant and vowel transitions."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from litesvc.acoustic import v65_transitions as cv
from litesvc.acoustic.v6_lyrics import VOCAB


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.pair = (VOCAB["n"], VOCAB["i"])
        self.guide = torch.zeros(80, 4)
        for j, phone in [(30, "n"), (32, "i"), (42, "d"), (45, "o")]:
            self.guide[j, 3] = VOCAB[phone]
        self.guide[20:55, 0] = VOCAB["i"]
        self.guide[20:55, 1] = 0.8
        self.guide[30, 1] = 0.08
        self.active = torch.ones(80, dtype=torch.bool)
        self.bank = torch.randn(40, 1536)
        z = torch.zeros(40, 48)
        z[15, self.pair[0]] = 12
        z[16, self.pair[1]] = 12
        self.train = dict(
            split="train", c=self.bank[:, 768:], f=torch.ones(80), logits=z
        )

    def test_weak_attack_requires_contiguous_support(self):
        def allowed():
            return (30, self.pair) in cv.events(self.guide, None, self.active)

        self.assertTrue(allowed())
        self.active[31] = False
        self.assertFalse(allowed())
        self.active[31] = True
        self.guide[35, 0] = 0
        self.assertFalse(allowed())
        self.guide[35, 0] = VOCAB["i"]
        self.guide[42:, 3] = 0
        self.assertFalse(allowed())
        self.guide[30, 1] = 0.9
        self.assertTrue(allowed())

    def test_without_lyrics_only_trusted_evidence_is_used(self):
        events = cv.events(None, self.guide, self.active)
        self.assertEqual(events, [(42, (VOCAB["d"], VOCAB["o"]))])
        self.active[:] = False
        self.assertFalse(cv.events(None, self.guide, self.active))

    def test_only_matching_train_rows_are_indexed(self):
        val = dict(self.train, split="val")
        index = cv.index_rows([val, self.train, val], self.bank)
        self.assertEqual(index[self.pair].shape, (1, 29))
        self.assertEqual(index[self.pair][0, 14].item(), 15)
        with self.assertRaisesRegex(ValueError, "不匹配"):
            cv.index_rows([self.train], -self.bank)
        with self.assertRaisesRegex(ValueError, "长度"):
            cv.index_rows([val], self.bank)

    def test_bounded_masked_retrieval_uses_the_role_bank(self):
        tables = cv.index_rows([self.train], self.bank)
        self.active[31] = False
        query = torch.ones(1, 80, 768)

        def result(items):
            return cv.retrieve(
                query, torch.zeros(768), self.bank, tables, items, 100, self.active
            )

        target, weight = result([(130, self.pair)])
        torch.testing.assert_close(target[0, 30], self.bank[15, 768:])
        self.assertEqual(weight[0, 30], 1)
        self.assertEqual(weight[0, 31], 0)
        self.assertFalse(weight[:, :16].any())
        self.assertFalse(weight[:, 45:].any())
        self.assertFalse(result([(102, self.pair), (142, (11, 6))])[1].any())
        _, overlap = result([(130, self.pair), (136, self.pair)])
        self.assertLessEqual(overlap.max(), 1)

    def test_digest_and_bounds_checked_before_use(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(cv.load(root, "here", self.bank), {})
            tables = {self.pair: torch.full((1, 29), len(self.bank))}
            torch.save(
                dict(format=cv.FORMAT, checkpoint_sha256="here", tables=tables),
                root / cv.FILE,
            )
            with self.assertRaisesRegex(ValueError, "不匹配"):
                cv.load(root, "other", self.bank)
            with self.assertRaisesRegex(ValueError, "无效"):
                cv.load(root, "here", self.bank)
