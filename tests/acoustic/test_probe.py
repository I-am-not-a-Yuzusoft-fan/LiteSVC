import io
import unittest
import torch
from litesvc.acoustic.probe import AcousticModel


class Probe(unittest.TestCase):
    def test_cpu_step_and_roundtrip(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        model = AcousticModel()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        features = torch.randn(2, 771, 48).split([768, 1, 1, 1], dim=1)
        output = model(*features)
        self.assertEqual(output.shape, (2, 80, 48))
        loss = torch.nn.functional.l1_loss(output, torch.randn_like(output))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
        )
        opt.step()
        with torch.no_grad():
            actual = model(*features)
            self.assertFalse(torch.equal(output, actual))
            buf = io.BytesIO()
            torch.save(model.state_dict(), buf)
            buf.seek(0)
            restored = AcousticModel()
            restored.load_state_dict(torch.load(buf, weights_only=True))
            torch.testing.assert_close(actual, restored(*features))
