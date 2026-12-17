import unittest
import torch
from litesvc.acoustic.v6 import Singer, phone_pool
from litesvc.acoustic.spectral_loss import SpectralLoss


class V6Decoder(unittest.TestCase):
    def test_no_leak_across_closed_boundary(self):
        x = torch.tensor([[[1.0], [1.0], [9.0], [9.0]]])
        e = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
        torch.testing.assert_close(phone_pool(x, e), x)
        torch.testing.assert_close(phone_pool(x, e * 0), torch.full_like(x, 5))
        torch.testing.assert_close(phone_pool(x[:, :1], e[:, :1]), x[:, :1])

    def test_dual_features_and_boundary_receive_gradients(self):
        net = Singer()
        x = torch.randn(2, 17, 768, requires_grad=True)
        w = torch.randn_like(x, requires_grad=True)
        units, logits, mel, *_ = net(x, w, -x, torch.ones(2, 17), torch.zeros(2, 17, 7))
        self.assertEqual(units.shape, x.shape)
        self.assertEqual(mel.shape, (2, 17, 80))
        self.assertEqual(logits.shape, (2, 17))
        units.square().mean().backward()
        for v in (x, w, net.boundary[-1].weight, net.residual[-1].weight):
            self.assertGreater(v.grad.abs().sum().item(), 0)

    def test_waveform_losses(self):
        loss = SpectralLoss("cpu")
        x = torch.randn(2, 12800)
        torch.testing.assert_close(loss.waveform(x, x), torch.zeros(3))
        y = x.roll(300, 1).requires_grad_()
        values = loss.waveform(y, x)
        self.assertTrue((values > 0).all())
        values.sum().backward()
        self.assertTrue(torch.isfinite(y.grad).all())
