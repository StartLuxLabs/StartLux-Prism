"""Q6P repacking, dispatch and Triton arithmetic on synthetic blocks. No GGUF file needed.

    python tests/test_q6p.py
"""
import os
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from startlux_prism import gguf_weights as GW  # noqa: E402
from startlux_prism.gguf import GGML_Q4_K, GGML_Q6_K  # noqa: E402
from startlux_prism.kernels import w4a8 as W  # noqa: E402


def weights():
    gen = torch.Generator().manual_seed(71)
    raw = torch.randint(0, 256, (130, 3, 210), generator=gen, dtype=torch.uint8)
    raw[..., 208:] = torch.randn(130, 3, 1, generator=gen).half().view(torch.uint8)
    return GW.KQuant(raw, GGML_Q6_K, 768)


class TestQ6P(unittest.TestCase):
    def test_rounding(self):
        q = torch.zeros(1, 256, dtype=torch.int8)
        q.view(8, 32)[:, :6] = torch.tensor([-32, 31, -3, -1, 1, 3])
        sc = torch.tensor([[[-4, 0, 4, 0, -128, 127, 0, 0, 1, -8, 5, 0, 0, 0, 0, 0]]], dtype=torch.int8)
        v, s = W._q6p(q, sc)
        self.assertEqual(s.flatten().tolist(), [1, 1, 32, 1, 2, 2, 1, 1])
        self.assertEqual(v.view(8, 32)[:4, 0].tolist(), [127, -128, 127, 0])
        self.assertEqual(v.view(8, 32)[4, :6].tolist(), [-16, 16, -2, 0, 0, 2])

    def test_default_and_segments(self):
        kq = weights()
        w = W.repack(kq)
        self.assertEqual(w.kind, "q6k")
        scale = w.sc.transpose(0, 1).float() * w.d.T[..., None]
        original = w.q.float() * scale.reshape(w.n, -1).repeat_interleave(16, dim=1)
        self.assertTrue(torch.equal(original, kq.dequant()))
        q4 = GW.KQuant(torch.zeros(2, 3, 144, dtype=torch.uint8), GGML_Q4_K, kq.k)
        for enabled in (False, True):
            segs = W.segments([q4, kq, kq], "cpu", q6p=enabled)
            self.assertEqual([(t.kind, off) for t, off in segs], [("q4k", 0), ("q6p" if enabled else "q6k", 2)])
            self.assertEqual(segs[1][0].sc.shape, (3, 260, 8 if enabled else 16))
        p = W.repack(kq, q6p=True)
        sc = w.sc.transpose(0, 1).float()
        shared = (sc.reshape(w.n, 3, 8, 2).abs().amax(-1) / 4).ceil().clamp_min(1)
        self.assertEqual(p.sc.dtype, torch.uint8)
        self.assertTrue(torch.equal(p.sc.transpose(0, 1), shared))
        block = (w.q.view(w.n, 3, 16, 16) * sc[..., None]).reshape(w.n, 3, 8, 32)
        expected = (block / shared[..., None]).round().clamp(-128, 127)
        self.assertTrue(torch.equal(expected.to(torch.int8).view_as(p.q), p.q))

    def test_dispatch(self):
        w = W.repack(weights(), q6p=True)
        self.assertFalse(W.wgmma_ok(128, 128, w.k, w))
        with patch.object(W, "_table", return_value={("q6k", w.n, w.k): [(128, (20, 3))]}), \
                patch.object(W, "wgmma_ok", return_value=True):
            self.assertEqual(W.pick_cuda(128, w.n, w.kind, w.k), W.pick_rule(128, w.n, w.kind))
        self.assertEqual([c for c in W.CUDA_CFGS if W.supports_cfg(w.kind, c)], list(range(13)))
        key = (w.kind, w.n, w.k)
        for cfg in [(c, 2) for c in range(13, 22)] + [(-1, 2), (2, 1), (2, 5)]:
            with self.assertRaisesRegex(ValueError, "Q6P"):
                W.gemm(torch.empty(1, w.k), None, None, w, None, None, cfg=cfg)
            with patch.object(W, "_table", return_value={key: [(1, cfg)]}):
                self.assertEqual(W.pick_cuda(1, w.n, w.kind, w.k), W.pick_rule(1, w.n, w.kind))
        with patch.object(W, "_table", return_value={key: [(1, (3, 2))]}):
            self.assertEqual(W.pick_cuda(1, w.n, w.kind, w.k), (3, 2))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_triton(self):
        gen = torch.Generator(device="cuda").manual_seed(15)
        kq = weights().to("cuda")
        for enabled in (False, True):
            w = W.repack(kq, q6p=enabled)
            for m, live in ((1, 1), (64, 50), (257, 201), (7, 0)):
                x, a, xs = W.quantize_ref(torch.randn(m, w.k, generator=gen, device="cuda"))
                ref = W.gemm_ref(x, a, xs, w)
                n = torch.tensor([live], device="cuda", dtype=torch.int32)
                for epi in (0, 1):
                    dtype = torch.float32 if epi else torch.bfloat16
                    out = torch.randn(m, w.n + 4, device="cuda", dtype=dtype, generator=gen)
                    expected = out.clone()
                    dst = expected[:live, 2:-2]
                    dst.copy_(dst + ref[:live] if epi else ref[:live])
                    W.gemm_triton(x, a, xs, w, out[:, 2:-2], n, epi=epi)
                    self.assertTrue(torch.equal(out, expected), (w.kind, m, live, epi))


if __name__ == "__main__":
    unittest.main()
