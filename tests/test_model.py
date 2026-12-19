import threading
import time

import torch
import torch.nn as nn

import ema_lightning.decoder as decoder_module
from ema_lightning.decoder import Decoder
from ema_lightning.model import masked_group_norm


def test_masked_group_norm_matches_group_norm_without_padding():
    norm = nn.GroupNorm(1, 8)
    norm.weight.data.normal_()
    norm.bias.data.normal_()
    x = torch.randn(3, 8, 11)
    assert torch.allclose(masked_group_norm(x, norm, torch.ones(3, 1, 11)), norm(x), atol=1e-5)


def test_text_stage_is_exact_under_padding(model):
    ids = [torch.randint(2, 40, (n,)) for n in (7, 13)]
    batch = torch.zeros(2, 20, dtype=torch.long)
    for i, row in enumerate(ids):
        batch[i, :row.numel()] = row
    h, dur = model.text_stage(batch, batch != 0)
    for i, row in enumerate(ids):
        h1, d1 = model.text_stage(row[None], torch.ones(1, row.numel(), dtype=torch.bool))
        assert torch.allclose(h[i, :row.numel()], h1[0], atol=1e-5)
        assert torch.allclose(dur[i, :row.numel()], d1[0], atol=1e-5)
        assert (dur[i, row.numel():] == 0).all()


def test_decoder_upsamples_with_pytorch_kernel_on_cpu(decoder, monkeypatch):
    z, lengths = torch.randn(2, 64, 17), torch.tensor([17, 11])
    with monkeypatch.context() as m:
        m.setattr(decoder_module, "_upsample", lambda up, x: up(x))
        expected = decoder(z, lengths)
    calls = []
    forward = nn.ConvTranspose1d.forward
    monkeypatch.setattr(nn.ConvTranspose1d, "forward", lambda self, *a: calls.append(1) or forward(self, *a))
    audio = decoder(z, lengths)
    assert not calls  # nn.ConvTranspose1d would pick oneDNN on a CPU
    assert torch.allclose(audio, expected, atol=1e-6)


def test_decoder_upsampling_follows_cpu_autocast(decoder, monkeypatch):
    z, lengths = torch.randn(2, 64, 17), torch.tensor([17, 11])
    with monkeypatch.context() as m, torch.autocast("cpu", dtype=torch.bfloat16):
        m.setattr(decoder_module, "_upsample", lambda up, x: up(x))
        expected = decoder(z, lengths)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        audio = decoder(z, lengths)
    assert audio.dtype == expected.dtype == torch.bfloat16
    assert torch.allclose(audio.float(), expected.float(), atol=1e-2)


def test_decoder_leaves_onednn_on_for_other_threads(decoder):
    z = torch.randn(1, 64, 40)
    alone = decoder(z)
    outputs, done, seen = [], threading.Event(), set()

    def decode():
        for _ in range(10):
            outputs.append(decoder(z))
        done.set()

    worker = threading.Thread(target=decode)
    worker.start()
    while not done.is_set():  # what any other thread sees while the decoder runs
        seen.add(torch.backends.mkldnn.enabled)
        time.sleep(0)
    worker.join()
    assert seen == {True}
    assert all(torch.allclose(out, alone, atol=1e-6) for out in outputs)


def test_decoder_is_exact_under_padding():
    torch.manual_seed(0)
    decoder = Decoder(ch=64, rb_kernels=(3, 5), rb_dilations=((1, 3), (1, 3))).eval()
    z = torch.randn(1, 64, 20)
    padded = torch.cat([z, torch.randn(1, 64, 13)], -1)
    exact = decoder(z)
    masked = decoder(padded, torch.tensor([20]))[:, :exact.shape[1]]
    assert torch.allclose(masked, exact, atol=1e-6)
