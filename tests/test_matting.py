import numpy as np
import pytest
import torch
from torch.nn import functional as F

from matting.__main__ import alpha_scores
from matting.model import Options, build, load
from matting.train import alpha_loss, trainable
from models.birefnet_v2.matting import DetailRefiner


def test_config_and_scores():
    with pytest.raises(ValueError):
        Options(dual_head=False, hr_refine=True)
    gt = np.array([[0, 128, 255]], np.uint8)
    assert alpha_scores(gt / 255., gt)['MSE_x1000'] == 0
    assert alpha_scores(np.zeros_like(gt), np.full_like(gt, 255))['MAD_x1000'] == 1000
    assert torch.isfinite(alpha_loss(torch.zeros(1, 1, 4, 4), torch.ones(1, 1, 4, 4)))


def test_refiner_native_shape_and_gradients():
    m = DetailRefiner(96)
    rgb = torch.randn(1, 3, 153, 239, requires_grad=True)
    shallow = torch.randn(1, 96, 32, 32, requires_grad=True)
    coarse = torch.randn(1, 1, 128, 128)
    target = torch.rand(1, 1, 153, 239)
    prediction = m(rgb, shallow, coarse)
    torch.testing.assert_close(prediction, F.interpolate(coarse, target.shape[2:], mode='bilinear',
                                                        align_corners=False))
    opt = torch.optim.SGD(m.parameters(), lr=.01)
    alpha_loss(prediction, target).backward()
    opt.step()
    alpha_loss(m(rgb, shallow, coarse), target).backward()
    for x in (rgb, shallow, m.rgb[0].weight):
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_stages_and_legacy_outputs(tmp_path):
    torch.manual_seed(7)
    base = build(Options(size=128, dual_head=False)).eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        expected = base(x)[-1]
        assert set(base(x, return_heads=True)) == {'seg'}
    path = tmp_path / 'single.pth'
    torch.save(base.state_dict(), path)
    del base
    dual = Options(size=128)
    with pytest.raises(ValueError, match='mismatch'):
        load(dual, path)
    m = load(dual, path, 'alpha')
    assert sum(p.numel() for p in trainable(m, 'alpha', dual)) == 193
    with torch.no_grad():
        y = m(x, return_heads=True)
        assert torch.equal(expected, y['seg'])
        assert torch.equal(y['alpha'], y['seg'])
    m.decoder.alpha_head.bias.data.add_(1)
    path = tmp_path / 'dual.pth'
    torch.save(m.state_dict(), path)
    del m
    hr = Options(size=128, hr_refine=True)
    m = load(hr, path, 'refine')
    assert sum(p.numel() for p in trainable(m, 'refine', hr)) == 2393
    original = torch.randn(1, 3, 199, 251)
    with torch.no_grad():
        y = m(x, return_heads=True, original=original)
        assert torch.equal(y['seg'], expected)
        assert not torch.equal(y['seg'], y['coarse_alpha'])
        assert y['alpha'].shape[-2:] == (199, 251)
        assert set(m(x, return_heads=True, seg_only=True)) == {'seg'}
    assert not m.decoder.conv_out1.training
    assert not m.bb.training
