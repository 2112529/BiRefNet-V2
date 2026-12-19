from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch

from matting.model import Options
from video.__main__ import options, parser
from video.config import VideoOptions, ObjectOptions, TemporalOptions
from video.data import sequences, pair
from video.memory import ObjectMemory, TemporalMemory
from video.model import VideoModel, save_model, load_model
from video.run import dtssd, seg_scores, evaluate
from video.train import trainable, sequence_loss


def config(obj=True, temp=True):
    return VideoOptions(Options(size=128), ObjectOptions(enabled=obj), TemporalOptions(enabled=temp))


def test_options():
    args = parser().parse_args(['profile', '--ckpt', 'x', '--no-object-memory', '--sparse-fraction', '0',
                                '--no-motion-alignment', '--no-hr-refine', '--size', '128'])
    opt = options(args)
    assert not opt.object_memory.enabled
    assert opt.temporal_memory.enabled and not opt.temporal_memory.motion_alignment
    assert opt.temporal_memory.sparse_fraction == 0 and opt.image == Options(size=128, detail_size=512)
    with pytest.raises(ValueError):
        VideoOptions(temporal_memory=TemporalOptions(sparse_fraction=2))


def test_object_bank_visibility_margin_interval_and_recovery():
    m = ObjectMemory(ObjectOptions(dim=3))
    keys = torch.zeros(3, 3, 8, 8)
    keys[:, 0] = 1
    mask = torch.zeros(3, 1, 8, 8)
    mask[:, :, :4] = 1
    bank = m.initialize(keys, mask, 1 - mask)
    assert bank.negative[:, :, 0].eq(1).all()
    visible = torch.tensor([[5.], [-5.], [5.]])
    margin = mask.clone()
    margin[2].zero_()
    args = keys, bank, mask, visible, (mask, margin)
    before, written = m.update(*args, 3)
    assert not written.any() and not before.recent.any()
    new, written = m.update(*args, 4)
    assert written[:, 0].tolist() == [True, False, False]
    assert new.misses[:, 0].tolist() == [0, 1, 0]
    assert torch.equal(new.anchor, bank.anchor)
    assert new.recent[0, 0, 0] == 1 and not bank.recent.any()
    empty = m.initialize(keys, torch.zeros_like(mask), None)
    new, written = m.update(keys, empty, *args[2:], 4)
    assert new.anchor.any() and not written.any()
    frozen = ObjectMemory(ObjectOptions(dim=3, write_interval=0))
    assert not frozen.update(*args, 4)[1].any()


@pytest.mark.parametrize('fraction', [0., .125, 1.])
def test_sparse_motion_gradient_and_invalid_coordinates(fraction):
    m = TemporalMemory(TemporalOptions(sparse_fraction=fraction, dim=1, max_displacement=16))
    torch.nn.init.normal_(m.inject.weight)
    x = torch.randn(2, 96, 8, 8)
    old = torch.randn(2, 1, 8, 8, requires_grad=True)
    prior = torch.rand(2, 1, 8, 8)
    first, now, change = m(x, None, None)
    assert change is None and torch.equal(x, first)
    m.motion[-1].bias.data.zero_()
    m.motion[-1].weight.data.zero_()
    output, saved, change = m(x, old, prior)
    assert change.shape == (2, 1, 4, 4)
    output.square().mean().backward()
    for param in (m.motion[-1].bias, m.change[-1].weight, old):
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
    m.motion[-1].bias.data.fill_(20)
    m.inject.bias.data.fill_(1.)
    output, saved, _ = m(x, old, prior)
    assert torch.equal(output, x) and torch.equal(saved, now)


@torch.no_grad()
def test_reference_reset_ablation_and_staged_checkpoints(tmp_path):
    torch.manual_seed(12)
    full = VideoModel(config()).eval()
    x = torch.randn(1, 3, 128, 128)
    mask = torch.zeros(1, 1, 128, 128)
    mask[..., :64] = 1
    expected = full.base(x, return_heads=True)
    _, state = full(x, reference=mask)
    first_bytes = state.nbytes()
    for _ in range(6):
        output, state = full(x, state)
        assert state.nbytes() == first_bytes
        for k in expected:
            assert torch.equal(output[k], expected[k])
    assert state.frame == 7
    full.objects.condition[-1].weight.normal_(std=.01)
    full.temporal.inject.weight.normal_(std=.01)
    corrected, new = full(x, state, reference=1 - mask, negative=mask)
    fresh, fresh_state = full(x, reference=1 - mask, negative=mask)
    assert torch.equal(corrected['alpha'], fresh['alpha'])
    assert new.frame == 1 and not new.objects.recent.any()
    assert torch.equal(new.objects.anchor, fresh_state.objects.anchor)
    assert not torch.equal(state.objects.anchor, new.objects.anchor)
    path = tmp_path / 'video.pth'
    save_model(full, path)
    for obj, temp in [(False, False), (True, False), (False, True), (True, True)]:
        model = load_model(config(obj, temp), path).eval()
        _, state = model(x)
        out, state = model(2 * x, state)
        baseline = model.base(2 * x, return_heads=True)
        assert (state.objects is not None) == obj and (state.detail is not None) == temp
        assert torch.equal(baseline['alpha'], out['alpha']) == (not obj and not temp)
        if not obj and not temp:
            assert state.nbytes() == 0
        if not obj:
            with pytest.raises(ValueError, match='object memory'):
                model(x, reference=mask)
        if obj and not temp:
            save_model(model, tmp_path / 'one.pth')
    with pytest.raises(RuntimeError):
        load_model(config(), tmp_path / 'one.pth')
    load_model(config(), tmp_path / 'one.pth', init=True)


def test_training_branches_and_absence():
    torch.manual_seed(2)
    opts = replace(config(), object_memory=ObjectOptions(suppress_absent=True))
    model = VideoModel(opts)
    trainable(model, ['objects', 'temporal'])
    batch = {'x': torch.randn(1, 3, 3, 128, 128), 'target': torch.rand(1, 3, 1, 128, 128)}
    loss = sequence_loss(model, batch, 'alpha', True, .5, .1)
    loss.backward()
    for p in (model.objects.condition[-1].weight, model.temporal.inject.weight,
              model.temporal.change[-1].weight, model.objects.visibility[-1].weight):
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.base.parameters())
    model.eval()
    model.objects.visibility[-1].bias.data.fill_(-100)
    with torch.no_grad():
        _, state = model(batch['x'][:, 0], reference=batch['target'][:, 0])
        lost, state = model(batch['x'][:, 1], state)
        assert lost['alpha'].max() == -20 and not state.detail.any() and not state.prior.any()
        assert state.objects.anchor.any()
        model.objects.visibility[-1].bias.data.fill_(100)
        out, state = model(batch['x'][:, 2], state)
        assert state.objects.misses.item() == 0 and out['seg'].max() > -20


def test_data_metrics_and_eval(tmp_path):
    for folder in ['im', 'gt']:
        (tmp_path / folder / 'id').mkdir(parents=True)
    gt = np.zeros((64, 80), np.uint8)
    gt[:24] = 1
    for n in [1, 10, 2]:
        cv2.imwrite(str(tmp_path / 'gt/id' / f'{n}.png'), gt)
        cv2.imwrite(str(tmp_path / 'im/id' / f'{n}.png'), gt * 120)
    name, pairs = next(sequences(tmp_path))
    assert name == 'id' and [p.stem for p, _ in pairs] == ['1', '2', '10']
    _, binary = pair(pairs[0], None, binary=True)
    assert binary.max() == 255
    assert seg_scores(gt, binary)['JF_proxy'] == 1.
    assert seg_scores(1 - gt, binary)['J'] == 0.
    assert dtssd(gt, gt) == 0 and dtssd(np.ones_like(gt), np.zeros_like(gt)) == 100
    path = tmp_path / 'check.pth'
    save_model(VideoModel(config()), path)
    args = parser().parse_args(['eval', '--ckpt', str(path), '--data', str(tmp_path),
                                '--device', 'cpu', '--task', 'seg', '--first-gt'])
    result = evaluate(args, config())
    assert result['clips']['id']['frames'] == 2 and result['clips']['id']['transitions'] == 1
    assert {'dtSSD', 'edge_dtSSD'} <= result['macro'].keys()


def test_sparse_budget_selects_only_high_change_queries():
    module = TemporalMemory(TemporalOptions(dim=2, sparse_fraction=.125))
    aligned = torch.zeros(2, 2, 4, 4)
    previous = torch.ones_like(aligned)
    change = torch.arange(16).view(1, 1, 4, 4).expand(2, -1, -1, -1).clone()
    change[1] = change[1].flip(-1)
    result = module.retrieve(previous, previous, aligned, change, aligned)
    assert torch.equal(result > 0, (change >= 14).expand_as(result))


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason='requires a BF16 capable CUDA device')
def test_autocast_video_unroll():
    model = VideoModel(config()).cuda()
    trainable(model, ['objects', 'temporal'])
    batch = {'x': torch.randn(1, 3, 3, 128, 128, device='cuda'),
             'target': torch.rand(1, 3, 1, 128, 128, device='cuda')}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = sequence_loss(model, batch, 'alpha', True, .5, .1)
    loss.backward()
    assert torch.isfinite(loss) and model.temporal.inject.weight.grad.isfinite().all()
