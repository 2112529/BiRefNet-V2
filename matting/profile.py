"""Report executed shapes and counted operations for a single, fixed input."""
import torch
from torch.utils.flop_counter import FlopCounterMode


@torch.no_grad()
def profile(model, size, detail_size):
    shapes = {}
    hooks = []

    def record(name):
        def hook(module, args, result):
            if isinstance(result, torch.Tensor):
                shapes[name] = [list(args[0].shape), list(result.shape)]
            elif name == 'bb':
                shapes[name] = [list(x.shape) for x in result]
        return hook

    for name, module in model.named_modules():
        if (name in ('bb', 'squeeze_module', 'decoder.conv_out1', 'decoder.alpha_head',
                     'decoder.refiner.rgb', 'decoder.refiner.fuse', 'decoder.refiner.residual')
                or name.rpartition('.')[0] in ('bb.model.blocks', 'decoder.pyramid_necks',
                                                'decoder.decoder_blocks', 'decoder.inward_refs')):
            hooks.append(module.register_forward_hook(record(name)))
    x = torch.zeros(1, 3, size, size, device=next(model.parameters()).device)
    original = x.new_zeros((1, 3, detail_size, detail_size)) if detail_size else x
    try:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH), FlopCounterMode(display=False) as counts:
            pred = model(x, return_heads=True, original=original)
    finally:
        for hook in hooks:
            hook.remove()
    return dict(parameters=sum(p.numel() for p in model.parameters()),
                counted_GFLOP=counts.get_total_flops() / 1e9,
                operators={str(k): v for k, v in counts.get_flop_counts()['Global'].items()},
                shapes=shapes, logits={k: list(v.shape) for k, v in pred.items()})


@torch.inference_mode()
def cuda_bench(model, size, detail_size, precision, steps=20):
    """Batch-one forward only, on an already resident synthetic image."""
    import statistics
    import time

    device = next(model.parameters()).device
    if precision == 'bf16':
        model.bfloat16()
    x = torch.randn(1, 3, size, size, device=device)
    rgb = x if not detail_size or detail_size == size else x.new_zeros(1, 3, detail_size, detail_size)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for i in range(steps + 5):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'autocast'):
            model(x, original=rgb, return_heads=True)
        torch.cuda.synchronize(device)
        if i >= 5:
            samples.append(1000 * (time.perf_counter() - start))
    return dict(gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                precision=precision, size=size, detail_size=rgb.shape[-1],
                forward_median_ms=statistics.median(samples), samples_ms=samples,
                allocated_MB=torch.cuda.max_memory_allocated(device) / 1e6,
                reserved_MB=torch.cuda.max_memory_reserved(device) / 1e6)
