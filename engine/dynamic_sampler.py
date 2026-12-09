"""Per-step resolution sampling for dynamic-resolution training (config.dynamic_size is not None).

Every optimizer step trains on one (W, H) that is identical on all ranks, so the ranks' step times stay aligned
(a rank on 512^2 would otherwise idle at the all-reduce while another finishes the top rung) and every rank feeds the
regional compile the same shape sequence. The size is a pure function of (rand_seed, epoch, step): reproducible
and free of cross-rank communication. accelerate's BatchSamplerShard hands rank p the batches
k * num_processes + p of this sampler, and all batches of step k are given the same size here (sharding checked
against accelerate 1.14.0 and 1.15.0).

Size distribution (keys of config.dynamic_size):
- with probability ladder_prob one rung of ladder_wh, equal weight per rung: the anchors the released model is
  expected to serve;
- otherwise a random size: long side uniform over multiples of 32 in rand_long_side; ln(long / short) half-normal
  around square (rand_aspect['sigma']), truncated at rand_aspect['max'] by inverse-CDF sampling; landscape or
  portrait with equal probability; short side rounded to a multiple of 32 and floored at rand_short_side_min.
The dataset receives (index, (W, H)) items and resizes image and label to that size (dataset.py __getitem__);
the model then trains on the batch as delivered (birefnet_v2.py dynamic_training).

Which images a step gets (config.dynamic_size['sample_pairing']):
- a dict (the preset): the size sequence is unchanged and every image is still used once per epoch, but the
  images are reordered so that each is resized with little anisotropic stretch and little enlargement
  (pair_samples_to_sizes). The order is a pure function of (rand_seed, epoch) and needs the native image
  sizes from the 4-column train_list;
- None: a random permutation, independent of the size, so an image can be stretched or enlarged a lot.

num_workers is per rank (each torchrun process owns a DataLoader), so N GPUs run N * num_workers worker
processes; the other loader options match the fixed-size loader in engine/data.py.
"""
import math
from statistics import NormalDist

import numpy as np
import torch

from configs.config import config


def sample_size_wh(spec: dict, seed: int, epoch: int, step: int) -> tuple[int, int]:
    """(W, H) of one optimizer step: a ladder rung with probability ladder_prob, else the random segment."""
    rng = np.random.default_rng((seed, epoch, step))
    if rng.random() < spec['ladder_prob']:
        w, h = spec['ladder_wh'][rng.integers(len(spec['ladder_wh']))]
        return int(w), int(h)
    lo, hi = spec['rand_long_side']
    long_side = 32 * int(rng.integers(lo // 32, hi // 32 + 1))
    aspect = NormalDist(0.0, spec['rand_aspect']['sigma'])
    # Half-normal in ln(long / short) truncated at max: inverse CDF over [0.5, cdf(ln max)).
    log_ratio = aspect.inv_cdf(0.5 + rng.random() * (aspect.cdf(math.log(spec['rand_aspect']['max'])) - 0.5))
    short_side = max(32 * int(long_side / math.exp(log_ratio) / 32 + 0.5), spec['rand_short_side_min'])
    return (long_side, short_side) if rng.random() < 0.5 else (short_side, long_side)


def pair_samples_to_sizes(image_wh: np.ndarray, slot_wh: np.ndarray, swap_rounds: int, rng: np.random.Generator) -> np.ndarray:
    """Image index for every slot of an epoch, each image at most once, chosen to fit the slot's (W, H).

    Starts from a random order and, swap_rounds times, pairs all slots at random and swaps the two images of a
    pair when that lowers the summed cost: squared log anisotropic stretch plus squared log enlargement.
    """
    log_image, log_slot = np.log(image_wh), np.log(slot_wh)

    def cost(images, slots):
        log_scale = log_slot[slots] - log_image[images]         # per-axis log resize factor, shape (N, 2)
        return (log_scale[:, 0] - log_scale[:, 1]) ** 2 + np.maximum(log_scale.max(axis=1), 0.0) ** 2

    num_slots = len(slot_wh)
    order = rng.permutation(len(image_wh))[:num_slots]
    for _ in range(swap_rounds):
        pairing = rng.permutation(num_slots)
        a, b = pairing[:num_slots // 2], pairing[num_slots // 2:2 * (num_slots // 2)]
        image_a, image_b = order[a], order[b]
        swap = cost(image_b, a) + cost(image_a, b) < cost(image_a, a) + cost(image_b, b)
        order[a[swap]], order[b[swap]] = image_b[swap], image_a[swap]
    return order


class DynamicSizeBatchSampler(torch.utils.data.BatchSampler):
    """Batches of (index, (W, H)) whose size depends only on (seed, epoch, batch_idx // num_processes)."""

    def __init__(self, sampler, batch_size: int, num_processes: int, spec: dict, seed: int, epoch_st: int,
                 image_sizes_wh=None):
        super().__init__(sampler, batch_size, drop_last=True)
        self.num_processes, self.spec, self.seed = num_processes, spec, seed
        self.epoch = epoch_st
        self.image_wh = None
        if spec['sample_pairing'] is not None:
            if image_sizes_wh is None:
                raise ValueError("dynamic_size['sample_pairing'] needs the im_w / im_h columns of train_list "
                                 "(tools/build_data_lists.py --with-size).")
            self.image_wh = np.asarray(image_sizes_wh, dtype=np.float64)

    def __iter__(self):
        # Own epoch counter: train.py never calls set_epoch, and accelerate calls it only on an unsharded batch sampler.
        epoch, self.epoch = self.epoch, self.epoch + 1
        if self.image_wh is None:
            for batch_idx, batch in enumerate(super().__iter__()):
                # accelerate's BatchSamplerShard gives rank p the batches k * num_processes + p: one size per step k.
                size_wh = sample_size_wh(self.spec, self.seed, epoch, batch_idx // self.num_processes)
                yield [(idx, size_wh) for idx in batch]
            return
        num_batches = len(self)
        step_sizes = [sample_size_wh(self.spec, self.seed, epoch, step)
                      for step in range(-(-num_batches // self.num_processes))]
        batch_sizes = [step_sizes[batch_idx // self.num_processes] for batch_idx in range(num_batches)]
        order = pair_samples_to_sizes(
            self.image_wh, np.repeat(np.asarray(batch_sizes, dtype=np.float64), self.batch_size, axis=0),
            self.spec['sample_pairing']['swap_rounds'], np.random.default_rng((self.seed, epoch)),
        )
        for batch_idx, size_wh in enumerate(batch_sizes):
            yield [(int(idx), size_wh) for idx in order[batch_idx * self.batch_size:(batch_idx + 1) * self.batch_size]]


def prepare_dynamic_dataloader(dataset: torch.utils.data.Dataset, batch_size: int, num_processes: int):
    """Training DataLoader whose batches all share one sampled (W, H) per step across ranks."""
    spec = config.dynamic_size
    batch_sampler = DynamicSizeBatchSampler(
        torch.utils.data.RandomSampler(dataset), batch_size, num_processes,
        spec=spec, seed=config.rand_seed, epoch_st=config.epoch_st, image_sizes_wh=dataset.image_sizes_wh,
    )
    return torch.utils.data.DataLoader(
        dataset=dataset, batch_sampler=batch_sampler, num_workers=spec['num_workers'], pin_memory=True,
        prefetch_factor=2, persistent_workers=False,
    )
