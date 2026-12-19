"""Static architecture choices and independently ablatable memory policies."""
import json
from dataclasses import dataclass
from pathlib import Path

from matting.model import Options


@dataclass(frozen=True)
class ObjectOptions:
    enabled: bool = True
    dim: int = 64
    recent_slots: int = 2
    negative_slots: int = 2
    write_interval: int = 4  # zero freezes the anchor and disables recent writes
    adaptive_write: bool = True
    min_similarity: float = .35
    min_margin: float = .05
    min_visibility: float = .5
    suppress_absent: bool = False


@dataclass(frozen=True)
class TemporalOptions:
    enabled: bool = True
    dim: int = 16
    motion_alignment: bool = True
    adaptive_fusion: bool = True
    sparse_fraction: float = .125  # fraction of sites receiving local search, zero = warp only
    max_displacement: float = 8.


@dataclass(frozen=True)
class VideoOptions:
    image: Options = Options(hr_refine=True, detail_size=512)
    object_memory: ObjectOptions = ObjectOptions()
    temporal_memory: TemporalOptions = TemporalOptions()

    def __post_init__(self):
        o, t = self.object_memory, self.temporal_memory
        if not self.image.dual_head or self.image.size < 64:
            raise ValueError('Video requires dual_head with input size >= 64')
        if any(type(v) is not int for v in (o.dim, t.dim, o.write_interval, o.recent_slots, o.negative_slots)):
            raise ValueError('Memory dimensions, slots and intervals must be integers')
        if min(o.dim, t.dim) < 1 or min(o.write_interval, o.recent_slots, o.negative_slots) < 0:
            raise ValueError('Invalid memory width, capacity or interval')
        if not 0 <= t.sparse_fraction <= 1 or t.max_displacement < 0 or not 0 <= o.min_visibility <= 1:
            raise ValueError('Invalid memory policy')
        for section in (o, t):
            for k, v in vars(section).items():
                if isinstance(getattr(type(section), k), bool) and type(v) is not bool:
                    raise ValueError(f'{k} must be a boolean')

    @classmethod
    def read(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(image=Options(**d.pop('image')), object_memory=ObjectOptions(**d.pop('object_memory')),
                   temporal_memory=TemporalOptions(**d.pop('temporal_memory')), **d)
