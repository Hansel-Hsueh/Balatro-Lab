"""Validated per-experiment attention shape. Pure metadata; no Torch allocation."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class AttentionSpec:
    layers: int = 1
    heads: int = 4
    width: int = 32

    def __post_init__(self):
        for value, label, low, high in ((self.layers, '层数', 1, 6), (self.heads, '头数', 1, 16), (self.width, '宽度', 8, 128)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{label}须为 {low}–{high} 的整数')
        if self.width % self.heads:
            raise ValueError('模型宽度必须能被注意力头数整除')

    @classmethod
    def parse(cls, obj):
        if not isinstance(obj, dict) or obj.keys() != {'layers', 'heads', 'width'}:
            raise ValueError('模型结构须包含层数、头数和宽度')
        return cls(**obj)

    def to_dict(self):
        return asdict(self)


DEFAULT_SPEC = AttentionSpec()
# Largest supported float32 model fits as base64 + the bounded history in this budget.
MAX_CHECKPOINT_BYTES = 8 * 1024 * 1024
