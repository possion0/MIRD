from dataclasses import dataclass, field
from typing import List


@dataclass
class LMSettings:
    checkpoint: str = ""


@dataclass
class LoraSettings:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    bias: str = "none"


@dataclass
class BridgeSettings:
    """MLP that maps a fused multimodal vector into the embedding space of the LM."""
    in_dim: int = 768
    mid_dim: int = 2048
    out_dim: int = 3584  # hidden size of Qwen2.5-7B (896 for the 0.5B model)
    dropout: float = 0.1


@dataclass
class DetectorSettings:
    lm: LMSettings = field(default_factory=LMSettings)
    lora: LoraSettings = field(default_factory=LoraSettings)
    bridge: BridgeSettings = field(default_factory=BridgeSettings)
    mode: str = "perception"
    device: str = "cuda"
