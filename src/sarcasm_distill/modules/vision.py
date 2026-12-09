import math
from typing import Dict, List

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter

from ..packing import ImageBatch
from ..runtime import is_lead_rank

IMAGENET_WEIGHTS = "IMAGENET1K_V1"


class FrozenBatchNorm(nn.Module):
    """BatchNorm whose statistics and affine parameters never change."""

    def __init__(self, num_features):
        super().__init__()
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # torchvision checkpoints carry a counter that this module does not use
        state_dict.pop(f"{prefix}num_batches_tracked", None)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        shape = (1, -1, 1, 1)
        weight = self.weight.reshape(shape)
        bias = self.bias.reshape(shape)
        variance = self.running_var.reshape(shape)
        mean = self.running_mean.reshape(shape)
        scale = weight * (variance + 1e-5).rsqrt()
        shift = bias - mean * scale
        return x * scale + shift


class ResNetStages(nn.Module):
    """Selected ResNet stages; the padding mask is propagated to every output."""

    def __init__(self, network, num_channels, train_stages, return_all_stages):
        super().__init__()
        fine_tunable = ("layer2", "layer3", "layer4")
        for name, parameter in network.named_parameters():
            if not train_stages or not any(stage in name for stage in fine_tunable):
                parameter.requires_grad_(False)
        if return_all_stages:
            keep = {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
        else:
            keep = {"layer4": "0"}
        self.body = IntermediateLayerGetter(network, return_layers=keep)
        self.num_channels = num_channels

    def forward(self, images: ImageBatch) -> Dict[str, ImageBatch]:
        padding = images.padding
        assert padding is not None
        outputs: Dict[str, ImageBatch] = {}
        for stage, feature_map in self.body(images.data).items():
            stage_padding = F.interpolate(padding[None].float(), size=feature_map.shape[-2:]).to(torch.bool)[0]
            outputs[stage] = ImageBatch(feature_map, stage_padding)
        return outputs


class ResNetEncoder(ResNetStages):
    """A torchvision ResNet whose last three stages can be unfrozen for fine-tuning."""

    def __init__(self, architecture="resnet50", train_stages=False, return_all_stages=False, dilated=False):
        constructor = getattr(torchvision.models, architecture)
        network = constructor(
            replace_stride_with_dilation=[False, False, dilated],
            weights=IMAGENET_WEIGHTS if is_lead_rank() else None,
            norm_layer=FrozenBatchNorm,
        )
        num_channels = 512 if architecture in ("resnet18", "resnet34") else 2048
        super().__init__(network, num_channels, train_stages, return_all_stages)


class SinusoidalPosition(nn.Module):
    """Standard sine/cosine encoding of the (normalised) 2-D position."""

    def __init__(self, dim_per_axis=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        if scale is not None and not normalize:
            raise ValueError("normalize should be True if scale is passed")
        self.dim_per_axis = dim_per_axis
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale if scale is not None else 2 * math.pi

    def forward(self, images: ImageBatch):
        x = images.data
        padding = images.padding
        assert padding is not None
        valid = ~padding
        y_position = valid.cumsum(1, dtype=torch.float32)
        x_position = valid.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_position = y_position / (y_position[:, -1:, :] + eps) * self.scale
            x_position = x_position / (x_position[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.dim_per_axis, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.dim_per_axis)

        pos_x = x_position[:, :, :, None] / dim_t
        pos_y = y_position[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)


class LearnedPosition(nn.Module):
    """Learned row/column embeddings (up to 50 positions per axis)."""

    def __init__(self, dim_per_axis=256):
        super().__init__()
        self.row_embed = nn.Embedding(50, dim_per_axis)
        self.col_embed = nn.Embedding(50, dim_per_axis)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.row_embed.weight)
        nn.init.uniform_(self.col_embed.weight)

    def forward(self, images: ImageBatch):
        x = images.data
        height, width = x.shape[-2:]
        columns = torch.arange(width, device=x.device)
        rows = torch.arange(height, device=x.device)
        x_embed = self.col_embed(columns)
        y_embed = self.row_embed(rows)
        pos = torch.cat([
            x_embed.unsqueeze(0).repeat(height, 1, 1),
            y_embed.unsqueeze(1).repeat(1, width, 1),
        ], dim=-1)
        return pos.permute(2, 0, 1).unsqueeze(0).repeat(x.shape[0], 1, 1, 1)


def build_position_embedding(cfg):
    dim_per_axis = cfg.pe_dim // 2
    if cfg.pe_kind in ("v2", "sine"):
        return SinusoidalPosition(dim_per_axis, normalize=True)
    if cfg.pe_kind in ("v3", "learned"):
        return LearnedPosition(dim_per_axis)
    raise ValueError(f"unsupported position embedding: {cfg.pe_kind}")


class ResNetWithPositions(nn.Sequential):
    """Runs the ResNet and decorates every returned stage with position encodings."""

    def forward(self, images: ImageBatch):
        stage_outputs = self[0](images)
        features: List[ImageBatch] = []
        positions = []
        for output in stage_outputs.values():
            features.append(output)
            positions.append(self[1](output).to(output.data.dtype))
        return features, positions


def build_cnn_encoder(cfg):
    """ResNet plus position encodings, configured by the ``--cnn*`` and ``--pe_*`` options."""
    positions = build_position_embedding(cfg)
    resnet = ResNetEncoder(
        cfg.cnn,
        train_stages=cfg.cnn_lr > 0,
        return_all_stages=cfg.pe_all_stages,
        dilated=cfg.cnn_dilated,
    )
    encoder = ResNetWithPositions(resnet, positions)
    encoder.num_channels = resnet.num_channels
    return encoder
