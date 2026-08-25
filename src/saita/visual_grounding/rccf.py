"""RCCF visual grounding model with a DLA-34 visual backbone."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class BasicBlock(nn.Module):
    def __init__(
        self, inplanes: int, planes: int, stride: int = 1, dilation: int = 1
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            inplanes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            bias=False,
            dilation=dilation,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            padding=dilation,
            bias=False,
            dilation=dilation,
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.stride = stride
        self.downsample = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, inputs: torch.Tensor, *_args, **_kwargs) -> torch.Tensor:
        residual = inputs
        output = self.relu(self.bn1(self.conv1(inputs)))
        output = self.bn2(self.conv2(output))
        if self.downsample is not None:
            residual = self.downsample(inputs)
        return self.relu(output + residual)


class Tree(nn.Module):
    def __init__(
        self,
        levels: int,
        block,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        level_root: bool = False,
        root_dim: int = 0,
        root_kernel_size: int = 1,
        dilation: int = 1,
        root_residual: bool = False,
    ) -> None:
        super().__init__()
        if root_dim == 0:
            root_dim = 2 * out_channels
        if level_root:
            root_dim += in_channels
        if levels == 1:
            self.tree1 = block(in_channels, out_channels, stride, dilation=dilation)
            self.tree2 = block(out_channels, out_channels, 1, dilation=dilation)
            self.root = Root(root_dim, out_channels, root_kernel_size, root_residual)
        else:
            self.tree1 = Tree(
                levels - 1,
                block,
                in_channels,
                out_channels,
                stride,
                root_dim=0,
                dilation=dilation,
                root_residual=root_residual,
            )
            self.tree2 = Tree(
                levels - 1,
                block,
                out_channels,
                out_channels,
                root_dim=root_dim + out_channels,
                dilation=dilation,
                root_residual=root_residual,
            )
        self.level_root = level_root
        self.root_dim = root_dim
        self.downsample = (
            nn.MaxPool2d(stride, stride=stride) if stride > 1 else None
        )
        self.project = None
        if in_channels != out_channels:
            self.project = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.levels = levels

    def forward(
        self,
        inputs: torch.Tensor,
        residual: torch.Tensor | None = None,
        children: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        children = [] if children is None else children
        bottom = self.downsample(inputs) if self.downsample else inputs
        residual = self.project(bottom) if self.project else bottom
        if self.level_root:
            children.append(bottom)
        first = self.tree1(inputs, residual)
        if self.levels == 1:
            second = self.tree2(first)
            return self.root(second, first, *children)
        children.append(first)
        return self.tree2(first, children=children)


class Root(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, residual: bool
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            bias=False,
            padding=(kernel_size - 1) // 2,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.residual = residual

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        output = self.bn(self.conv(torch.cat(inputs, dim=1)))
        if self.residual:
            output = output + inputs[0]
        return self.relu(output)


class DLA34(nn.Module):
    """DLA-34 backbone returning feature maps at strides 4, 8, and 16."""

    def __init__(self, num_classes=None) -> None:
        super().__init__()
        self.base = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.level0 = BasicBlock(16, 16)
        self.level1 = BasicBlock(16, 32, stride=2)
        self.level2 = Tree(1, BasicBlock, 32, 64, stride=2)
        self.level3 = Tree(1, BasicBlock, 64, 128, stride=2)
        self.level4 = Tree(2, BasicBlock, 128, 256, stride=2)
        # Kept for existing RCCF checkpoints. / 保留该命名以兼容已有 RCCF 权重。
        self.level5 = Tree(1, BasicBlock, 256, 512, stride=2)

    def forward(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        output = self.level0(self.base(inputs))
        stride4 = self.level1(output)
        stride8 = self.level2(stride4)
        stride16 = self.level3(stride8)
        return stride4, stride8, stride16


class RCCF(nn.Module):
    """Generate a dense grounding mask from an image and token embeddings.

    Parameter names match the final research implementation so existing RCCF
    checkpoints can be loaded directly.
    """

    def __init__(self, max_token_num: int | None = None) -> None:
        super().__init__()
        self.max_token_num = max_token_num
        self.norm = nn.LayerNorm(768)
        self.text_proj = nn.Linear(768, 512)
        self.b = nn.Parameter(torch.randn(1))
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU()
        self.bi_lstm = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
        )
        self.dla = DLA34()
        self.reduce1 = nn.Conv2d(32, 64, kernel_size=1)
        self.reduce2 = nn.Conv2d(64, 64, kernel_size=1)
        self.reduce3 = nn.Conv2d(128, 64, kernel_size=1)
        self.mlp1 = self._kernel_generator()
        self.mlp2 = self._kernel_generator()
        self.mlp3 = self._kernel_generator()

    @staticmethod
    def _kernel_generator() -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(512, 768),
            nn.ReLU(),
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Softmax(dim=-1),
        )

    def forward(
        self,
        images: torch.Tensor,
        caption_embeddings: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, sequence_length = caption_embeddings.shape[:2]
        positions = torch.arange(sequence_length, device=images.device).unsqueeze(0)
        mask = positions < token_lengths.long().unsqueeze(1)
        text_input = self.text_proj(caption_embeddings) * mask.unsqueeze(-1).float()
        _, (hidden, _) = self.bi_lstm(text_input)
        language_query = torch.cat([hidden[-2], hidden[-1]], dim=-1)

        feature1, feature2, feature3 = self.dla(images)
        target_size = feature1.shape[-2:]
        encoded_features = [
            F.interpolate(
                reducer(feature),
                size=target_size,
                mode="bilinear",
                align_corners=True,
            )
            for reducer, feature in zip(
                (self.reduce1, self.reduce2, self.reduce3),
                (feature1, feature2, feature3),
            )
        ]
        kernels = [
            generator(language_query).view(batch_size, 64, 1, 1)
            for generator in (self.mlp1, self.mlp2, self.mlp3)
        ]
        response = torch.stack(
            [
                (feature * kernel).sum(dim=1, keepdim=True)
                for feature, kernel in zip(encoded_features, kernels)
            ]
        ).mean(dim=0)
        response = F.interpolate(
            response,
            size=images.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        return response.squeeze(1)
