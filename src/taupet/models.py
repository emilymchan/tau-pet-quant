"""3D ResNet-18 that maps a harmonised PET volume to one value per DK region.

Layer names follow MedicalNet's 3D ResNet (conv1, bn1, layer1-4), so its pretrained weights can be
loaded later. Unlike MedicalNet, layers 3 and 4 downsample normally (stride 2, no dilation):
MedicalNet keeps large feature maps for segmentation, which costs much GPU memory and isn't
needed to predict regional values.
"""

from __future__ import annotations

import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_channels != channels:  # match shape of the shortcut
            self.downsample = nn.Sequential(nn.Conv3d(in_channels, channels, 1, stride=stride, bias=False),
                                            nn.BatchNorm3d(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(out)) + shortcut)


class ResNet18Regressor(nn.Module):
    def __init__(self, n_outputs: int, channels: tuple[int, ...] = (64, 128, 256, 512)):
        super().__init__()
        self.conv1 = nn.Conv3d(1, channels[0], 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(channels[0])
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(3, stride=2, padding=1)
        layers, in_channels = [], channels[0]
        for i, width in enumerate(channels):
            stride = 1 if i == 0 else 2
            layers.append(nn.Sequential(BasicBlock(in_channels, width, stride), BasicBlock(width, width)))
            in_channels = width
        self.layer1, self.layer2, self.layer3, self.layer4 = layers
        self.head = nn.Linear(channels[-1], n_outputs)

    def load_pretrained(self, path: str) -> tuple[int, int]:
        """Copy every pretrained tensor whose name and shape match this network (e.g. MedicalNet;
        its segmentation head and our output layer don't match and are skipped). Loads with
        weights_only=True, which reads tensors and never runs code from the file.
        Returns (tensors loaded, tensors in this network)."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.get("state_dict", state).items()}
        own = self.state_dict()
        matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        self.load_state_dict(matched, strict=False)
        return len(matched), len(own)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.head(x.mean(dim=(2, 3, 4)))  # global average pooling
