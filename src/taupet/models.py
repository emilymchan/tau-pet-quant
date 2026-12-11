"""Networks that map a harmonised PET volume to one value per DK region: a 3D ResNet-18, and the
3DINO ViT-L for fine-tuning from its pretrained weights.

Layer names follow MedicalNet's 3D ResNet (conv1, bn1, layer1-4), so its pretrained weights can be
loaded later. Unlike MedicalNet, layers 3 and 4 downsample normally (stride 2, no dilation):
MedicalNet keeps large feature maps for segmentation, which costs much GPU memory and isn't
needed to predict regional values.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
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


class ViTRegressor(nn.Module):
    """3DINO-ViT (ViT-L, 16-voxel patches; Xu et al. 2025) with one learned query per region.
    Needs the 3DINO code on the Python path (github.com/AICONSlab/3DINO; its CC BY-NC-ND licence
    allows use but not sharing changed versions, so it is not part of this repo) and its weights
    from huggingface.co/AICONSlab/3DINO-ViT.

    The positional embeddings were learnt for 112-voxel cubes (7 x 7 x 7 patches); 3DINO
    interpolates them to other box shapes (our 160 x 160 x 128 box: 10 x 10 x 8 patches).

    Readout: each region has a query vector that attends over the patch tokens (one
    cross-attention layer), so each region can draw on the patches it needs; a shared linear
    layer turns each region's result into its value. The queries are either learned freely, one
    per region (``descriptions=None``), or computed by a small network from each region's
    template-mask description (taupet.atlas), so the model can be asked about any region,
    including ones it was not trained on (``forward(x, descriptions)``).
    Input scaling: one fixed linear map for all scans, 0 -> -1 and input_scale -> 1, no clipping.
    input_scale is set from the training scans (training.run) and saved with the weights.
    (The first ViT run, vit3dino_cv, used a linear head on the class token + mean patch token and
    per-scan percentile scaling: commit ff54f84.)
    """

    def __init__(self, n_outputs: int, descriptions: torch.Tensor | None = None):
        super().__init__()
        from dinov2.layers.attention import MemEffAttention
        from dinov2.models.vision_transformer import vit_large_3d
        MemEffAttention.forward = _fused_attention  # 3DINO's fast path needs xformers
        # Settings of 3DINO's released model (configs/ssl3d_default_config.yaml, high-res crops)
        self.backbone = vit_large_3d(img_size=112, init_values=1e-5, ffn_layer="mlp", block_chunks=4,
                                     qkv_bias=True, proj_bias=True, ffn_bias=True)
        dim = self.backbone.embed_dim
        if descriptions is None:
            self.queries = nn.Parameter(torch.randn(n_outputs, dim) * 0.02)
        else:
            self.register_buffer("descriptions", descriptions.float())  # regions trained and predicted
            self.describe = nn.Sequential(nn.Linear(descriptions.shape[1], dim), nn.GELU(), nn.Linear(dim, dim))
        self.attend = nn.MultiheadAttention(dim, num_heads=16, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)
        self.register_buffer("input_scale", torch.tensor(1.0))
        self.frozen = False  # True: backbone not trained (run without gradients, faster)

    def load_pretrained(self, path: str) -> tuple[int, int]:
        """Load the 3DINO teacher weights into the backbone; every backbone tensor must be found.
        Returns (tensors loaded, tensors in this network)."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("teacher", state)
        state = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()}
        own = self.backbone.state_dict()
        missing = [k for k in own if k not in state or state[k].shape != own[k].shape]
        if missing:
            raise SystemExit(f"{len(missing)} backbone tensors missing or of another shape in "
                             f"{path}, e.g. {missing[:3]}")
        self.backbone.load_state_dict({k: state[k] for k in own})
        return len(own), len(self.state_dict())

    def forward(self, x: torch.Tensor, descriptions: torch.Tensor | None = None) -> torch.Tensor:
        """Values (batch, regions); with the template readout, for ``descriptions`` if given,
        otherwise for the stored regions."""
        x = x / self.input_scale * 2 - 1
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            tokens = self.backbone.forward_features(x)["x_norm_patchtokens"]
        if hasattr(self, "queries"):
            queries = self.queries
        else:
            queries = self.describe(self.descriptions if descriptions is None else descriptions.to(x.device))
        queries = queries.expand(len(x), -1, -1)
        attended, _ = self.attend(queries, tokens, tokens, need_weights=False)
        return self.head(self.norm(attended + queries))[..., 0]


def _fused_attention(self, x: torch.Tensor, attn_bias=None, return_attn: bool = False) -> torch.Tensor:
    """3DINO attention with PyTorch's fused kernel (same result as its plain version, less memory)."""
    b, n, c = x.shape
    q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
    x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
    return self.proj_drop(self.proj(x))
