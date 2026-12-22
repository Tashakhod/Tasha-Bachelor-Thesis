"""Frequency-aware feature fusion for TransUNet.

Adapted from the TPAMI 2024 FreqFusion implementation; see UPSTREAM.json.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import numpy as np

try:
    from mmcv.ops.carafe import normal_init, xavier_init, carafe
except ImportError:

    def xavier_init(
        module: nn.Module,
        gain: float = 1,
        bias: float = 0,
        distribution: str = "normal",
    ) -> None:
        assert distribution in ["uniform", "normal"]
        if hasattr(module, "weight") and module.weight is not None:
            if distribution == "uniform":
                nn.init.xavier_uniform_(module.weight, gain=gain)
            else:
                nn.init.xavier_normal_(module.weight, gain=gain)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias, bias)

    def carafe(x, normed_mask, kernel_size, group=1, up=1):
        batch_size, channels, height, width = x.shape
        _, _mask_channels, output_height, output_width = normed_mask.shape

        assert output_height == up * height
        assert output_width == up * width
        padding = kernel_size // 2

        padded_features = F.pad(x, pad=[padding] * 4, mode="reflect")

        patch_features = F.unfold(
            padded_features, kernel_size=(kernel_size, kernel_size), stride=1, padding=0
        )

        patch_features = patch_features.reshape(
            batch_size, channels * kernel_size * kernel_size, height, width
        )
        patch_features = F.interpolate(patch_features, scale_factor=up, mode="nearest")

        patch_features = patch_features.reshape(
            batch_size, channels, kernel_size * kernel_size, output_height, output_width
        )
        normed_mask = normed_mask.reshape(
            batch_size, 1, kernel_size * kernel_size, output_height, output_width
        )
        weighted_features = patch_features * normed_mask

        weighted_features = weighted_features.sum(dim=2).reshape(
            batch_size, channels, output_height, output_width
        )

        return weighted_features

    def normal_init(module, mean=0, std=1, bias=0):
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.normal_(module.weight, mean, std)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias, bias)


def constant_init(module, val, bias=0):
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def hamming_window_2d(height, width):
    """Return the outer product of two one-dimensional Hamming windows."""

    hamming_x = np.hamming(height)
    hamming_y = np.hamming(width)

    hamming_2d = np.outer(hamming_x, hamming_y)
    return hamming_2d


class FreqFusion(nn.Module):
    def __init__(
        self,
        hr_channels,
        lr_channels,
        scale_factor=1,
        lowpass_kernel=5,
        highpass_kernel=3,
        up_group=1,
        encoder_kernel=3,
        encoder_dilation=1,
        compressed_channels=64,
        feature_resample_group=4,
    ):
        super().__init__()
        self.scale_factor = scale_factor
        self.lowpass_kernel = lowpass_kernel
        self.highpass_kernel = highpass_kernel
        self.up_group = up_group
        self.encoder_kernel = encoder_kernel
        self.encoder_dilation = encoder_dilation
        self.compressed_channels = compressed_channels
        self.hr_channel_compressor = nn.Conv2d(hr_channels, self.compressed_channels, 1)
        self.lr_channel_compressor = nn.Conv2d(lr_channels, self.compressed_channels, 1)
        self.content_encoder = nn.Conv2d(
            self.compressed_channels,
            lowpass_kernel**2 * self.up_group * self.scale_factor * self.scale_factor,
            self.encoder_kernel,
            padding=int((self.encoder_kernel - 1) * self.encoder_dilation / 2),
            dilation=self.encoder_dilation,
            groups=1,
        )

        self.dysampler = LocalSimGuidedSampler(
            in_channels=compressed_channels,
            groups=feature_resample_group,
            kernel_size=encoder_kernel,
        )
        self.content_encoder2 = nn.Conv2d(
            self.compressed_channels,
            highpass_kernel**2 * self.up_group * self.scale_factor * self.scale_factor,
            self.encoder_kernel,
            padding=int((self.encoder_kernel - 1) * self.encoder_dilation / 2),
            dilation=self.encoder_dilation,
            groups=1,
        )
        self.register_buffer(
            "hamming_lowpass",
            torch.FloatTensor(hamming_window_2d(lowpass_kernel, lowpass_kernel))[
                None,
                None,
            ],
        )
        self.register_buffer(
            "hamming_highpass",
            torch.FloatTensor(hamming_window_2d(highpass_kernel, highpass_kernel))[
                None,
                None,
            ],
        )
        self.init_weights()

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                xavier_init(module, distribution="uniform")
        normal_init(self.content_encoder, std=0.001)
        normal_init(self.content_encoder2, std=0.001)

    def kernel_normalizer(self, mask, kernel, hamming=1):
        batch_size, mask_channels, height, width = mask.size()
        kernel_groups = int(mask_channels / float(kernel**2))

        mask = mask.view(batch_size, kernel_groups, -1, height, width)
        mask = F.softmax(mask, dim=2, dtype=mask.dtype)
        mask = mask.view(batch_size, kernel_groups, kernel, kernel, height, width)
        # Arrange each spatial location as a kernel before Hamming normalization.
        mask = mask.permute(0, 1, 4, 5, 2, 3).view(batch_size, -1, kernel, kernel)

        mask = mask * hamming
        mask /= mask.sum(dim=(-1, -2), keepdims=True)

        mask = mask.view(batch_size, kernel_groups, height, width, -1)
        mask = (
            mask.permute(0, 1, 4, 2, 3).view(batch_size, -1, height, width).contiguous()
        )
        return mask

    def forward(self, hr_feat, lr_feat, use_checkpoint=False):
        if use_checkpoint:
            return checkpoint(self._forward, hr_feat, lr_feat)
        else:
            return self._forward(hr_feat, lr_feat)

    def _forward(self, hr_feat, lr_feat):
        compressed_hr = self.hr_channel_compressor(hr_feat)
        compressed_lr = self.lr_channel_compressor(lr_feat)
        highpass_logits_hr = self.content_encoder2(compressed_hr)
        initial_highpass_mask = self.kernel_normalizer(
            highpass_logits_hr, self.highpass_kernel, hamming=self.hamming_highpass
        )
        # High-frequency enhancement: x + x - lowpass(x).
        compressed_hr = (
            compressed_hr
            + compressed_hr
            - carafe(
                compressed_hr,
                initial_highpass_mask,
                self.highpass_kernel,
                self.up_group,
                1,
            )
        )

        lowpass_logits_hr = self.content_encoder(compressed_hr)
        initial_lowpass_mask = self.kernel_normalizer(
            lowpass_logits_hr, self.lowpass_kernel, hamming=self.hamming_lowpass
        )

        lowpass_logits_lr = self.content_encoder(compressed_lr)
        upsampled_lowpass_logits = F.interpolate(
            carafe(
                lowpass_logits_lr,
                initial_lowpass_mask,
                self.lowpass_kernel,
                self.up_group,
                2,
            ),
            size=compressed_hr.shape[-2:],
            mode="nearest",
        )
        lowpass_mask = lowpass_logits_hr + upsampled_lowpass_logits

        initial_lowpass_mask = self.kernel_normalizer(
            lowpass_mask, self.lowpass_kernel, hamming=self.hamming_lowpass
        )
        upsampled_highpass_logits = F.interpolate(
            carafe(
                self.content_encoder2(compressed_lr),
                initial_lowpass_mask,
                self.lowpass_kernel,
                self.up_group,
                2,
            ),
            size=compressed_hr.shape[-2:],
            mode="nearest",
        )
        highpass_mask = highpass_logits_hr + upsampled_highpass_logits

        lowpass_mask = self.kernel_normalizer(
            lowpass_mask, self.lowpass_kernel, hamming=self.hamming_lowpass
        )
        lr_feat = carafe(lr_feat, lowpass_mask, self.lowpass_kernel, self.up_group, 2)
        highpass_mask = self.kernel_normalizer(
            highpass_mask, self.highpass_kernel, hamming=self.hamming_highpass
        )
        high_frequency_features = hr_feat - carafe(
            hr_feat, highpass_mask, self.highpass_kernel, self.up_group, 1
        )
        hr_feat = high_frequency_features + hr_feat
        lr_feat = self.dysampler(
            hr_x=compressed_hr, lr_x=compressed_lr, feat2sample=lr_feat
        )
        return lowpass_mask, hr_feat, lr_feat


class LocalSimGuidedSampler(nn.Module):
    """Predict offsets from normalized features and local cosine similarities."""

    def __init__(self, in_channels, groups=4, kernel_size=1, local_window=3):
        super().__init__()
        self.scale = 2
        self.groups = groups
        self.local_window = local_window
        assert in_channels >= groups and in_channels % groups == 0

        out_channels = 2 * groups * self.scale**2
        self.offset = nn.Conv2d(
            in_channels + local_window**2 - 1,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        normal_init(self.offset, std=0.001)
        self.direct_scale = nn.Conv2d(
            in_channels + local_window**2 - 1,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        constant_init(self.direct_scale, val=0.0)

        out_channels = 2 * groups
        self.hr_offset = nn.Conv2d(
            in_channels + local_window**2 - 1,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        normal_init(self.hr_offset, std=0.001)
        self.hr_direct_scale = nn.Conv2d(
            in_channels + local_window**2 - 1,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        constant_init(self.hr_direct_scale, val=0.0)
        self.norm_hr = nn.GroupNorm(in_channels // 8, in_channels)
        self.norm_lr = nn.GroupNorm(in_channels // 8, in_channels)
        self.register_buffer("init_pos", self._init_pos())

    def _init_pos(self):
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        return (
            torch.stack(torch.meshgrid([h, h]))
            .transpose(1, 2)
            .repeat(1, self.groups, 1)
            .reshape(1, -1, 1, 1)
        )

    def sample(self, x, offset):
        scale = self.scale
        batch_size, _, height, width = offset.shape
        offset = offset.view(batch_size, 2, -1, height, width)
        row_centers = torch.arange(height) + 0.5
        column_centers = torch.arange(width) + 0.5
        coordinates = (
            torch.stack(torch.meshgrid([column_centers, row_centers]))
            .transpose(1, 2)
            .unsqueeze(1)
            .unsqueeze(0)
            .type(x.dtype)
            .to(x.device)
        )
        normalizer = torch.tensor([width, height], dtype=x.dtype, device=x.device).view(
            1, 2, 1, 1, 1
        )
        coordinates = 2 * (coordinates + offset) / normalizer - 1
        # Shuffle low-resolution offset groups into the high-resolution sampling grid.
        coordinates = (
            F.pixel_shuffle(coordinates.view(batch_size, -1, height, width), scale)
            .view(batch_size, 2, -1, scale * height, scale * width)
            .permute(0, 2, 3, 4, 1)
            .contiguous()
            .flatten(0, 1)
        )
        return F.grid_sample(
            x.reshape(batch_size * self.groups, -1, x.size(-2), x.size(-1)),
            coordinates,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        ).view(batch_size, -1, scale * height, scale * width)

    def forward(self, hr_x, lr_x, feat2sample):
        hr_x = self.norm_hr(hr_x)
        lr_x = self.norm_lr(lr_x)

        high_features = torch.cat(
            [hr_x, compute_similarity(hr_x, self.local_window, dilation=2)], dim=1
        )
        low_features = torch.cat(
            [lr_x, compute_similarity(lr_x, self.local_window, dilation=2)], dim=1
        )
        offset = self.compute_offsets(high_features, low_features)
        return self.sample(feat2sample, offset)

    def compute_offsets(self, high_features, low_features):
        offset = (
            self.offset(low_features)
            + F.pixel_unshuffle(self.hr_offset(high_features), self.scale)
        ) * (
            self.direct_scale(low_features)
            + F.pixel_unshuffle(self.hr_direct_scale(high_features), self.scale)
        ).sigmoid() + self.init_pos
        return offset


def compute_similarity(input_tensor, k=3, dilation=1):
    """Compare each pixel with its noncentral k-by-k neighbors."""
    batch_size, channels, height, width = input_tensor.shape

    neighborhoods = F.unfold(
        input_tensor, k, padding=(k // 2) * dilation, dilation=dilation
    )

    neighborhoods = neighborhoods.reshape(batch_size, channels, k**2, height, width)

    similarity = F.cosine_similarity(
        neighborhoods[:, :, k * k // 2 : k * k // 2 + 1], neighborhoods[:, :, :], dim=1
    )

    # Exclude the center pixel from its own neighborhood similarities.
    similarity = torch.cat(
        (similarity[:, : k * k // 2], similarity[:, k * k // 2 + 1 :]), dim=1
    )

    similarity = similarity.view(batch_size, k * k - 1, height, width)
    return similarity
