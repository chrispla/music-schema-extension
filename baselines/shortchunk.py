"""Pinned plain ShortChunkCNN adapted for masked scalar regression.

The tensor path is a minimal vendoring of ``ShortChunkCNN`` and ``Conv_2d``
from minzwon/sota-music-tagging-models.  The source revision and file hashes
are recorded in ``baselines/notices/PROVENANCE.json``.  The
upstream MIT notice is preserved beside that record.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

MODEL_ID = "minzwon_short_chunk_cnn_random"
SAMPLE_RATE = 16_000
INPUT_SAMPLES = 59_049
N_FFT = 512
HOP_LENGTH = 256
WIN_LENGTH = 512
N_MELS = 128


class ShortChunkError(ValueError):
    """Raised when a ShortChunkCNN input or schema is invalid."""


class Conv2dBlock(nn.Module):
    """Upstream Conv_2d: padded 3x3 convolution, BN, ReLU, max pool."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(input_channels, output_channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(output_channels)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(value))))


@dataclass(frozen=True)
class ShortChunkFeatures:
    """Stable feature surface for later schema extension."""

    pooled_encoder: torch.Tensor
    regression_trunk: torch.Tensor


class ShortChunkEncoder(nn.Module):
    """Plain, non-residual seven-block ShortChunkCNN encoder."""

    def __init__(self, channels: int = 128) -> None:
        super().__init__()
        if channels != 128:
            raise ShortChunkError("the pinned architecture requires 128 base channels")
        # The transforms are kept as ordinary modules and created once.  All
        # parameters below are explicit torchaudio 2.5 defaults from upstream.
        import torchaudio

        self.spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            win_length=WIN_LENGTH,
            hop_length=HOP_LENGTH,
            f_min=0.0,
            f_max=8000.0,
            pad=0,
            n_mels=N_MELS,
            window_fn=torch.hann_window,
            power=2.0,
            normalized=False,
            center=True,
            pad_mode="reflect",
            norm=None,
            mel_scale="htk",
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=None)
        self.spec_bn = nn.BatchNorm2d(1)
        widths = (1, 128, 128, 256, 256, 256, 256, 512)
        self.layers = nn.ModuleList(
            Conv2dBlock(widths[index], widths[index + 1]) for index in range(7)
        )

    @property
    def output_dim(self) -> int:
        return 512

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim != 2 or waveform.shape[1] != INPUT_SAMPLES:
            raise ShortChunkError(f"waveform must have shape [batch, {INPUT_SAMPLES}]")
        if not torch.is_floating_point(waveform) or not torch.isfinite(waveform).all():
            raise ShortChunkError("waveform must be finite floating point")
        # Upstream audio preprocessing is retained in FP32 even when callers
        # enable BF16 autocast for the convolutional encoder and dense head.
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            value = self.to_db(self.spectrogram(waveform.float())).unsqueeze(1)
            value = self.spec_bn(value)
        for layer in self.layers:
            value = layer(value)
        if value.shape[2] != 1:
            raise ShortChunkError("pinned frontend did not collapse the mel axis")
        value = value.squeeze(2)
        return value.amax(dim=-1)


class _ShortChunkRegressor(nn.Module):
    """Shared implementation for explicitly sized schema regressors."""

    def __init__(self, base_attributes: tuple[str, ...], outputs: int) -> None:
        super().__init__()
        if len(base_attributes) != outputs or len(set(base_attributes)) != outputs:
            raise ShortChunkError(
                f"base schema must contain {outputs} unique ordered attributes"
            )
        self.base_attributes = base_attributes
        self.encoder = ShortChunkEncoder()
        self.dense1 = nn.Linear(512, 512)
        self.bn = nn.BatchNorm1d(512)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.dense2 = nn.Linear(512, outputs)

    def forward_features(self, waveform: torch.Tensor) -> ShortChunkFeatures:
        pooled = self.encoder(waveform)
        trunk = self.dropout(self.relu(self.bn(self.dense1(pooled))))
        return ShortChunkFeatures(pooled, trunk)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.dense2(self.forward_features(waveform).regression_trunk)


class ShortChunkSchemaRegressor(_ShortChunkRegressor):
    """The strict 51-output final-scenario model used by completed runs."""

    def __init__(self, base_attributes: tuple[str, ...]) -> None:
        super().__init__(base_attributes, 51)


class ShortChunkEmulationRegressor(_ShortChunkRegressor):
    """Explicit 38-output model for deeper-adaptation emulation bases."""

    def __init__(self, base_attributes: tuple[str, ...]) -> None:
        super().__init__(base_attributes, 38)


class ShortChunkAll58Regressor(_ShortChunkRegressor):
    """Explicit 58-output model for the fully supervised all-attribute reference.

    Same encoder/trunk/dropout as the 51- and 38-output classes; only the
    final linear layer's output width differs. Used only by the all-58
    diagnostic reference, never by the schema-extension scenarios.
    """

    def __init__(self, base_attributes: tuple[str, ...]) -> None:
        super().__init__(base_attributes, 58)
