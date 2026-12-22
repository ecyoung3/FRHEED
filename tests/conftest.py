"""Deterministic synthetic RHEED generators and shared pytest fixtures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest

from frheed.core.models import Frame

if TYPE_CHECKING:
    from collections.abc import Callable


def make_oscillation_signal(
    *,
    duration_s: float = 20.0,
    fps: float = 20.0,
    freq_hz: float = 0.73,
    offset: float = 100.0,
    bg_amp: float = 40.0,
    bg_tau_s: float = 8.0,
    osc_amp: float = 35.0,
    osc_tau_s: float = 12.0,
    phase_rad: float = 0.3,
    noise_std: float = 1.5,
    jitter_std_frac: float = 0.0,
    drop_fraction: float = 0.0,
    clip_max: float | None = None,
    seed: int = 42,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Generate a synthetic damped RHEED specular-intensity oscillation time series.

    Model:
        I(t) = offset + bg_amp * exp(-t / bg_tau_s)
               + osc_amp * exp(-t / osc_tau_s) * cos(2*pi*freq_hz*t + phase_rad) + noise
    """
    rng = np.random.default_rng(seed)
    n_total = max(16, round(duration_s * fps) + 1)
    dt = 1.0 / fps
    t = np.arange(n_total, dtype=np.float64) * dt

    if jitter_std_frac > 0.0:
        jitter = rng.normal(0.0, jitter_std_frac * dt, size=n_total)
        # Clamp per-sample jitter to guarantee strictly increasing timestamps
        jitter = np.clip(jitter, -0.4 * dt, 0.4 * dt)
        jitter[0] = 0.0
        t = t + jitter

    if drop_fraction > 0.0:
        keep = rng.random(n_total) >= drop_fraction
        keep[0] = True
        keep[-1] = True
        t = t[keep]

    t_rel = t - t[0]
    signal_clean = (
        offset
        + bg_amp * np.exp(-t_rel / bg_tau_s)
        + osc_amp * np.exp(-t_rel / osc_tau_s) * np.cos(2.0 * np.pi * freq_hz * t_rel + phase_rad)
    )
    if noise_std > 0.0:
        signal_out = signal_clean + rng.normal(0.0, noise_std, size=t.size)
    else:
        signal_out = signal_clean

    if clip_max is not None:
        signal_out = np.clip(signal_out, 0.0, clip_max)

    return t, signal_out.astype(np.float64)


def make_rheed_frame(
    *,
    height: int = 180,
    width: int = 320,
    bit_depth: int = 8,
    streak_spacing_px: float = 42.5,
    streak_sigma_px: float = 2.4,
    num_integer_orders: int = 2,
    center_x: float | None = None,
    streak_amp: float = 120.0,
    reconstruction_order: int | None = None,
    reconstruction_amp_ratio: float = 0.25,
    halo_amp: float = 25.0,
    shadow_y: int = 148,
    specular_x: float | None = None,
    specular_y: float = 70.0,
    specular_amp: float = 80.0,
    specular_sigma_px: float = 6.0,
    readout_noise_std: float = 1.5,
    add_poisson_noise: bool = True,
    timestamp_s: float = 0.0,
    frame_id: int = 0,
    seed: int = 123,
) -> Frame:
    """Generate a realistic non-square synthetic monochrome RHEED camera frame."""
    rng = np.random.default_rng(seed)
    cx = (0.5 * width) if center_x is None else center_x
    sx = cx if specular_x is None else specular_x

    xs = np.arange(width, dtype=np.float64)[np.newaxis, :]
    ys = np.arange(height, dtype=np.float64)[:, np.newaxis]

    # Smooth diffuse Gaussian halo centered on screen
    halo = halo_amp * np.exp(
        -0.5 * (((xs - cx) / (0.35 * width)) ** 2 + ((ys - 0.55 * shadow_y) / (0.45 * height)) ** 2)
    )

    # Vertical envelope for diffraction streaks (above shadow edge)
    vert_env = np.exp(-0.5 * ((ys - 0.52 * shadow_y) / (0.28 * shadow_y)) ** 2)

    img = np.full((height, width), 8.0, dtype=np.float64) + halo

    # Integer-order vertical Gaussian streaks at x_k = cx + k * streak_spacing_px
    for order in range(-num_integer_orders, num_integer_orders + 1):
        x_pos = cx + order * streak_spacing_px
        order_scale = 1.0 if order == 0 else max(0.55, 1.0 - 0.12 * abs(order))
        img += (
            (streak_amp * order_scale)
            * vert_env
            * np.exp(-0.5 * ((xs - x_pos) / streak_sigma_px) ** 2)
        )

    # Optional fractional reconstruction streaks (e.g., 1/2-order or 1/4-order)
    if reconstruction_order is not None and reconstruction_order >= 2:
        frac_step = streak_spacing_px / float(reconstruction_order)
        max_k = num_integer_orders * reconstruction_order
        for k in range(-max_k, max_k + 1):
            if k % reconstruction_order == 0:
                continue
            x_pos = cx + k * frac_step
            img += (
                (streak_amp * reconstruction_amp_ratio)
                * vert_env
                * np.exp(-0.5 * ((xs - x_pos) / (0.9 * streak_sigma_px)) ** 2)
            )

    # Specular reflection spot
    img += specular_amp * np.exp(
        -0.5 * (((xs - sx) / specular_sigma_px) ** 2 + ((ys - specular_y) / specular_sigma_px) ** 2)
    )

    # Sample shadow edge cutoff below shadow_y
    shadow_mask = 1.0 / (1.0 + np.exp((ys - float(shadow_y)) / 1.5))
    img = img * shadow_mask + 4.0 * (1.0 - shadow_mask)

    if add_poisson_noise:
        img = rng.poisson(np.maximum(img, 0.0)).astype(np.float64)
    if readout_noise_std > 0.0:
        img = img + rng.normal(0.0, readout_noise_std, size=(height, width))

    ceiling = float((1 << bit_depth) - 1)
    clipped = np.clip(np.rint(img), 0.0, ceiling)

    if bit_depth <= 8:
        data: npt.NDArray[np.uint8 | np.uint16] = clipped.astype(np.uint8)
        pixel_format = "Mono8"
    else:
        data = clipped.astype(np.uint16)
        pixel_format = f"Mono{bit_depth}"

    return Frame(
        data=data,
        timestamp_s=timestamp_s,
        frame_id=frame_id,
        bit_depth=bit_depth,
        pixel_format=pixel_format,
        source_id="synthetic",
    )


@pytest.fixture
def oscillation_factory() -> Callable[..., tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Return the synthetic RHEED oscillation time-series generator."""
    return make_oscillation_signal


@pytest.fixture
def rheed_frame_factory() -> Callable[..., Frame]:
    """Return the synthetic 2D RHEED frame generator."""
    return make_rheed_frame


@pytest.fixture
def rheed_frame_u8() -> Frame:
    """Deterministic 8-bit non-square synthetic RHEED frame."""
    return make_rheed_frame(height=180, width=320, bit_depth=8, seed=101)


@pytest.fixture
def rheed_frame_u16() -> Frame:
    """Deterministic 12-bit stored in uint16 non-square synthetic RHEED frame."""
    return make_rheed_frame(
        height=180,
        width=320,
        bit_depth=12,
        streak_amp=1800.0,
        specular_amp=1400.0,
        halo_amp=250.0,
        readout_noise_std=8.0,
        seed=202,
    )
