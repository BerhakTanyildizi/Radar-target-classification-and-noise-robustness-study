"""Signal-processing helpers for the SAAB SIRS 1600 77 GHz FMCW radar dataset.

Every transform accepts one segment (5, 256) or a batch (N, 5, 256) of complex samples:
5 range cells around the target x 256 consecutive sweeps (slow time, ~15 ms).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# Radar parameters from the dataset README
C = 299_792_458.0              # speed of light [m/s]
FC = 77e9                      # carrier frequency [Hz]
BANDWIDTH = 160e6              # sweep bandwidth [Hz]
PRF = 17_000.0                 # sweeps per second [Hz]
N_CELLS, N_PULSES = 5, 256     # range cells x sweeps per segment
CENTER = 2                     # range cell that holds the target

WAVELENGTH = C / FC                      # ~3.89 mm
RANGE_RES = C / (2 * BANDWIDTH)          # ~0.94 m
DWELL = N_PULSES / PRF                   # ~15.1 ms
V_MAX = WAVELENGTH * PRF / 4             # ~16.5 m/s, largest unambiguous radial speed
V_RES = WAVELENGTH / (2 * DWELL)         # ~0.13 m/s per Doppler bin
VELOCITY_AXIS = (np.arange(N_PULSES) - N_PULSES // 2) * V_RES
TIME_AXIS_MS = np.arange(N_PULSES) / PRF * 1e3

CATEGORIES = ["Drone", "Bird", "Human", "CR"]
SPLITS = ("train", "val", "test")
EPS = 1e-10
_HANN = np.hanning(N_PULSES).astype(np.float32)


def to_category(label: str) -> str:
    """Map one of the 15 raw labels to a coarse target category."""
    if label.startswith("D"):
        return "Drone"
    if label.startswith("human"):
        return "Human"
    return "CR" if label == "CR" else "Bird"


def get_segments(raw: np.ndarray, meas_id: int) -> np.ndarray:
    """All segments of one recording as complex64 (N, 5, 256)."""
    return raw[meas_id, 1].T.reshape(-1, N_CELLS, N_PULSES).astype(np.complex64)


def to_db(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(power + EPS)


def normalize_rms(x: np.ndarray) -> np.ndarray:
    """Scale every segment to unit mean power (removes the range / RCS level)."""
    power = np.mean(np.abs(x) ** 2, axis=(-2, -1), keepdims=True)
    return x / np.sqrt(power + EPS)


def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add complex white Gaussian noise so that segment power / noise power = snr_db."""
    p_signal = np.mean(np.abs(x) ** 2, axis=(-2, -1), keepdims=True)
    sigma = np.sqrt(p_signal / 10 ** (snr_db / 10) / 2)
    noise = rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
    return (x + sigma * noise).astype(np.complex64)


def doppler_power(x: np.ndarray) -> np.ndarray:
    """Hann-windowed FFT over the sweeps -> linear power (..., 5, 256), zero speed in the middle."""
    spec = np.fft.fft(normalize_rms(x) * _HANN, axis=-1)
    return np.abs(np.fft.fftshift(spec, axes=-1)) ** 2


def align_to_peak(p: np.ndarray) -> np.ndarray:
    """Circularly shift each spectrum so that its strongest bin sits in the middle."""
    peak = np.argmax(p, axis=-1)[..., None]
    idx = (np.arange(N_PULSES) + peak - N_PULSES // 2) % N_PULSES
    return np.take_along_axis(p, idx, axis=-1)


def _target_spectrum(x: np.ndarray) -> np.ndarray:
    """Doppler power averaged over the three central range cells: (..., 256)."""
    return doppler_power(x)[..., CENTER - 1:CENTER + 2, :].mean(axis=-2)


# ----------------------------------------------------------------------------- model inputs
def iq_channels(x: np.ndarray) -> np.ndarray:
    """Real and imaginary parts of the 5 cells after RMS normalisation: (..., 10, 256)."""
    z = normalize_rms(x)
    return np.concatenate([z.real, z.imag], axis=-2).astype(np.float32)


def doppler_profile(x: np.ndarray) -> np.ndarray:
    """1D Doppler spectrum in dB: [absolute, peak-aligned] -> (..., 2, 256)."""
    p = _target_spectrum(x)
    return to_db(np.stack([p, align_to_peak(p)], axis=-2)).astype(np.float32)


def range_doppler(x: np.ndarray) -> np.ndarray:
    """Range-Doppler map in dB: (..., 5, 256)."""
    return to_db(doppler_power(x)).astype(np.float32)


def spectrogram(x: np.ndarray, win: int = 64, hop: int = 4, nfft: int = 64) -> np.ndarray:
    """Short-time Doppler spectrum (STFT) in dB over the 3 central cells: (..., nfft, frames)."""
    z = normalize_rms(x)[..., CENTER - 1:CENTER + 2, :]
    frames = sliding_window_view(z, win, axis=-1)[..., ::hop, :] * np.hanning(win).astype(np.float32)
    p = np.abs(np.fft.fftshift(np.fft.fft(frames, n=nfft, axis=-1), axes=-1)) ** 2
    return to_db(p.mean(axis=-3)).swapaxes(-1, -2).astype(np.float32)


FEATURE_NAMES = [
    "center_energy",     # share of energy in the target range cell
    "body_velocity",     # |radial speed| of the strongest Doppler bin [m/s]
    "spectral_entropy",  # spread of the Doppler spectrum (0 = one line, 1 = flat)
    "sideband_ratio",    # energy share outside +-3 bins of the body line
    "bandwidth_20db",    # Doppler width above (peak - 20 dB) [m/s]
    "far_sideband_db",   # median level further than 2.5 m/s from the body line [dB re peak]
    "flash_score",       # kurtosis of the signal left after removing the body line (~2 for noise)
    "crest_factor",      # peak / RMS of the centre-cell amplitude
]


def physical_features(x: np.ndarray) -> np.ndarray:
    """Eight interpretable features per segment: (..., 8)."""
    cell_energy = np.mean(np.abs(x) ** 2, axis=-1)
    center_energy = cell_energy[..., CENTER] / (cell_energy.sum(-1) + EPS)

    p = _target_spectrum(x)
    prob = p / p.sum(-1, keepdims=True)
    entropy = -(prob * np.log(prob + EPS)).sum(-1) / np.log(N_PULSES)
    body_velocity = np.abs(VELOCITY_AXIS[np.argmax(p, axis=-1)])

    mid = N_PULSES // 2
    aligned = align_to_peak(prob)
    sideband = 1 - aligned[..., mid - 3:mid + 4].sum(-1)
    rel_db = to_db(aligned / aligned[..., mid:mid + 1])
    bandwidth = (rel_db >= -20).sum(-1) * V_RES
    k = int(round(2.5 / V_RES))
    far_db = np.median(np.concatenate([rel_db[..., :mid - k], rel_db[..., mid + k + 1:]], -1), -1)

    # Remove the body line (+-1 m/s) and measure how impulsive the rest is (propeller flashes)
    z = normalize_rms(x)[..., CENTER, :]
    spec = np.fft.fft(z, axis=-1)
    dist = (np.arange(N_PULSES) - np.argmax(np.abs(spec), -1)[..., None]) % N_PULSES
    body = np.minimum(dist, N_PULSES - dist) <= round(1.0 / V_RES)
    resid = np.abs(np.fft.ifft(np.where(body, 0, spec), axis=-1)[..., 54:204]) ** 2
    flash = np.mean(resid ** 2, -1) / (np.mean(resid, -1) ** 2 + EPS)

    amp = np.abs(z)
    crest = amp.max(-1) / np.sqrt(np.mean(amp ** 2, -1) + EPS)
    feats = [center_energy, body_velocity, entropy, sideband, bandwidth, far_db, flash, crest]
    return np.stack(feats, axis=-1).astype(np.float32)


def peak_to_floor_db(x: np.ndarray) -> np.ndarray:
    """Rough per-segment SNR: Doppler peak over the median bin [dB]."""
    p = _target_spectrum(x)
    return to_db(p.max(-1) / np.median(p, -1)).astype(np.float32)


# ----------------------------------------------------------------------------- data handling
def apply_batched(fn, x: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    """Run fn over x in batches and concatenate the results."""
    return np.concatenate([fn(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])


def save_batched(path, fn, x: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    """Write fn(x) straight to an .npy file batch by batch (keeps RAM low); returns a memmap."""
    sample = fn(x[:1])
    out = np.lib.format.open_memmap(path, mode="w+", dtype=sample.dtype, shape=(len(x), *sample.shape[1:]))
    for i in range(0, len(x), batch_size):
        out[i:i + batch_size] = fn(x[i:i + batch_size])
    out.flush()
    return out


def recording_split(groups: pd.DataFrame, ratios=(0.70, 0.15, 0.15)) -> dict:
    """Assign whole recording groups to train / val / test, stratified by raw label.

    `groups` has one row per group: group_id, raw_label, n_segments.
    Labels with fewer than 3 groups go to train. Otherwise every split gets at least one group,
    and groups (largest first) go to the split that is furthest below its target size.
    """
    assignment = {}
    ordered = groups.sort_values(["n_segments", "group_id"], ascending=[False, True])
    for _, g in ordered.groupby("raw_label", sort=False):
        if len(g) < 3:
            assignment.update(dict.fromkeys(g["group_id"], "train"))
            continue
        target = np.asarray(ratios) * g["n_segments"].sum()
        filled, count = np.zeros(3), np.zeros(3, dtype=int)
        for i, (gid, n) in enumerate(zip(g["group_id"], g["n_segments"])):
            empty = np.flatnonzero(count == 0)
            k = empty[0] if len(empty) == len(g) - i else int(np.argmax((target - filled) / target))
            assignment[gid] = SPLITS[k]
            filled[k] += n
            count[k] += 1
    return assignment


def scan_windows(meta: pd.DataFrame, length: int = 8, max_gap_s: float = 0.15) -> np.ndarray:
    """Row indices (W, length) of non-overlapping runs of consecutive scans of one recording.

    `meta` must be sorted by recording and time, with index = row position in the arrays.
    """
    windows = []
    for _, g in meta.groupby("meas_id", sort=False):
        rows, t = g.index.to_numpy(), g["time_s"].to_numpy()
        for run in np.split(rows, np.flatnonzero(np.diff(t) > max_gap_s) + 1):
            n = len(run) // length * length
            windows.append(run[:n].reshape(-1, length))
    return np.concatenate(windows).astype(np.int64)
