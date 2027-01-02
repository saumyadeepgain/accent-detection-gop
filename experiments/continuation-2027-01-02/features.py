"""CPU acoustic extraction with no model downloads. Source audio stays local."""

from functools import lru_cache

import numpy as np
from scipy.fft import dct, irfft, rfft
from scipy.signal import resample_poly

RATE = 16000


def original(audio, rate):
    """Byte-for-byte equivalent algorithm from the previous release."""
    wave = resample_poly(audio.mean(1), 8000, rate)
    frames = np.lib.stride_tricks.sliding_window_view(wave, 200)[::120]
    energy = frames.std(1)
    x = frames[energy > max(1e-6, 0.1 * np.percentile(energy, 90))]
    x = np.diff(x, axis=1)
    spec = np.abs(rfft(x * np.hanning(x.shape[-1]), n=256, axis=1)) ** 2
    bands = np.array_split(spec[:, 1:], 32, axis=1)
    cep = dct(np.log(np.stack([b.mean(1) for b in bands], 1) + 1e-8), norm="ortho")[:, :20]
    delta = np.diff(cep, axis=0)
    return np.concatenate(
        [
            cep.mean(0),
            cep.std(0),
            np.percentile(cep, [10, 50, 90], axis=0).ravel(),
            delta.std(0),
            np.abs(delta).mean(0),
        ]
    )


@lru_cache(maxsize=4)
def melbank(rate, nfft, n=48):
    def mel(x):
        return 2595 * np.log10(1 + x / 700)

    def hz(x):
        return 700 * (10 ** (x / 2595) - 1)

    cut = hz(np.linspace(mel(80), mel(min(7600, rate / 2)), n + 2))
    bins = np.arange(nfft // 2 + 1) * rate / nfft
    bank = np.maximum(
        0,
        np.minimum(
            (bins[:, None] - cut[:-2]) / (cut[1:-1] - cut[:-2]),
            (cut[2:] - bins[:, None]) / (cut[2:] - cut[1:-1]),
        ),
    )
    return bank / np.maximum(1e-9, bank.sum(0))


def stats(x, percentiles=(10, 50, 90)):
    if x.ndim == 1:
        x = x[:, None]
    return np.concatenate([x.mean(0), x.std(0), np.percentile(x, percentiles, axis=0).ravel()])


def describe(audio, rate):
    """Global and utterance-section features; no cross-record fitting."""
    mono = audio.mean(1)
    if len(mono) < rate * 0.5 or not np.isfinite(mono).all():
        raise ValueError("invalid recording")
    x = resample_poly(mono, RATE, rate).astype(np.float32)
    if x.std() < 1e-5:
        raise ValueError("silent recording")
    # amplitude normalization reduces recording-gain effects; no pitch shifting.
    x = x / np.maximum(np.max(np.abs(x)), 1e-8)
    f = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    raw_energy = np.sqrt(np.mean(f * f, axis=1))
    mask = raw_energy > max(1e-5, np.percentile(raw_energy, 90) * 0.1)
    if int(mask.sum()) < 15:
        raise ValueError("too few usable frames")
    f2 = f[:, 1:] - 0.97 * f[:, :-1]
    spec = (np.abs(rfft(f2 * np.hanning(f2.shape[-1]), n=512, axis=1)) ** 2).astype(np.float64)
    lm = np.log(np.maximum(spec @ melbank(RATE, 512), 1e-8))
    mfcc = dct(lm, type=2, norm="ortho", axis=1)[:, 1:21]
    cep = mfcc[mask]
    # Deltas from contiguous time frames rather than concatenating across silent boundaries.
    d1 = np.gradient(mfcc, axis=0)[mask]
    d2 = np.gradient(np.gradient(mfcc, axis=0), axis=0)[mask]
    mf = np.concatenate([stats(cep), stats(d1, (25, 75)), stats(d2, (25, 75))])
    mels = stats(lm[mask], (25, 75))
    # Local features for standardized paragraph: order retained through equal voiced-time sections.
    temporal = np.concatenate([stats(seg, (50,)) for seg in np.array_split(cep, 6)])
    # Spectral shape and pitch autocorrelation; clipping/rhythm stats are monitoring features,
    # not reliable personal measurements.
    norm = spec / np.maximum(spec.sum(1, keepdims=True), 1e-12)
    freqs = np.arange(spec.shape[1]) * RATE / 512
    centroid = (norm * freqs).sum(1)
    spread = np.sqrt((norm * (freqs - centroid[:, None]) ** 2).sum(1))
    roll = freqs[np.argmax(np.cumsum(norm, axis=1) >= 0.85, axis=1)]
    zcr = np.mean(f[:, :-1] * f[:, 1:] < 0, axis=1)
    ent = -(norm * np.log(norm + 1e-12)).sum(1)
    pitchframes = np.lib.stride_tricks.sliding_window_view(x, 640)[::320]
    p = pitchframes - pitchframes.mean(1, keepdims=True)
    ac = irfft(np.abs(rfft(p, n=2048, axis=1)) ** 2, n=2048, axis=1)
    ac = ac / np.maximum(ac[:, [0]], 1e-12)
    lo, hi = 40, 267
    lag = np.argmax(ac[:, lo:hi], axis=1) + lo
    conf = ac[np.arange(len(ac)), lag]
    voiced = (conf > 0.35) & (pitchframes.std(1) > 0.025 * np.percentile(raw_energy, 90))
    log_pitch = np.log(RATE / lag[voiced])
    pitchstats = stats(log_pitch) if len(log_pitch) > 2 else np.zeros(5)
    prosody = np.concatenate(
        [
            stats(np.log(raw_energy[mask] + 1e-6)),
            stats(
                np.stack(
                    [
                        centroid[mask] / RATE,
                        spread[mask] / RATE,
                        roll[mask] / RATE,
                        zcr[mask],
                        ent[mask],
                    ],
                    axis=1,
                )
            ),
            pitchstats,
            np.array(
                [
                    len(x) / RATE,
                    mask.mean(),
                    voiced.mean(),
                    np.mean(np.diff(mask.astype(float)) != 0),
                ]
            ),
        ]
    )
    vals = {
        "legacy": original(audio, rate),
        "mfcc": mf,
        "mel": mels,
        "temporal": temporal,
        "prosody": prosody,
    }
    for k, v in vals.items():
        if not np.isfinite(v).all():
            raise ValueError(k + " nonfinite")
    return vals
