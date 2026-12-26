"""Convert model audio to Discord PCM without loading another CUDA runtime."""

import math

import numpy as np
from scipy.signal import resample_poly


def stereo48k(mono: np.ndarray, sample_rate: int, *, fade_out=True) -> bytes:
    mono = np.asarray(mono, dtype=np.float32).reshape(-1)
    if not np.isfinite(mono).all():
        raise ValueError("Non-finite TTS audio")
    if sample_rate != 48000:
        divisor = math.gcd(sample_rate, 48000)
        mono = resample_poly(mono, 48000 // divisor, sample_rate // divisor)
    fade = min(len(mono), 1440)
    if fade_out and fade:
        mono = mono.copy()
        mono[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    pcm = (mono * 32767).clip(-32768, 32767).astype("<i2")
    return np.repeat(pcm[:, None], 2, axis=1).tobytes()


class Stereo48kStream:
    """Keep resampling phase and filter context across chunks of one utterance."""

    def __init__(self):
        self._rate = None
        self._pending = np.empty(0, dtype=np.float32)
        self._skip = 0

    def push(self, mono: np.ndarray, sample_rate: int) -> bytes:
        if sample_rate <= 0 or self._rate not in (None, sample_rate):
            raise ValueError("Invalid or changing TTS sample rate")
        self._rate = sample_rate
        mono = np.asarray(mono, dtype=np.float32).reshape(-1)
        self._pending = np.concatenate((self._pending, mono))

        # Shift by whole 20 ms Discord frames (or a multiple for odd rates).
        # Retain two frames for right filter context and the final 30 ms fade.
        block = sample_rate // math.gcd(sample_rate, 50)
        stop = (len(self._pending) // block - 2) * block
        if stop <= self._skip:
            return b""
        pcm = stereo48k(self._pending, sample_rate, fade_out=False)
        start_byte = self._skip * 48000 // sample_rate * 4
        stop_byte = stop * 48000 // sample_rate * 4
        # The already emitted frame is left context for resample_poly.
        self._pending = self._pending[stop - block:].copy()
        self._skip = block
        return pcm[start_byte:stop_byte]

    def finish(self) -> bytes:
        if not len(self._pending):
            return b""
        pcm = stereo48k(self._pending, self._rate)
        start_byte = self._skip * 48000 // self._rate * 4
        self._pending = np.empty(0, dtype=np.float32)
        self._skip = 0
        return pcm[start_byte:]
