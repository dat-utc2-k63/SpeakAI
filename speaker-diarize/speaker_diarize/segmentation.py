"""Voice activity detection and speech window extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NOISE_FLOOR_DB = -42.0

SAMPLE_RATE = 16000


@dataclass
class SpeechWindow:
    audio: np.ndarray
    start_sample: int
    end_sample: int

    @property
    def start_sec(self) -> float:
        return self.start_sample / SAMPLE_RATE

    @property
    def end_sec(self) -> float:
        return self.end_sample / SAMPLE_RATE


class RmsVad:
    """VAD based on RMS noise floor."""

    def __init__(self, threshold_db: float = NOISE_FLOOR_DB) -> None:
        self.threshold_lin = 10.0 ** (threshold_db / 20.0)

    def is_speech(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE, min_ratio: float = 0.3) -> bool:
        if len(audio) == 0:
            return False
        frame_len = int(sample_rate * 0.05)
        if len(audio) < frame_len:
            rms = np.sqrt(np.mean(audio ** 2) + 1e-12)
            return bool(rms > self.threshold_lin)
            
        n_frames = len(audio) // frame_len
        trimmed = audio[: n_frames * frame_len]
        frames = trimmed.reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        speech_frames = np.sum(rms > self.threshold_lin)
        return (speech_frames / n_frames) >= min_ratio

    def get_timestamps(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        frame_sec: float = 0.05,
    ) -> list[dict[str, int]]:
        """Return contiguous speech islands as [{'start': sample, 'end': sample}, ...] from frame RMS."""
        total = int(len(audio))
        if total == 0:
            return []
        frame_len = max(1, int(sample_rate * frame_sec))
        if total < frame_len:
            rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
            return [{"start": 0, "end": total}] if rms > self.threshold_lin else []
        n_frames = total // frame_len
        frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        mask = rms > self.threshold_lin
        out: list[dict[str, int]] = []
        start_f: int | None = None
        for i, active in enumerate(mask):
            if active and start_f is None:
                start_f = i
            elif not active and start_f is not None:
                out.append({"start": start_f * frame_len, "end": i * frame_len})
                start_f = None
        if start_f is not None:
            out.append({"start": start_f * frame_len, "end": n_frames * frame_len})
        return out


class SlidingWindowBuffer:
    """Accumulate speech chunks and emit fixed sliding windows."""

    def __init__(
        self,
        window_sec: float = 1.5,
        step_sec: float = 0.5,
        min_speech_sec: float = 0.5,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.window_samples = int(window_sec * sample_rate)
        self.step_samples = int(step_sec * sample_rate)
        self.min_speech_samples = int(min_speech_sec * sample_rate)

    def iter_windows(self, audio: np.ndarray) -> list[SpeechWindow]:
        """Generate sliding windows over a full waveform."""
        windows: list[SpeechWindow] = []
        offset = 0
        while offset + self.window_samples <= len(audio):
            chunk = audio[offset : offset + self.window_samples]
            windows.append(
                SpeechWindow(
                    audio=chunk.copy(),
                    start_sample=offset,
                    end_sample=offset + self.window_samples,
                )
            )
            offset += self.step_samples
        return [w for w in windows if len(w.audio) >= self.min_speech_samples]
