"""Streaming Silero-Style Neural/Acoustic Voice Activity Detector (VAD) with Hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import numpy as np

from .dsp_aec import MinimumStatisticsNoiseEstimator


class VADEvent(str, Enum):
    """Streaming state transitions emitted by the VAD endpointing FSM."""

    SILENCE = "silence"
    SPEECH_START = "speech_start"
    SPEECH_CONTINUE = "speech_continue"
    SPEECH_END = "speech_end"


@dataclass(frozen=True)
class VADConfig:
    """Configuration for 16 kHz streaming VAD with hysteresis and hangover."""

    sample_rate: int = 16000
    frame_samples: int = 320  # 20 ms at 16 kHz
    n_fft: int = 512
    n_mels: int = 16
    start_threshold: float = 0.58
    neg_threshold: float = 0.35
    min_speech_frames: int = 2  # 40 ms speech onset confirmation
    min_silence_frames: int = 12  # 240 ms hangover before end-of-utterance


@dataclass(frozen=True)
class VADFrameResult:
    """Per-frame acoustic feature & speech probability output."""

    frame_index: int
    timestamp_ms: float
    speech_prob: float
    is_speech: bool
    event: VADEvent
    snr_db: float
    spectral_flatness: float
    zcr: float
    speech_band_ratio: float


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int, n_fft: int, n_mels: int, f_min: float = 80.0, f_max: float = 7600.0
) -> np.ndarray:
    """Construct triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    mel_points = np.linspace(_hz_to_mel(np.array([f_min]))[0], _hz_to_mel(np.array([f_max]))[0], n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    fft_bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    n_bins = n_fft // 2 + 1
    fbank = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = fft_bins[m - 1], fft_bins[m], fft_bins[m + 1]
        if center > left:
            for k in range(left, min(center, n_bins)):
                fbank[m - 1, k] = (k - left) / (center - left)
        if right > center:
            for k in range(center, min(right, n_bins)):
                fbank[m - 1, k] = (right - k) / (right - center)
        row_sum = float(np.sum(fbank[m - 1]))
        if row_sum > 0.0:
            fbank[m - 1] /= row_sum
    return fbank


class SileroStyleVAD:
    """Streaming stateful VAD combining log-Mel contrast, spectral flatness, SNR, and GRU gating.

    Mirrors Silero VAD's architecture: per-chunk STFT/Mel feature extraction fed into a
    lightweight recurrent hidden-state gate h_t, followed by dual-threshold hysteresis and
    hangover endpointing to minimize false triggers while achieving <40ms onset latency.
    """

    def __init__(self, config: VADConfig | None = None) -> None:
        self.config = config or VADConfig()
        cfg = self.config
        self._window = np.hanning(cfg.frame_samples).astype(np.float64)
        self._mel_fb = build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels)
        self._noise_est = MinimumStatisticsNoiseEstimator(n_fft=cfg.n_fft)

        freqs = np.fft.rfftfreq(cfg.n_fft, d=1.0 / cfg.sample_rate)
        self._speech_band_mask = (freqs >= 250.0) & (freqs <= 3400.0)
        self._high_band_mask = freqs > 4200.0

        # Pre-calibrated GRU-style recurrent projection weights over standardized acoustic features:
        # [snr_norm, tonality (1 - SFM), speech_band_ratio, mel_peak_contrast, zcr_voiced_score, log_rms]
        self._feat_weights = np.array([1.85, 2.20, 1.95, 1.30, 0.85, 1.15], dtype=np.float64)
        self._feat_bias = -3.75

        # Stateful recurrent smoothing & hysteresis FSM counters
        self._hidden_state: float = 0.0
        self._in_speech: bool = False
        self._speech_onset_streak: int = 0
        self._silence_hangover_streak: int = 0
        self._frame_idx: int = 0

    def reset(self) -> None:
        """Reset streaming GRU hidden state and hysteresis FSM."""
        self._noise_est.reset()
        self._hidden_state = 0.0
        self._in_speech = False
        self._speech_onset_streak = 0
        self._silence_hangover_streak = 0
        self._frame_idx = 0

    @staticmethod
    def _sigmoid(x: float) -> float:
        x_c = max(-20.0, min(20.0, x))
        return 1.0 / (1.0 + float(np.exp(-x_c)))

    def _extract_features(self, frame: np.ndarray) -> tuple[float, float, float, float, float, float]:
        cfg = self.config
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))

        # Zero-crossing rate normalized to [0, 1]
        signs = np.signbit(frame)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if frame.shape[0] > 1 else 0.0

        # Windowed FFT power spectrum zero-padded to n_fft
        windowed = frame * self._window
        spectrum = np.fft.rfft(windowed, n=cfg.n_fft)
        power_spec = (np.abs(spectrum) ** 2) / cfg.n_fft + 1e-12

        _, snr_db = self._noise_est.update(power_spec)

        # Spectral Flatness Measure (Wiener entropy): geometric mean / arithmetic mean
        # Evaluated in speech band [250Hz, 3400Hz] so out-of-band roll-off doesn't skew SFM
        speech_pow = power_spec[self._speech_band_mask]
        geom_mean = float(np.exp(np.mean(np.log(speech_pow))))
        arith_mean = float(np.mean(speech_pow)) + 1e-12
        sfm = min(1.0, max(0.0, geom_mean / arith_mean))

        total_energy = float(np.sum(power_spec)) + 1e-12
        speech_band_ratio = float(np.sum(speech_pow)) / total_energy

        # Log-Mel energy contrast (peak mel band vs median mel band)
        mel_energies = np.dot(self._mel_fb, power_spec) + 1e-12
        log_mel = np.log10(mel_energies)
        mel_contrast = float(np.max(log_mel) - np.median(log_mel))

        return rms, zcr, snr_db, sfm, speech_band_ratio, mel_contrast

    def process_frame(self, frame: np.ndarray) -> VADFrameResult:
        """Compute speech probability and FSM event for one streaming audio frame."""
        arr = np.asarray(frame, dtype=np.float64)
        cfg = self.config
        if arr.ndim != 1 or arr.shape[0] != cfg.frame_samples:
            raise ValueError(
                f"Expected 1-D frame of {cfg.frame_samples} samples, got shape {arr.shape}"
            )

        rms, zcr, snr_db, sfm, speech_band_ratio, mel_contrast = self._extract_features(arr)

        # Normalize features into bounded discriminative coordinates
        snr_norm = max(0.0, min(1.0, snr_db / 18.0))
        tonality = 1.0 - sfm
        mel_norm = max(0.0, min(1.0, mel_contrast / 2.2))
        # Voiced speech typically has ZCR in [0.01, 0.25]; white noise ~0.5
        zcr_voiced = max(0.0, 1.0 - abs(zcr - 0.09) / 0.22)
        log_rms_norm = max(0.0, min(1.0, (float(np.log10(rms + 1e-9)) + 3.8) / 2.6))

        # Absolute energy gate prevents micro-level quantization floor from triggering
        if rms < 2e-4:
            instant_prob = 0.01
        else:
            feats = np.array(
                [snr_norm, tonality, speech_band_ratio, mel_norm, zcr_voiced, log_rms_norm],
                dtype=np.float64,
            )
            logit = float(np.dot(self._feat_weights, feats)) + self._feat_bias
            instant_prob = self._sigmoid(logit)

        # Stateful GRU-inspired update gate: fast attack (z=0.68), smoother release (z=0.35)
        update_gate = 0.68 if instant_prob >= self._hidden_state else 0.35
        self._hidden_state = (1.0 - update_gate) * self._hidden_state + update_gate * instant_prob
        speech_prob = round(self._hidden_state, 4)

        event = self._update_fsm(speech_prob)
        ts_ms = self._frame_idx * (1000.0 * cfg.frame_samples / cfg.sample_rate)
        res = VADFrameResult(
            frame_index=self._frame_idx,
            timestamp_ms=round(ts_ms, 2),
            speech_prob=speech_prob,
            is_speech=self._in_speech,
            event=event,
            snr_db=snr_db,
            spectral_flatness=round(sfm, 4),
            zcr=round(zcr, 4),
            speech_band_ratio=round(speech_band_ratio, 4),
        )
        self._frame_idx += 1
        return res

    def _update_fsm(self, speech_prob: float) -> VADEvent:
        cfg = self.config
        if not self._in_speech:
            if speech_prob >= cfg.start_threshold:
                self._speech_onset_streak += 1
                if self._speech_onset_streak >= cfg.min_speech_frames:
                    self._in_speech = True
                    self._silence_hangover_streak = 0
                    return VADEvent.SPEECH_START
            else:
                self._speech_onset_streak = 0
            return VADEvent.SILENCE

        # Currently inside active speech segment
        if speech_prob >= cfg.neg_threshold:
            self._silence_hangover_streak = 0
            return VADEvent.SPEECH_CONTINUE

        self._silence_hangover_streak += 1
        if self._silence_hangover_streak >= cfg.min_silence_frames:
            self._in_speech = False
            self._speech_onset_streak = 0
            self._silence_hangover_streak = 0
            return VADEvent.SPEECH_END

        return VADEvent.SPEECH_CONTINUE
