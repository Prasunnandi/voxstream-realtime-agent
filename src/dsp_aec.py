"""DSP Acoustic Echo Cancellation (NLMS + Geigel DTD) and Minimum-Statistics Noise Estimation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AECMetrics:
    """Frame-level telemetry produced by the NLMS acoustic echo canceller."""

    erle_db: float
    double_talk_detected: bool
    far_end_active: bool
    residual_rms: float
    near_end_rms: float
    filter_norm: float


class NLMSAcousticEchoCanceller:
    """Normalized Least Mean Squares (NLMS) adaptive echo canceller with Geigel DTD.

    Models the acoustic coupling path h[n] between far-end TTS speaker playback x[n]
    and near-end microphone pickup d[n] = s[n] + (h * x)[n] + v[n].

    Weight update equation (when far-end is active and no double-talk is detected):
        e[n] = d[n] - w[n]^T x_vec[n]
        w[n+1] = w[n] + (mu / (||x_vec[n]||_2^2 + delta)) * e[n] * x_vec[n]
    """

    def __init__(
        self,
        filter_taps: int = 128,
        step_size: float = 0.45,
        regularization: float = 1e-4,
        geigel_threshold: float = 0.72,
        dtd_hangover_samples: int = 640,
        far_active_rms: float = 1e-3,
    ) -> None:
        if filter_taps <= 0:
            raise ValueError("filter_taps must be positive")
        if not (0.0 < step_size <= 2.0):
            raise ValueError("step_size mu must be in (0, 2] for NLMS stability")

        self.filter_taps = filter_taps
        self.step_size = step_size
        self.regularization = regularization
        self.geigel_threshold = geigel_threshold
        self.dtd_hangover_samples = dtd_hangover_samples
        self.far_active_rms = far_active_rms

        self.weights = np.zeros(filter_taps, dtype=np.float64)
        self._x_history = np.zeros(filter_taps, dtype=np.float64)
        self._dtd_hold_counter = 0

    def reset(self) -> None:
        """Reset adaptive filter taps and internal delay line."""
        self.weights.fill(0.0)
        self._x_history.fill(0.0)
        self._dtd_hold_counter = 0

    def process_frame(
        self, near_end_frame: np.ndarray, far_end_frame: np.ndarray
    ) -> tuple[np.ndarray, AECMetrics]:
        """Cancel far-end TTS echo from a single near-end microphone frame.

        Args:
            near_end_frame: 1-D float array of mic samples d[n] (range ~[-1, 1]).
            far_end_frame: 1-D float array of speaker reference samples x[n].

        Returns:
            Tuple of (echo-cancelled error signal e[n], AECMetrics).
        """
        near = np.asarray(near_end_frame, dtype=np.float64)
        far = np.asarray(far_end_frame, dtype=np.float64)
        if near.shape != far.shape or near.ndim != 1:
            raise ValueError("near_end_frame and far_end_frame must be 1-D arrays of equal shape")

        n_samples = near.shape[0]
        if n_samples == 0:
            return near.copy(), AECMetrics(0.0, False, False, 0.0, 0.0, 0.0)

        far_rms = float(np.sqrt(np.mean(far * far) + 1e-12))
        near_rms = float(np.sqrt(np.mean(near * near) + 1e-12))
        far_active = far_rms >= self.far_active_rms

        # Build contiguous delay buffer so sample i sees x[i], x[i-1], ..., x[i-L+1]
        x_buf = np.concatenate([self._x_history, far])
        L = self.filter_taps
        w = self.weights
        mu = self.step_size
        reg = self.regularization
        gamma = self.geigel_threshold

        error = np.empty(n_samples, dtype=np.float64)
        dtd_samples = 0

        for i in range(n_samples):
            # Reversed slice of length L: x_vec[0] is current sample x[n], x_vec[L-1] is x[n-L+1]
            x_vec = x_buf[L + i : i : -1]
            y_hat = float(np.dot(w, x_vec))
            e_n = near[i] - y_hat
            error[i] = e_n

            max_x = float(np.max(np.abs(x_vec)))
            # Geigel Double-Talk Detector: protects filter weights during user barge-in
            is_dtd_instant = far_active and (max_x > 1e-4) and (abs(near[i]) > gamma * max_x)
            if is_dtd_instant:
                self._dtd_hold_counter = self.dtd_hangover_samples
            elif self._dtd_hold_counter > 0:
                self._dtd_hold_counter -= 1

            dtd_active = self._dtd_hold_counter > 0
            if dtd_active:
                dtd_samples += 1

            if far_active and not dtd_active:
                norm_sq = float(np.dot(x_vec, x_vec)) + reg
                w += (mu / norm_sq) * e_n * x_vec

        # Update tail history for next frame
        if n_samples >= L:
            self._x_history[:] = far[-L:]
        else:
            self._x_history[:-n_samples] = self._x_history[n_samples:]
            self._x_history[-n_samples:] = far

        # Soft-clip residual output to valid normalized audio bounds
        np.clip(error, -1.0, 1.0, out=error)

        err_power = float(np.sum(error * error)) + 1e-12
        near_power = float(np.sum(near * near)) + 1e-12
        erle_db = 10.0 * float(np.log10(near_power / err_power))
        res_rms = float(np.sqrt(err_power / n_samples))

        metrics = AECMetrics(
            erle_db=round(erle_db, 3),
            double_talk_detected=dtd_samples > (n_samples // 4),
            far_end_active=far_active,
            residual_rms=round(res_rms, 6),
            near_end_rms=round(near_rms, 6),
            filter_norm=round(float(np.linalg.norm(w)), 5),
        )
        return error, metrics


class MinimumStatisticsNoiseEstimator:
    """Martin (2001) inspired Minimum-Statistics spectral noise floor tracker.

    Tracks smoothed subband power P_t(k) via first-order exponential recursion
    and estimates background noise PSD over a sliding frame window so the VAD
    maintains accurate SNR estimates under non-stationary room noise.
    """

    def __init__(
        self,
        n_fft: int = 512,
        alpha_smooth: float = 0.82,
        window_frames: int = 40,
        bias_compensation: float = 1.45,
    ) -> None:
        self.n_fft = n_fft
        self.n_bins = n_fft // 2 + 1
        self.alpha_smooth = alpha_smooth
        self.window_frames = window_frames
        self.bias_compensation = bias_compensation

        self._smoothed_psd: np.ndarray | None = None
        self._history: deque[np.ndarray] = deque(maxlen=window_frames)
        self._noise_psd = np.full(self.n_bins, 1e-8, dtype=np.float64)

    def reset(self) -> None:
        """Clear tracked PSD history."""
        self._smoothed_psd = None
        self._history.clear()
        self._noise_psd.fill(1e-8)

    def update(self, power_spectrum: np.ndarray) -> tuple[np.ndarray, float]:
        """Update noise PSD estimate with current frame's power spectrum.

        Args:
            power_spectrum: 1-D array of length n_fft // 2 + 1.

        Returns:
            Tuple of (estimated noise PSD array, broadband SNR in dB).
        """
        psd = np.asarray(power_spectrum, dtype=np.float64)
        if psd.shape[0] != self.n_bins:
            raise ValueError(f"Expected {self.n_bins} frequency bins, got {psd.shape[0]}")

        if self._smoothed_psd is None:
            self._smoothed_psd = psd.copy()
        else:
            self._smoothed_psd = (
                self.alpha_smooth * self._smoothed_psd + (1.0 - self.alpha_smooth) * psd
            )

        self._history.append(self._smoothed_psd.copy())
        min_psd = np.min(np.stack(self._history, axis=0), axis=0)
        self._noise_psd = np.maximum(min_psd * self.bias_compensation, 1e-10)

        sig_energy = float(np.sum(psd)) + 1e-12
        noise_energy = float(np.sum(self._noise_psd)) + 1e-12
        snr_db = 10.0 * float(np.log10(max(sig_energy / noise_energy, 1e-6)))
        return self._noise_psd.copy(), round(snr_db, 3)
