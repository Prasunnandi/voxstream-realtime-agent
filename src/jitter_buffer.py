"""Adaptive NetEQ-Style WebRTC Playout Jitter Buffer with Autocorrelation PLC."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RTPFrame:
    """Inbound WebRTC/RTP PCM audio packet."""

    seq: int
    timestamp_ms: float
    arrival_ms: float
    samples: np.ndarray


@dataclass(frozen=True)
class JitterStats:
    """Telemetry snapshot of jitter buffer adaptation and packet loss concealment."""

    jitter_ewma_ms: float
    target_delay_ms: float
    buffered_frames: int
    packets_received: int
    packets_lost: int
    plc_frames_synthesized: int
    frames_flushed: int


class AdaptiveJitterBuffer:
    """RFC 3550 adaptive playout jitter buffer with pitch-lag PLC and instant barge-in flush."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: float = 20.0,
        min_delay_ms: float = 20.0,
        max_delay_ms: float = 140.0,
        initial_delay_ms: float = 40.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(round(sample_rate * frame_ms / 1000.0))
        self.min_delay_ms = min_delay_ms
        self.max_delay_ms = max_delay_ms

        self._target_delay_ms: float = initial_delay_ms
        self._jitter_ewma_ms: float = 0.0
        self._last_arrival_ms: float | None = None
        self._last_ts_ms: float | None = None

        self._buffer: dict[int, RTPFrame] = {}
        self._next_play_seq: int | None = None
        self._last_good_frame: np.ndarray = np.zeros(self.frame_samples, dtype=np.float64)
        self._consecutive_losses: int = 0

        self._packets_received = 0
        self._packets_lost = 0
        self._plc_frames = 0
        self._frames_flushed = 0

    @staticmethod
    def _seq_diff(a: int, b: int) -> int:
        """Signed 16-bit RTP sequence difference (a - b)."""
        diff = (a - b) & 0xFFFF
        if diff >= 0x8000:
            diff -= 0x10000
        return diff

    def push(self, frame: RTPFrame) -> None:
        """Insert incoming RTP frame and update RFC 3550 inter-arrival jitter EWMA."""
        seq = frame.seq & 0xFFFF
        if self._next_play_seq is None:
            self._next_play_seq = seq
        elif self._seq_diff(seq, self._next_play_seq) < 0:
            # Late packet arrived after its playout slot already passed
            return

        if self._last_arrival_ms is not None and self._last_ts_ms is not None:
            transit_diff = (frame.arrival_ms - self._last_arrival_ms) - (
                frame.timestamp_ms - self._last_ts_ms
            )
            # RFC 3550 Section 6.4.1: J(i) = J(i-1) + (|D(i-1,i)| - J(i-1)) / 16
            self._jitter_ewma_ms += (abs(transit_diff) - self._jitter_ewma_ms) / 16.0
            desired = 20.0 + 2.5 * self._jitter_ewma_ms
            self._target_delay_ms = max(self.min_delay_ms, min(self.max_delay_ms, desired))

        self._last_arrival_ms = frame.arrival_ms
        self._last_ts_ms = frame.timestamp_ms
        self._buffer[seq] = frame
        self._packets_received += 1

    def ready_for_playout(self) -> bool:
        """Return True once buffered depth meets adaptive target delay."""
        target_frames = max(1, int(np.ceil(self._target_delay_ms / self.frame_ms)))
        return len(self._buffer) >= target_frames

    def _synthesize_plc(self) -> np.ndarray:
        """Pitch-lag repetition PLC with exponential attenuation to mask packet loss."""
        self._consecutive_losses += 1
        self._plc_frames += 1
        prev = self._last_good_frame
        n = self.frame_samples
        if float(np.max(np.abs(prev))) < 1e-6:
            return np.zeros(n, dtype=np.float64)

        # Estimate fundamental pitch period in [40..160] samples (100Hz..400Hz @ 16kHz)
        min_lag, max_lag = 40, min(160, n - 1)
        best_lag = min_lag
        best_corr = -1.0
        for lag in range(min_lag, max_lag + 1):
            a = prev[lag:]
            b = prev[:-lag]
            denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
            corr = float(np.dot(a, b)) / denom
            if corr > best_corr:
                best_corr = corr
                best_lag = lag

        cycle = prev[-best_lag:]
        repeats = int(np.ceil(n / best_lag))
        tiled = np.tile(cycle, repeats)[:n]
        decay = 0.82 ** self._consecutive_losses
        concealed = tiled * decay
        # Keep unattenuated pitch cycle as phase-aligned base so consecutive losses decay as 0.82^k
        self._last_good_frame = tiled
        return concealed

    def pop_playout_frame(self) -> tuple[np.ndarray, bool]:
        """Retrieve next sequential audio frame, synthesizing PLC if packet is missing.

        Returns:
            Tuple of (PCM float64 frame samples, was_plc_concealed).
        """
        if self._next_play_seq is None:
            return np.zeros(self.frame_samples, dtype=np.float64), True

        seq = self._next_play_seq
        self._next_play_seq = (seq + 1) & 0xFFFF

        frame = self._buffer.pop(seq, None)
        if frame is not None:
            self._consecutive_losses = 0
            samples = np.asarray(frame.samples, dtype=np.float64)
            if samples.shape[0] != self.frame_samples:
                padded = np.zeros(self.frame_samples, dtype=np.float64)
                copy_n = min(self.frame_samples, samples.shape[0])
                padded[:copy_n] = samples[:copy_n]
                samples = padded
            self._last_good_frame = samples.copy()
            return samples, False

        self._packets_lost += 1
        return self._synthesize_plc(), True

    def flush(self) -> int:
        """Immediately purge all queued outbound/inbound frames on barge-in interruption."""
        count = len(self._buffer)
        self._buffer.clear()
        self._next_play_seq = None
        self._consecutive_losses = 0
        self._frames_flushed += count
        return count

    def stats(self) -> JitterStats:
        """Return current jitter buffer telemetry snapshot."""
        return JitterStats(
            jitter_ewma_ms=round(self._jitter_ewma_ms, 3),
            target_delay_ms=round(self._target_delay_ms, 3),
            buffered_frames=len(self._buffer),
            packets_received=self._packets_received,
            packets_lost=self._packets_lost,
            plc_frames_synthesized=self._plc_frames,
            frames_flushed=self._frames_flushed,
        )
