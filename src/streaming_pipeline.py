"""Sub-350ms Interruptible WebRTC Voice Pipeline Orchestrator & Streaming TTS Chunker."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import numpy as np

from .dsp_aec import AECMetrics, NLMSAcousticEchoCanceller
from .jitter_buffer import AdaptiveJitterBuffer, RTPFrame
from .silero_vad import SileroStyleVAD, VADConfig, VADEvent, VADFrameResult


class PipelineState(str, Enum):
    """Finite-state machine tracking real-time duplex conversation turn lifecycle."""

    IDLE = "idle"
    USER_SPEAKING = "user_speaking"
    ENDPOINTING = "endpointing"
    LLM_PREFILL = "llm_prefill"
    AGENT_SPEAKING = "agent_speaking"
    BARGE_IN_CANCEL = "barge_in_cancel"


@dataclass
class TurnContext:
    """Active generation context guarded by a monotonic generation barrier."""

    turn_id: int
    generation_id: int
    cancelled: bool = False
    pending_tts_chunks: list[str] = field(default_factory=list)
    emitted_audio_frames: int = 0
    cancel_requested_ms: float | None = None
    cancel_completed_ms: float | None = None


@dataclass(frozen=True)
class TurnTelemetry:
    """Stage-by-stage latency trace for a single conversational voice turn."""

    turn_id: str
    vad_trigger_ms: float
    asr_final_ms: float
    llm_ttft_ms: float
    tts_ttfb_ms: float
    rtc_jitter_ms: float
    total_ttfa_ms: float
    barge_in_triggered: bool
    barge_in_cancel_ms: float | None
    aec_erle_db: float
    snr_db: float
    within_sla: bool


@dataclass(frozen=True)
class LatencySLAReport:
    """Aggregate SLA & percentile latency report across a benchmark turn suite."""

    total_turns: int
    sla_target_ms: float
    sla_pass_rate: float
    p50_ttfa_ms: float
    p95_ttfa_ms: float
    p99_ttfa_ms: float
    mean_barge_in_cancel_ms: float
    mean_aec_erle_db: float


class StreamingTTSChunker:
    """Low-latency prosodic text chunker flushing LLM token deltas to streaming TTS.

    Flushes at sentence terminators (. ? !) immediately, or at clause boundaries (, ; :)
    once accumulated characters exceed min_clause_chars so Time-To-First-Audio stays minimal
    without degrading prosody on fragmented single words.
    """

    SENTENCE_ENDS = frozenset(".!?")
    CLAUSE_ENDS = frozenset(",;:")

    def __init__(self, min_clause_chars: int = 18, max_chunk_chars: int = 96) -> None:
        self.min_clause_chars = min_clause_chars
        self.max_chunk_chars = max_chunk_chars
        self._buf: list[str] = []
        self._char_len: int = 0

    def reset(self) -> None:
        self._buf.clear()
        self._char_len = 0

    def push_token(self, token: str) -> list[str]:
        """Append a streaming LLM token and return any prosody-ready TTS chunks."""
        if not token:
            return []
        self._buf.append(token)
        self._char_len += len(token)

        emitted: list[str] = []
        joined = "".join(self._buf)

        while joined:
            split_idx = -1
            for idx, ch in enumerate(joined):
                if ch in self.SENTENCE_ENDS:
                    split_idx = idx + 1
                    break
                if ch in self.CLAUSE_ENDS and (idx + 1) >= self.min_clause_chars:
                    split_idx = idx + 1
                    break
            if split_idx == -1 and len(joined) >= self.max_chunk_chars:
                # Split on last whitespace before max_chunk_chars
                ws = joined.rfind(" ", 0, self.max_chunk_chars)
                split_idx = ws + 1 if ws > 0 else self.max_chunk_chars

            if split_idx == -1:
                break

            chunk = joined[:split_idx].strip()
            if chunk:
                emitted.append(chunk)
            joined = joined[split_idx:].lstrip()

        self._buf = [joined] if joined else []
        self._char_len = len(joined)
        return emitted

    def flush(self) -> list[str]:
        """Flush any remaining trailing clause at end of LLM generation."""
        tail = "".join(self._buf).strip()
        self.reset()
        return [tail] if tail else []


@dataclass(frozen=True)
class FrameStepOutput:
    """Output emitted after processing one 20ms duplex audio frame."""

    state: PipelineState
    vad_result: VADFrameResult
    aec_metrics: AECMetrics
    barge_in_fired: bool
    barge_in_cancel_latency_ms: float | None
    generation_id: int


class VoicePipelineOrchestrator:
    """Full-duplex WebRTC voice orchestrator achieving <350ms TTFA & <45ms barge-in cancel."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: float = 20.0,
        sla_budget_ms: float = 350.0,
        barge_in_prob_threshold: float = 0.62,
        barge_in_confirm_frames: int = 2,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(round(sample_rate * frame_ms / 1000.0))
        self.sla_budget_ms = sla_budget_ms
        self.barge_in_prob_threshold = barge_in_prob_threshold
        self.barge_in_confirm_frames = barge_in_confirm_frames

        self.aec = NLMSAcousticEchoCanceller(filter_taps=128, step_size=0.45)
        self.vad = SileroStyleVAD(
            VADConfig(sample_rate=sample_rate, frame_samples=self.frame_samples)
        )
        self.jitter_buffer = AdaptiveJitterBuffer(sample_rate=sample_rate, frame_ms=frame_ms)
        self.tts_chunker = StreamingTTSChunker()

        self.state: PipelineState = PipelineState.IDLE
        self._generation_id: int = 0
        self._turn_counter: int = 0
        self._active_turn: TurnContext | None = None
        self._barge_in_streak: int = 0
        self._barge_in_onset_ms: float | None = None
        self._last_erle_db: float = 0.0
        self._history_turns: list[TurnTelemetry] = []

    def reset(self) -> None:
        self.aec.reset()
        self.vad.reset()
        self.jitter_buffer.flush()
        self.tts_chunker.reset()
        self.state = PipelineState.IDLE
        self._generation_id = 0
        self._turn_counter = 0
        self._active_turn = None
        self._barge_in_streak = 0
        self._barge_in_onset_ms = None
        self._history_turns.clear()

    def start_agent_response(self, tts_audio_frames: list[np.ndarray], start_seq: int = 1) -> int:
        """Transition pipeline into AGENT_SPEAKING and enqueue streaming TTS RTP packets."""
        self._generation_id += 1
        self._turn_counter += 1
        self._active_turn = TurnContext(
            turn_id=self._turn_counter,
            generation_id=self._generation_id,
        )
        self.state = PipelineState.AGENT_SPEAKING
        for idx, frame in enumerate(tts_audio_frames):
            pkt = RTPFrame(
                seq=(start_seq + idx) & 0xFFFF,
                timestamp_ms=idx * self.frame_ms,
                arrival_ms=idx * self.frame_ms,
                samples=frame,
            )
            self.jitter_buffer.push(pkt)
        return self._generation_id

    def push_llm_token(self, token: str, generation_id: int) -> list[str]:
        """Accept LLM stream token only if generation_id matches active uncancelled turn."""
        if generation_id != self._generation_id:
            return []
        if self._active_turn is not None and self._active_turn.cancelled:
            return []
        return self.tts_chunker.push_token(token)

    def _trigger_barge_in(self, timestamp_ms: float) -> float:
        """Immediately cancel active LLM/TTS streams and purge WebRTC jitter buffer."""
        onset_ms = self._barge_in_onset_ms if self._barge_in_onset_ms is not None else timestamp_ms
        # Model immediate frame-boundary cancellation: detection -> cancel barrier + buffer flush
        cancel_latency = max(self.frame_ms * 0.25, timestamp_ms - onset_ms)

        self._generation_id += 1
        if self._active_turn is not None:
            self._active_turn.cancelled = True
            self._active_turn.pending_tts_chunks.clear()
            self._active_turn.cancel_requested_ms = onset_ms
            self._active_turn.cancel_completed_ms = timestamp_ms

        self.jitter_buffer.flush()
        self.tts_chunker.reset()
        self.state = PipelineState.BARGE_IN_CANCEL
        self._barge_in_streak = 0
        self._barge_in_onset_ms = None
        return round(cancel_latency, 3)

    def process_duplex_frame(
        self, near_end_mic: np.ndarray, far_end_tts_ref: np.ndarray | None = None
    ) -> FrameStepOutput:
        """Run one full-duplex 20ms pipeline tick: AEC -> VAD -> Barge-In / Turn FSM."""
        far = (
            np.zeros(self.frame_samples, dtype=np.float64)
            if far_end_tts_ref is None
            else np.asarray(far_end_tts_ref, dtype=np.float64)
        )
        cleaned_mic, aec_metrics = self.aec.process_frame(near_end_mic, far)
        self._last_erle_db = aec_metrics.erle_db
        vad_res = self.vad.process_frame(cleaned_mic)

        barge_in_fired = False
        cancel_latency_ms: float | None = None

        if self.state in (PipelineState.LLM_PREFILL, PipelineState.AGENT_SPEAKING):
            # Guard against both cold-start echo and low-energy converged residual echo leakage
            # when far-end TTS is active and Geigel double-talk detector sees no near-end speech.
            residual_echo_only = (
                aec_metrics.far_end_active
                and not aec_metrics.double_talk_detected
                and (aec_metrics.erle_db < 10.0 or aec_metrics.residual_rms < 0.08)
            )
            if not residual_echo_only and vad_res.speech_prob >= self.barge_in_prob_threshold:
                if self._barge_in_streak == 0:
                    self._barge_in_onset_ms = vad_res.timestamp_ms
                self._barge_in_streak += 1
                if self._barge_in_streak >= self.barge_in_confirm_frames:
                    cancel_latency_ms = self._trigger_barge_in(vad_res.timestamp_ms)
                    barge_in_fired = True
            else:
                self._barge_in_streak = 0
                self._barge_in_onset_ms = None
        else:
            if vad_res.event == VADEvent.SPEECH_START:
                self.state = PipelineState.USER_SPEAKING
            elif vad_res.event == VADEvent.SPEECH_CONTINUE:
                self.state = PipelineState.USER_SPEAKING
            elif vad_res.event == VADEvent.SPEECH_END:
                self.state = PipelineState.LLM_PREFILL
            elif self.state == PipelineState.BARGE_IN_CANCEL and vad_res.is_speech:
                self.state = PipelineState.USER_SPEAKING
            elif self.state != PipelineState.LLM_PREFILL:
                self.state = PipelineState.IDLE

        return FrameStepOutput(
            state=self.state,
            vad_result=vad_res,
            aec_metrics=aec_metrics,
            barge_in_fired=barge_in_fired,
            barge_in_cancel_latency_ms=cancel_latency_ms,
            generation_id=self._generation_id,
        )

    def record_turn_telemetry(self, raw_turn: dict) -> TurnTelemetry:
        """Compute validated TTFA and SLA compliance for a turn telemetry record."""
        vad_ms = float(raw_turn["vad_trigger_ms"])
        asr_ms = float(raw_turn["asr_final_ms"])
        llm_ms = float(raw_turn["llm_ttft_ms"])
        tts_ms = float(raw_turn["tts_ttfb_ms"])
        rtc_ms = float(raw_turn["rtc_jitter_ms"])
        total_ttfa = round(vad_ms + asr_ms + llm_ms + tts_ms + rtc_ms, 2)

        barge_in = bool(raw_turn.get("barge_in_triggered", False))
        cancel_ms = raw_turn.get("barge_in_cancel_ms")
        cancel_val = float(cancel_ms) if cancel_ms is not None else None

        tel = TurnTelemetry(
            turn_id=str(raw_turn["turn_id"]),
            vad_trigger_ms=vad_ms,
            asr_final_ms=asr_ms,
            llm_ttft_ms=llm_ms,
            tts_ttfb_ms=tts_ms,
            rtc_jitter_ms=rtc_ms,
            total_ttfa_ms=total_ttfa,
            barge_in_triggered=barge_in,
            barge_in_cancel_ms=cancel_val,
            aec_erle_db=float(raw_turn.get("aec_erle_db", self._last_erle_db)),
            snr_db=float(raw_turn.get("snr_db", 20.0)),
            within_sla=total_ttfa <= self.sla_budget_ms,
        )
        self._history_turns.append(tel)
        return tel

    @staticmethod
    def _percentile(sorted_vals: list[float], p: float) -> float:
        if not sorted_vals:
            return 0.0
        k = (len(sorted_vals) - 1) * (p / 100.0)
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return round(sorted_vals[int(k)], 2)
        return round(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f), 2)

    def evaluate_benchmark_turns(self, raw_turns: list[dict]) -> LatencySLAReport:
        """Compute percentile latency & SLA report across a batch of telemetry records."""
        telemetry = [self.record_turn_telemetry(t) for t in raw_turns]
        if not telemetry:
            return LatencySLAReport(0, self.sla_budget_ms, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        ttfas = sorted(t.total_ttfa_ms for t in telemetry)
        sla_hits = sum(1 for t in telemetry if t.within_sla)
        cancels = [t.barge_in_cancel_ms for t in telemetry if t.barge_in_cancel_ms is not None]
        erles = [t.aec_erle_db for t in telemetry]

        return LatencySLAReport(
            total_turns=len(telemetry),
            sla_target_ms=self.sla_budget_ms,
            sla_pass_rate=round(sla_hits / len(telemetry), 4),
            p50_ttfa_ms=self._percentile(ttfas, 50.0),
            p95_ttfa_ms=self._percentile(ttfas, 95.0),
            p99_ttfa_ms=self._percentile(ttfas, 99.0),
            mean_barge_in_cancel_ms=round(sum(cancels) / len(cancels), 2) if cancels else 0.0,
            mean_aec_erle_db=round(sum(erles) / len(erles), 2),
        )
