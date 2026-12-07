"""FastAPI WebRTC Signaling, Pipeline Simulation & Latency Telemetry Service."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np

from .streaming_pipeline import VoicePipelineOrchestrator

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "voice_turns_benchmark.json"

app = FastAPI(
    title="VoxStream Realtime Agent API",
    description="Sub-350ms Interruptible WebRTC Voice AI Pipeline Control & Telemetry API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_orchestrator = VoicePipelineOrchestrator()


class WebRTCOfferRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    sdp: str = Field(..., min_length=10)
    sample_rate: int = Field(default=16000, ge=8000, le=48000)


class SimulateFrameBatchRequest(BaseModel):
    n_echo_frames: int = Field(default=25, ge=5, le=200)
    barge_in_frame: int = Field(default=15, ge=2, le=190)
    echo_gain: float = Field(default=0.38, gt=0.0, lt=0.9)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "sla_budget_ms": _orchestrator.sla_budget_ms,
        "state": _orchestrator.state.value,
    }


@app.post("/v1/webrtc/offer")
def handle_webrtc_offer(req: WebRTCOfferRequest) -> dict[str, Any]:
    if "v=0" not in req.sdp:
        raise HTTPException(status_code=400, detail="Invalid SDP payload: missing v=0 header")
    answer_sdp = (
        "v=0\r\no=- 4611731400430051336 2 IN IP4 127.0.0.1\r\n"
        "s=VoxStream-Agent\r\nt=0 0\r\n"
        "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"
        f"a=rtpmap:111 opus/{req.sample_rate}/2\r\n"
        "a=fmtp:111 minptime=20;useinbandfec=1\r\n"
    )
    return {
        "session_id": req.session_id,
        "type": "answer",
        "sdp": answer_sdp,
        "ice_policy": "all",
        "frame_ms": _orchestrator.frame_ms,
    }


@app.get("/v1/metrics/benchmark")
def get_benchmark_metrics() -> dict[str, Any]:
    if not DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark telemetry fixture missing")
    raw_turns = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    orch = VoicePipelineOrchestrator()
    report = orch.evaluate_benchmark_turns(raw_turns)
    return {"report": asdict(report), "sample_turns": raw_turns[:5]}


@app.post("/v1/simulate/barge-in")
def simulate_barge_in(req: SimulateFrameBatchRequest) -> dict[str, Any]:
    orch = VoicePipelineOrchestrator()
    n = orch.frame_samples
    sr = orch.sample_rate
    rng = np.random.default_rng(42)

    # Generate TTS far-end speech frames (harmonic formant signal)
    tts_frames = []
    for f_idx in range(req.n_echo_frames):
        t = (f_idx * n + np.arange(n)) / sr
        sig = 0.35 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 660 * t)
        tts_frames.append(sig)

    gen_id = orch.start_agent_response(tts_frames)
    barge_in_ms: float | None = None
    erles: list[float] = []

    for f_idx in range(req.n_echo_frames):
        far = tts_frames[f_idx]
        # Simulated 4-sample delayed room echo + tiny ambient noise
        delayed_far = np.roll(far, 4)
        delayed_far[:4] = 0.0
        mic = req.echo_gain * delayed_far + rng.normal(0.0, 0.002, size=n)

        if f_idx >= req.barge_in_frame:
            t = (f_idx * n + np.arange(n)) / sr
            user_speech = 0.65 * (
                np.sin(2 * np.pi * 165 * t)
                + 0.45 * np.sin(2 * np.pi * 495 * t)
                + 0.20 * np.sin(2 * np.pi * 1100 * t)
            )
            mic = mic + user_speech

        step = orch.process_duplex_frame(mic, far)
        erles.append(step.aec_metrics.erle_db)
        if step.barge_in_fired and barge_in_ms is None:
            barge_in_ms = step.barge_in_cancel_latency_ms

    return {
        "initial_generation_id": gen_id,
        "final_generation_id": orch._generation_id,
        "final_state": orch.state.value,
        "barge_in_triggered": barge_in_ms is not None,
        "barge_in_cancel_latency_ms": barge_in_ms,
        "pre_barge_in_mean_erle_db": round(
            sum(erles[4:req.barge_in_frame]) / max(1, req.barge_in_frame - 4), 2
        ),
    }
