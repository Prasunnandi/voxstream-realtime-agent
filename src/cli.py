"""Command-line benchmark evaluator and full-duplex barge-in probe for VoxStream."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any
import numpy as np

from .streaming_pipeline import VoicePipelineOrchestrator

DEFAULT_BENCHMARK_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "voice_turns_benchmark.json"
)


def run_benchmark(benchmark_path: Path) -> dict[str, Any]:
    """Evaluate a turn-telemetry JSON file against the 350 ms TTFA SLA."""
    raw_turns = json.loads(benchmark_path.read_text(encoding="utf-8"))
    orch = VoicePipelineOrchestrator()
    report = orch.evaluate_benchmark_turns(raw_turns)
    return asdict(report)


def run_barge_in_probe(
    n_echo_frames: int = 30,
    barge_in_frame: int = 15,
    echo_gain: float = 0.38,
) -> dict[str, Any]:
    """Run an end-to-end synthetic 16 kHz duplex frame probe verifying AEC + VAD + barge-in."""
    orch = VoicePipelineOrchestrator()
    n = orch.frame_samples
    sr = orch.sample_rate
    rng = np.random.default_rng(42)

    tts_frames: list[np.ndarray] = []
    for f_idx in range(n_echo_frames):
        t = (f_idx * n + np.arange(n)) / sr
        sig = 0.35 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 660.0 * t)
        tts_frames.append(sig)

    initial_gen = orch.start_agent_response(tts_frames)
    # Feed streaming LLM tokens into prosodic chunker under active generation_id
    emitted_chunks: list[str] = []
    for tok in ("Sure, ", "here is ", "your real-time ", "forecast.", " Would you "):
        emitted_chunks.extend(orch.push_llm_token(tok, initial_gen))

    barge_in_ms: float | None = None
    erles: list[float] = []
    stale_tokens_accepted = 0

    for f_idx in range(n_echo_frames):
        far = tts_frames[f_idx]
        delayed_far = np.roll(far, 4)
        delayed_far[:4] = 0.0
        mic = echo_gain * delayed_far + rng.normal(0.0, 0.002, size=n)

        if f_idx >= barge_in_frame:
            t = (f_idx * n + np.arange(n)) / sr
            user_speech = 0.65 * (
                np.sin(2.0 * np.pi * 165.0 * t)
                + 0.45 * np.sin(2.0 * np.pi * 495.0 * t)
                + 0.20 * np.sin(2.0 * np.pi * 1100.0 * t)
            )
            mic = mic + user_speech

        step = orch.process_duplex_frame(mic, far)
        erles.append(step.aec_metrics.erle_db)
        if step.barge_in_fired and barge_in_ms is None:
            barge_in_ms = step.barge_in_cancel_latency_ms
            # Verify generation barrier drops stale LLM tokens immediately after cancellation
            if orch.push_llm_token("stale continuation.", initial_gen):
                stale_tokens_accepted += 1

    jb_stats = orch.jitter_buffer.stats()
    return {
        "initial_generation_id": initial_gen,
        "final_generation_id": orch._generation_id,
        "final_state": orch.state.value,
        "barge_in_triggered": barge_in_ms is not None,
        "barge_in_cancel_latency_ms": barge_in_ms,
        "pre_barge_in_mean_erle_db": round(
            sum(erles[4:barge_in_frame]) / max(1, barge_in_frame - 4), 2
        ),
        "frames_flushed_on_barge_in": jb_stats.frames_flushed,
        "stale_tokens_accepted": stale_tokens_accepted,
        "emitted_tts_chunks": emitted_chunks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="VoxStream Sub-350ms WebRTC Voice AI Pipeline CLI"
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="Path to turn telemetry JSON file (defaults to data/voice_turns_benchmark.json when no action specified).",
    )
    parser.add_argument(
        "--simulate-barge-in",
        action="store_true",
        help="Run full-duplex NLMS AEC + Silero VAD + generation-barrier barge-in probe.",
    )
    parser.add_argument("--n-echo-frames", type=int, default=30)
    parser.add_argument("--barge-in-frame", type=int, default=15)
    parser.add_argument("--echo-gain", type=float, default=0.38)
    args = parser.parse_args(argv)

    run_bench = args.benchmark is not None or not args.simulate_barge_in
    output: dict[str, Any] = {}
    if run_bench:
        bench_path = args.benchmark or DEFAULT_BENCHMARK_PATH
        output["benchmark_report"] = run_benchmark(bench_path)
    if args.simulate_barge_in:
        output["barge_in_probe"] = run_barge_in_probe(
            n_echo_frames=args.n_echo_frames,
            barge_in_frame=args.barge_in_frame,
            echo_gain=args.echo_gain,
        )

    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
