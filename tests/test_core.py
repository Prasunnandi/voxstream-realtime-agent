"""Comprehensive unit, numerical invariant, API, CLI, and WebRTC client tests for VoxStream."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api import app
from src.cli import run_barge_in_probe, run_benchmark
from src.dsp_aec import MinimumStatisticsNoiseEstimator, NLMSAcousticEchoCanceller
from src.jitter_buffer import AdaptiveJitterBuffer, RTPFrame
from src.silero_vad import SileroStyleVAD, VADConfig, VADEvent, build_mel_filterbank
from src.streaming_pipeline import (
    PipelineState,
    StreamingTTSChunker,
    VoicePipelineOrchestrator,
)


def _synth_harmonic_voice(
    frame_idx: int,
    frame_samples: int = 320,
    sample_rate: int = 16000,
    f0_hz: float = 165.0,
    amp: float = 0.65,
) -> np.ndarray:
    """Synthesize a voiced harmonic speech-like frame with formants."""
    t = (frame_idx * frame_samples + np.arange(frame_samples)) / sample_rate
    return amp * (
        np.sin(2.0 * np.pi * f0_hz * t)
        + 0.45 * np.sin(2.0 * np.pi * (3.0 * f0_hz) * t)
        + 0.20 * np.sin(2.0 * np.pi * 1100.0 * t)
    )


class TestNLMSAECAndNoiseEstimator(unittest.TestCase):
    """Numerical & convergence invariants for NLMS AEC and Minimum-Statistics noise floor."""

    def test_invalid_hyperparameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            NLMSAcousticEchoCanceller(filter_taps=0)
        with self.assertRaises(ValueError):
            NLMSAcousticEchoCanceller(step_size=0.0)
        with self.assertRaises(ValueError):
            NLMSAcousticEchoCanceller(step_size=2.5)

        aec = NLMSAcousticEchoCanceller()
        with self.assertRaises(ValueError):
            aec.process_frame(np.zeros(320), np.zeros(160))

    def test_nlms_echo_convergence_exceeds_15db_erle(self) -> None:
        aec = NLMSAcousticEchoCanceller(filter_taps=128, step_size=0.45)
        rng = np.random.default_rng(7)
        # Sparse multi-path room impulse response h[n] (direct + reflection)
        h = np.zeros(128, dtype=np.float64)
        h[4] = 0.35
        h[12] = -0.15
        h[27] = 0.08

        far_hist = np.zeros(128, dtype=np.float64)
        erles: list[float] = []
        for idx in range(30):
            far = rng.normal(0.0, 0.25, size=320)
            buf = np.concatenate([far_hist, far])
            echo = np.array([np.dot(h, buf[128 + i : i : -1]) for i in range(320)])
            near = echo + rng.normal(0.0, 0.0005, size=320)
            far_hist = far[-128:]

            err, metrics = aec.process_frame(near, far)
            self.assertEqual(err.shape, (320,))
            self.assertTrue(metrics.far_end_active)
            if idx >= 5:
                self.assertFalse(metrics.double_talk_detected)
            erles.append(metrics.erle_db)

        steady_state_erle = float(np.mean(erles[-10:]))
        self.assertGreaterEqual(steady_state_erle, 20.0)
        # Verify learned taps align closely with true room impulse response
        weight_err = float(np.linalg.norm(aec.weights - h))
        self.assertLess(weight_err, 0.05)

    def test_geigel_double_talk_freezes_filter_weights(self) -> None:
        aec = NLMSAcousticEchoCanceller(filter_taps=64, step_size=0.5, dtd_hangover_samples=320)
        rng = np.random.default_rng(19)
        for _ in range(12):
            far = rng.normal(0.0, 0.2, size=320)
            delayed = np.roll(far, 4)
            delayed[:4] = 0.0
            aec.process_frame(0.3 * delayed, far)

        weights_before_dtd = aec.weights.copy()
        far_dt = 0.25 * np.sin(2.0 * np.pi * 220.0 * np.arange(320) / 16000.0)
        near_dt = 0.3 * far_dt + 0.90 * np.cos(2.0 * np.pi * 170.0 * np.arange(320) / 16000.0)
        _, metrics = aec.process_frame(near_dt, far_dt)

        self.assertTrue(metrics.double_talk_detected)
        # Weights must stay frozen from sample 0 when double-talk engages immediately
        delta_norm = float(np.linalg.norm(aec.weights - weights_before_dtd))
        self.assertLess(delta_norm, 1e-6)

        aec.reset()
        self.assertEqual(float(np.linalg.norm(aec.weights)), 0.0)

    def test_minimum_statistics_noise_tracker_snr_separation(self) -> None:
        est = MinimumStatisticsNoiseEstimator(n_fft=512, window_frames=25)
        rng = np.random.default_rng(101)
        for _ in range(20):
            noise_frame = rng.normal(0.0, 0.005, size=320)
            psd = (np.abs(np.fft.rfft(noise_frame, n=512)) ** 2) / 512 + 1e-12
            _, snr_noise = est.update(psd)

        self.assertLess(snr_noise, 4.0)

        speech_frame = _synth_harmonic_voice(0, amp=0.5) + rng.normal(0.0, 0.005, size=320)
        speech_psd = (np.abs(np.fft.rfft(speech_frame, n=512)) ** 2) / 512 + 1e-12
        _, snr_speech = est.update(speech_psd)
        self.assertGreater(snr_speech, 15.0)

        with self.assertRaises(ValueError):
            est.update(np.zeros(128))


class TestSileroStyleVAD(unittest.TestCase):
    """Streaming VAD probability, onset latency, and hysteresis hangover tests."""

    def test_mel_filterbank_invariants(self) -> None:
        fb = build_mel_filterbank(sample_rate=16000, n_fft=512, n_mels=16)
        self.assertEqual(fb.shape, (16, 257))
        self.assertTrue(np.all(fb >= 0.0))
        self.assertTrue(np.all(fb <= 1.0))
        self.assertTrue(np.all(np.sum(fb, axis=1) > 0.0))

    def test_silence_and_white_noise_do_not_false_trigger(self) -> None:
        vad = SileroStyleVAD()
        rng = np.random.default_rng(12)
        for idx in range(30):
            noise = rng.normal(0.0, 0.003, size=320)
            res = vad.process_frame(noise)
            self.assertFalse(res.is_speech, msg=f"False speech trigger on noise frame {idx}")
            self.assertEqual(res.event, VADEvent.SILENCE)
            self.assertLess(res.speech_prob, vad.config.start_threshold)

    def test_voiced_speech_onset_within_40ms_and_hangover_endpointing(self) -> None:
        cfg = VADConfig(min_speech_frames=2, min_silence_frames=8)
        vad = SileroStyleVAD(cfg)
        rng = np.random.default_rng(55)

        # Warm up noise floor with 8 ambient frames
        for _ in range(8):
            vad.process_frame(rng.normal(0.0, 0.002, size=320))

        events: list[VADEvent] = []
        for idx in range(10):
            voiced = _synth_harmonic_voice(idx, amp=0.6) + rng.normal(0.0, 0.002, size=320)
            res = vad.process_frame(voiced)
            events.append(res.event)

        self.assertIn(VADEvent.SPEECH_START, events[:3])
        self.assertTrue(vad.process_frame(_synth_harmonic_voice(10, amp=0.6)).is_speech)

        # Brief 3-frame micro-pause (< min_silence_frames=8) must hold speech state via hangover
        for _ in range(3):
            pause_res = vad.process_frame(rng.normal(0.0, 0.001, size=320))
            self.assertTrue(pause_res.is_speech)
            self.assertEqual(pause_res.event, VADEvent.SPEECH_CONTINUE)

        # Sustained silence >= min_silence_frames must emit SPEECH_END
        end_events = []
        for _ in range(10):
            end_events.append(vad.process_frame(rng.normal(0.0, 0.001, size=320)).event)
        self.assertIn(VADEvent.SPEECH_END, end_events)

    def test_invalid_frame_size_raises(self) -> None:
        vad = SileroStyleVAD()
        with self.assertRaises(ValueError):
            vad.process_frame(np.zeros(160))


class TestAdaptiveJitterBufferAndPLC(unittest.TestCase):
    """RFC 3550 jitter EWMA, RTP reordering, rollover, PLC, and flush invariants."""

    def test_out_of_order_reordering_and_rollover(self) -> None:
        jb = AdaptiveJitterBuffer(sample_rate=16000, frame_ms=20.0)
        seqs = [65534, 65535, 0, 1]
        arrival_order = [0, 2, 1, 3]  # out-of-order delivery across 16-bit rollover
        for pos in arrival_order:
            seq = seqs[pos]
            samples = np.full(320, float(seq + 1), dtype=np.float64)
            jb.push(RTPFrame(seq=seq, timestamp_ms=pos * 20.0, arrival_ms=pos * 20.0, samples=samples))

        played_first_vals = []
        for _ in range(4):
            frame, concealed = jb.pop_playout_frame()
            self.assertFalse(concealed)
            played_first_vals.append(int(frame[0]))

        self.assertEqual(played_first_vals, [65535, 65536, 1, 2])
        self.assertEqual(jb.stats().packets_lost, 0)

    def test_rfc3550_jitter_adaptation_and_late_drop(self) -> None:
        jb = AdaptiveJitterBuffer(min_delay_ms=20.0, max_delay_ms=140.0)
        # Inject alternating 18ms inter-arrival transit variations
        for idx in range(12):
            jitter_offset = 18.0 if idx % 2 == 1 else 0.0
            jb.push(
                RTPFrame(
                    seq=idx + 1,
                    timestamp_ms=idx * 20.0,
                    arrival_ms=idx * 20.0 + jitter_offset,
                    samples=np.zeros(320),
                )
            )
        stats = jb.stats()
        self.assertGreater(stats.jitter_ewma_ms, 5.0)
        self.assertGreater(stats.target_delay_ms, 20.0)
        self.assertLessEqual(stats.target_delay_ms, 140.0)

        # Pop first frame (seq=1), then try pushing late packet seq=1 again
        jb.pop_playout_frame()
        before_count = jb.stats().packets_received
        jb.push(RTPFrame(seq=1, timestamp_ms=0.0, arrival_ms=500.0, samples=np.ones(320)))
        self.assertEqual(jb.stats().packets_received, before_count)

    def test_pitch_lag_plc_and_barge_in_flush(self) -> None:
        jb = AdaptiveJitterBuffer(sample_rate=16000, frame_ms=20.0)
        t = np.arange(320) / 16000.0
        voiced = 0.6 * np.sin(2.0 * np.pi * 200.0 * t)  # 80-sample pitch period
        jb.push(RTPFrame(seq=10, timestamp_ms=0.0, arrival_ms=0.0, samples=voiced))
        jb.push(RTPFrame(seq=13, timestamp_ms=60.0, arrival_ms=60.0, samples=voiced))

        f10, plc10 = jb.pop_playout_frame()
        self.assertFalse(plc10)
        self.assertAlmostEqual(float(np.max(f10)), 0.6, places=2)

        # Seq 11 & 12 missing -> pitch-lag PLC with 0.82^k amplitude decay
        f11, plc11 = jb.pop_playout_frame()
        f12, plc12 = jb.pop_playout_frame()
        self.assertTrue(plc11)
        self.assertTrue(plc12)
        self.assertEqual(f11.shape, (320,))
        rms10 = float(np.sqrt(np.mean(f10 * f10)))
        rms11 = float(np.sqrt(np.mean(f11 * f11)))
        rms12 = float(np.sqrt(np.mean(f12 * f12)))
        self.assertAlmostEqual(rms11 / rms10, 0.82, delta=0.05)
        self.assertAlmostEqual(rms12 / rms11, 0.82, delta=0.05)

        # Seq 13 still buffered -> flush drops it immediately
        flushed = jb.flush()
        self.assertEqual(flushed, 1)
        self.assertEqual(jb.stats().buffered_frames, 0)
        self.assertEqual(jb.stats().frames_flushed, 1)


class TestStreamingPipelineAndBenchmark(unittest.TestCase):
    """End-to-end StreamingTTSChunker, Barge-In Generation Barrier, and Benchmark SLA tests."""

    def test_tts_chunker_prosody_boundaries(self) -> None:
        chunker = StreamingTTSChunker(min_clause_chars=18, max_chunk_chars=48)
        self.assertEqual(chunker.push_token("Hi, "), [])  # < 18 chars clause held
        out1 = chunker.push_token("this is VoxStream! ")
        self.assertEqual(out1, ["Hi, this is VoxStream!"])

        out2 = chunker.push_token("Checking clause split, and streaming audio now")
        self.assertEqual(out2, ["Checking clause split,"])
        tail = chunker.flush()
        self.assertEqual(tail, ["and streaming audio now"])

    def test_echo_immunity_and_sub45ms_barge_in_barrier(self) -> None:
        orch = VoicePipelineOrchestrator()
        rng = np.random.default_rng(77)

        # Phase 1: Pure echo while agent speaks for 25 frames must NOT false barge-in
        tts_frames = [
            0.35 * np.sin(2.0 * np.pi * 220.0 * ((i * 320 + np.arange(320)) / 16000.0))
            + 0.15 * np.sin(2.0 * np.pi * 660.0 * ((i * 320 + np.arange(320)) / 16000.0))
            for i in range(40)
        ]
        gen_1 = orch.start_agent_response(tts_frames)
        self.assertEqual(orch.state, PipelineState.AGENT_SPEAKING)

        for i in range(20):
            far = tts_frames[i]
            delayed = np.roll(far, 4)
            delayed[:4] = 0.0
            mic = 0.38 * delayed + rng.normal(0.0, 0.002, size=320)
            step = orch.process_duplex_frame(mic, far)
            self.assertFalse(step.barge_in_fired, msg=f"False barge-in on echo frame {i}")
            self.assertEqual(step.generation_id, gen_1)

        # Phase 2: User barges in at frame 20 -> must cancel within <= 45 ms & drop stale tokens
        cancel_ms = None
        for i in range(20, 30):
            far = tts_frames[i]
            delayed = np.roll(far, 4)
            delayed[:4] = 0.0
            mic = 0.38 * delayed + _synth_harmonic_voice(i, amp=0.65)
            step = orch.process_duplex_frame(mic, far)
            if step.barge_in_fired:
                cancel_ms = step.barge_in_cancel_latency_ms
                break

        self.assertIsNotNone(cancel_ms)
        self.assertLessEqual(cancel_ms, 45.0)
        self.assertEqual(orch.state, PipelineState.BARGE_IN_CANCEL)
        self.assertGreater(orch._generation_id, gen_1)
        self.assertEqual(orch.jitter_buffer.stats().buffered_frames, 0)
        # Stale LLM tokens referencing gen_1 must be rejected
        self.assertEqual(orch.push_llm_token("This stale text should drop.", gen_1), [])

    def test_benchmark_dataset_meets_sub350ms_sla(self) -> None:
        bench_path = ROOT_DIR / "data" / "voice_turns_benchmark.json"
        self.assertTrue(bench_path.exists())
        raw_turns = json.loads(bench_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(raw_turns), 40)
        self.assertLessEqual(len(raw_turns), 120)

        report = run_benchmark(bench_path)
        self.assertEqual(report["total_turns"], len(raw_turns))
        self.assertLessEqual(report["p95_ttfa_ms"], 350.0)
        self.assertGreaterEqual(report["sla_pass_rate"], 0.90)
        self.assertLessEqual(report["mean_barge_in_cancel_ms"], 45.0)
        self.assertGreaterEqual(report["mean_aec_erle_db"], 15.0)


class TestFastAPICLIAndWebRTCClient(unittest.TestCase):
    """Integration checks for FastAPI signaling/telemetry, CLI, and WebRTC JS client."""

    def test_fastapi_endpoints(self) -> None:
        client = TestClient(app)

        health_res = client.get("/health")
        self.assertEqual(health_res.status_code, 200)
        self.assertEqual(health_res.json()["status"], "ok")
        self.assertEqual(health_res.json()["sla_budget_ms"], 350.0)

        offer_res = client.post(
            "/v1/webrtc/offer",
            json={
                "session_id": "test-sess-01",
                "sdp": "v=0\r\no=- 12345 2 IN IP4 127.0.0.1\r\ns=-\r\n",
                "sample_rate": 16000,
            },
        )
        self.assertEqual(offer_res.status_code, 200)
        self.assertEqual(offer_res.json()["type"], "answer")
        self.assertIn("opus/16000/2", offer_res.json()["sdp"])

        bad_offer = client.post(
            "/v1/webrtc/offer",
            json={"session_id": "bad", "sdp": "invalid-sdp-payload", "sample_rate": 16000},
        )
        self.assertEqual(bad_offer.status_code, 400)

        bench_res = client.get("/v1/metrics/benchmark")
        self.assertEqual(bench_res.status_code, 200)
        self.assertLessEqual(bench_res.json()["report"]["p95_ttfa_ms"], 350.0)
        self.assertEqual(len(bench_res.json()["sample_turns"]), 5)

        barge_res = client.post(
            "/v1/simulate/barge-in",
            json={"n_echo_frames": 30, "barge_in_frame": 15, "echo_gain": 0.38},
        )
        self.assertEqual(barge_res.status_code, 200)
        payload = barge_res.json()
        self.assertTrue(payload["barge_in_triggered"])
        self.assertLessEqual(payload["barge_in_cancel_latency_ms"], 45.0)
        self.assertGreaterEqual(payload["pre_barge_in_mean_erle_db"], 15.0)

    def test_cli_probe_and_nodejs_webrtc_client(self) -> None:
        probe = run_barge_in_probe()
        self.assertTrue(probe["barge_in_triggered"])
        self.assertEqual(probe["stale_tokens_accepted"], 0)
        self.assertGreater(probe["frames_flushed_on_barge_in"], 0)

        # Verify Node.js ES module WebRTC client generation-barrier logic
        js_uri = (ROOT_DIR / "frontend" / "src" / "webrtc_client.js").as_uri()
        node_script = f"""
        import assert from 'node:assert/strict';
        import {{ VoxStreamWebRTCClient }} from '{js_uri}';

        const sent = [];
        Object.defineProperty(globalThis, 'navigator', {{
          value: {{
            mediaDevices: {{
              getUserMedia: async () => ({{ getAudioTracks: () => [{{ stop() {{}} }}], getTracks: () => [{{ stop() {{}} }}] }})
            }}
          }},
          configurable: true,
        }});
        globalThis.RTCPeerConnection = class {{
          createDataChannel() {{
            return {{
              readyState: 'open',
              send: (d) => sent.push(JSON.parse(d)),
              onmessage: null,
            }};
          }}
          addTrack() {{}}
          createOffer() {{ return Promise.resolve({{ sdp: 'v=0\\r\\no=- 1 1 IN IP4 127.0.0.1\\r\\n' }}); }}
          setLocalDescription() {{ return Promise.resolve(); }}
          setRemoteDescription() {{ return Promise.resolve(); }}
          close() {{}}
        }};
        globalThis.fetch = async () => ({{
          ok: true,
          json: async () => ({{ type: 'answer', sdp: 'v=0\\r\\n' }}),
        }});

        const client = new VoxStreamWebRTCClient('http://localhost:8080');
        client.audioCtx = {{ state: 'running' }};
        const ans = await client.connect('node-test');
        assert.equal(ans.type, 'answer');
        client.sendBargeInSignal(320.5);
        assert.equal(sent.length, 1);
        assert.equal(sent[0].type, 'client_barge_in');
        assert.equal(sent[0].generation_id, 1);
        assert.equal(client.generationId, 2);

        let bargeCallbackHit = false;
        client.onBargeIn = () => {{ bargeCallbackHit = true; }};
        client.controlChannel.onmessage({{
          data: JSON.stringify({{ type: 'barge_in_cancel', generation_id: 7 }})
        }});
        assert.equal(bargeCallbackHit, true);
        assert.equal(client.generationId, 8);
        client.disconnect();
        console.log('WEBRTC_CLIENT_JS_OK');
        """
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("WEBRTC_CLIENT_JS_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
