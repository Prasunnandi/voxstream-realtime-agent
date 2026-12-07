# VoxStream Realtime Agent — Sub-350ms Interruptible WebRTC Voice AI Pipeline

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![WebRTC 16kHz](https://img.shields.io/badge/WebRTC-16kHz%20Full--Duplex-2563EB)
![TTFA P95](https://img.shields.io/badge/TTFA%20P95-339.01ms%20(%3C350ms%20SLA)-10B981)
![Barge-In](https://img.shields.io/badge/Barge--In%20Cancel-20.0ms%20Barrier-F59E0B)
![Tests](https://img.shields.io/badge/Tests-16%2F16%20Passing-22C55E)

**VoxStream** is a full-duplex, sub-350 ms Time-To-First-Audio (TTFA) real-time voice AI pipeline engineered around a deterministic 20 ms (`320`-sample @ `16 kHz`) acoustic processing loop. It integrates **NLMS Acoustic Echo Cancellation (AEC)** with **Geigel Double-Talk Detection**, **Minimum-Statistics Spectral Noise Tracking**, a **Silero-style stateful GRU Voice Activity Detector (VAD)** with dual-threshold hysteresis, **Prosodic Streaming TTS Token Chunking**, an **RFC 3550 NetEQ-style Adaptive Jitter Buffer with Pitch-Lag PLC**, and an atomic **Monotonic Generation-Barrier** for instant (`<= 45 ms`) conversational barge-in cancellation over WebRTC.

---

## System Architecture

```text
  WebRTC Mic Uplink (16 kHz / 20 ms PCM16)
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. NLMS Acoustic Echo Canceller (128-tap FIR) + Geigel DTD          │
  │    d[n] ──► e[n] = d[n] - w^T x[n]  (freezes w[n] on double-talk)   │
  └──────▲──────────────────────────────────────────────────────┬───────┘
         │ Far-End TTS Reference x[n]                           │ Cleaned Residual e[n]
         │                                                      ▼
         │   ┌──────────────────────────────────────────────────────────┐
         │   │ 2. Minimum-Statistics Noise Floor + Silero-Style VAD     │
         │   │    STFT + Area-Norm Mel + Wiener SFM ──► GRU Gate h_t    │
         │   │    Dual-Threshold Hysteresis FSM (40ms onset, 240ms end) │
         │   └──────────────────────────────────────────┬───────────────┘
         │                                              │ VADEvent / P_speech
         │                                              ▼
         │   ┌──────────────────────────────────────────────────────────┐
         │   │ 3. Full-Duplex Turn FSM & Monotonic Generation Barrier   │
         │   │    IDLE -> USER_SPEAKING -> LLM_PREFILL -> AGENT_SPEAKING│
         │   │                    ▲                         │           │
         │   │                    └── BARGE_IN_CANCEL ◄─────┘ (<=45ms)  │
         │   └──────┬───────────────────────────────────────┬───────────┘
         │          │ Gen-Guarded Token Stream              │ Flush Signal
         │          ▼                                       ▼
  ┌──────┴──────────────────────┐            ┌──────────────────────────┐
  │ 4. Streaming TTS Chunker    │            │ 5. WebRTC DataChannel    │
  │    (.!?) & (>=18ch ,;:)     ├───────────►│    "barge_in_cancel"     │
  └─────────────────────────────┘   RTP      └──────────────┬───────────┘
                                    Audio                   │ Instant Flush
                                    ▼                       ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 6. Adaptive NetEQ Playout Buffer (RFC 3550 EWMA) + Pitch-Lag PLC    │
  │    Reorders seq wraparound, conceals burst loss, purges on barge-in │
  └─────────────────────────────────────────────────────────────────────┘
```

---

## Mathematical Formulations

### 1. NLMS Acoustic Echo Cancellation & Geigel Double-Talk Detection

Given near-end microphone pickup $d[n] = s[n] + (\mathbf{h} * x)[n] + v[n]$ and far-end speaker reference vector $\mathbf{x}[n] = [x[n], x[n-1], \dots, x[n-L+1]]^\top \in \mathbb{R}^L$ ($L = 128$ taps, $8\,\text{ms}$ acoustic coupling window at $16\,\text{kHz}$), the NLMS canceller predicts echo $\hat{y}[n] = \mathbf{w}[n]^\top \mathbf{x}[n]$ and computes residual error $e[n] = d[n] - \hat{y}[n]$.

To prevent weight divergence during simultaneous near-end user barge-in, the Geigel Double-Talk Detector freezes adaptation whenever near-end amplitude exceeds a coupling ratio $\gamma = 0.72$ of peak far-end history (latched for a $640$-sample / $40\,\text{ms}$ hangover):

$$
\text{DTD}[n] = \mathbb{I}\!\left(|d[n]| > \gamma \max_{0 \le k < L} |x[n-k]|\right)
$$

$$
\mathbf{w}[n+1] = \mathbf{w}[n] + \mathbb{I}(\text{far\_active} \land \neg\text{DTD}[n]) \cdot \frac{\mu}{\|\mathbf{x}[n]\|_2^2 + \delta}\, e[n]\,\mathbf{x}[n]
$$

Echo Return Loss Enhancement (ERLE) per frame quantifies suppression efficiency in decibels:

$$
\text{ERLE}_{\text{dB}} = 10 \log_{10}\!\left(\frac{\sum_{i=0}^{N-1} d[i]^2 + \epsilon}{\sum_{i=0}^{N-1} e[i]^2 + \epsilon}\right)
$$

### 2. Minimum-Statistics Noise Floor & Silero-Style Stateful VAD

Following Martin (2001), smoothed subband power $P_t(k)$ is tracked via first-order exponential recursion ($\alpha = 0.82$), and background noise PSD $\hat{N}_t(k)$ is recovered from the sliding minimum across $W = 40$ frames with bias compensation $B = 1.45$:

$$
P_t(k) = \alpha P_{t-1}(k) + (1 - \alpha) |X_t(k)|^2, \qquad \hat{N}_t(k) = \max\!\left(B \min_{\tau \in [t-W+1,\, t]} P_\tau(k),\; 10^{-10}\right)
$$

Over the speech formant band $k \in [250\,\text{Hz}, 3400\,\text{Hz}]$, the detector extracts Wiener Spectral Flatness Measure (SFM), area-normalized log-Mel peak contrast, zero-crossing voicing score, and broadband SNR:

$$
\text{SFM}_t = \frac{\exp\!\left(\frac{1}{|K_s|} \sum_{k \in K_s} \ln P_t(k)\right)}{\frac{1}{|K_s|} \sum_{k \in K_s} P_t(k)} \in [0, 1]
$$

An asymmetric GRU-inspired update gate smooths instantaneous frame logits $p_t^{\text{inst}} = \sigma(\mathbf{w}_f^\top \mathbf{f}_t + b_f)$ using fast attack ($z_t = 0.68$) and slower release ($z_t = 0.35$) before dual-threshold hysteresis ($\tau_{\text{start}} = 0.58$, $\tau_{\text{neg}} = 0.35$):

$$
h_t = (1 - z_t) h_{t-1} + z_t\, p_t^{\text{inst}}, \qquad z_t = \begin{cases} 0.68 & p_t^{\text{inst}} \ge h_{t-1} \\ 0.35 & p_t^{\text{inst}} < h_{t-1} \end{cases}
$$

### 3. RFC 3550 Adaptive NetEQ Jitter Buffer & Pitch-Lag PLC

For incoming RTP frame $i$ with capture timestamp $S_i$ and arrival time $R_i$, transit-time variation $D(i-1, i) = (R_i - R_{i-1}) - (S_i - S_{i-1})$ drives the RFC 3550 jitter EWMA and dynamic playout target delay clamped to $[20, 140]\,\text{ms}$:

$$
J(i) = J(i-1) + \frac{|D(i-1, i)| - J(i-1)}{16}, \qquad T_{\text{delay}} = \text{clip}(20 + 2.5\,J(i),\; 20,\; 140)\,\text{ms}
$$

When a packet is lost at playout time, Packet Loss Concealment (PLC) locates the dominant pitch period $\tau^* \in [40, 160]$ samples ($100\text{–}400\,\text{Hz}$ at $16\,\text{kHz}$) via normalized autocorrelation over the last good frame and tiles the pitch cycle with exponential attenuation $0.82^k$ on consecutive loss $k$.

### 4. End-to-End Sub-350 ms TTFA Budget & Barge-In Barrier

Conversational Time-To-First-Audio (TTFA) sums the serialized pipeline stages:

$$
\text{TTFA}_{\text{total}} = T_{\text{VAD}} + T_{\text{ASR}} + T_{\text{LLM-TTFT}} + T_{\text{TTS-TTFB}} + T_{\text{RTC-Jitter}} \le 350\,\text{ms}
$$

During `AGENT_SPEAKING` or `LLM_PREFILL`, confirmed user speech ($h_t \ge 0.62$ for 2 consecutive frames when residual energy is not pure far-end echo leakage) increments the monotonic `generation_id` barrier, invalidates in-flight LLM tokens, resets the `StreamingTTSChunker`, flushes queued `AdaptiveJitterBuffer` RTP frames, and dispatches an unordered DataChannel `barge_in_cancel` message.

---

## Benchmark Dataset Summary

`data/voice_turns_benchmark.json` contains **60 structured full-duplex turn traces** spanning six real-world acoustic and transport scenarios:

| Scenario | Turns | Acoustic & Network Conditions |
|---|---:|---|
| `quiet_headset_turn` | 15 | Near-field headset, 25–34 dB SNR, <0.4% loss |
| `speakerphone_echo_duplex` | 12 | Acoustic far-end speaker coupling, 16.5–22 dB SNR |
| `barge_in_interrupt` | 12 | Mid-sentence user interruption during agent TTS |
| `noisy_cafe_snr_10db` | 9 | Non-stationary background babble, 8.2–13.5 dB SNR |
| `lte_jitter_5pct_loss` | 8 | Cellular packet jitter (40–68 ms) + 3.5–6.8% loss bursts |
| `rapid_followup_double_talk` | 4 | Rapid turn handoffs with overlapping double-talk |

### Observed Benchmark & Probe Metrics

Evaluated directly against `VoicePipelineOrchestrator.evaluate_benchmark_turns()` and `run_barge_in_probe()`:

- **Total Turns:** `60`
- **SLA Pass Rate ($\le 350\,\text{ms}$):** `95.0%` (`0.95`)
- **P50 TTFA:** `270.45 ms`
- **P95 TTFA:** `339.01 ms` (within `350.0 ms` SLA)
- **P99 TTFA:** `392.08 ms` (captures realistic LTE & cafe tail outliers)
- **Mean Barge-In Cancel Latency:** `28.91 ms` (`20.0 ms` in live duplex simulation probe)
- **Mean AEC ERLE:** `21.61 dB` (`20.69 dB` pre-barge-in in live probe)

---

## Repository Structure

```text
voxstream-realtime-agent/
├── data/
│   └── voice_turns_benchmark.json        # 60 multi-scenario voice turn telemetry traces
├── frontend/
│   ├── index.html                        # Vite entry document
│   ├── package.json                      # React 18 + Vite configuration
│   ├── vite.config.js                    # Dev server configuration
│   └── src/
│       ├── main.jsx                      # React root mount
│       ├── webrtc_client.js              # WebRTC PCM16 & DataChannel barge-in client
│       └── components/
│           └── VoicePipelineMonitor.jsx  # Real-time TTFA waterfall & barge-in probe UI
├── src/
│   ├── __init__.py
│   ├── dsp_aec.py                        # NLMS AEC + Geigel DTD + Minimum-Statistics noise tracker
│   ├── silero_vad.py                     # Area-normalized Mel/SFM + GRU VAD + hysteresis FSM
│   ├── jitter_buffer.py                  # RFC 3550 adaptive jitter buffer + pitch-lag PLC
│   ├── streaming_pipeline.py             # Turn FSM, StreamingTTSChunker & generation barrier
│   ├── api.py                            # FastAPI signaling, telemetry & barge-in simulation API
│   └── cli.py                            # Benchmark evaluator & live duplex probe CLI
├── tests/
│   └── test_core.py                      # 16 unit, invariant, API, CLI & Node.js WebRTC tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run CLI Benchmark & Live Duplex Barge-In Probe

```bash
python -m src.cli --benchmark data/voice_turns_benchmark.json --simulate-barge-in
```

### 3. Run Automated Test Suite (Python + FastAPI + Node.js WebRTC Client)

```bash
python tests/test_core.py
# or
python -m unittest discover -s tests -v
```

### 4. Start FastAPI Service & React Monitor

```bash
# Backend API on :8080
uvicorn src.api:app --host 0.0.0.0 --port 8080

# Or full stack (FastAPI + Vite React UI on :5173) via Docker Compose
docker compose up --build
```

#### Core API Endpoints

- `GET /health` — Readiness probe and active pipeline FSM state
- `POST /v1/webrtc/offer` — SDP offer/answer negotiation (`opus/16000/2`, `minptime=20;useinbandfec=1`)
- `GET /v1/metrics/benchmark` — Aggregate SLA report (`p50`, `p95`, `p99`, ERLE, barge-in cancel) + sample turns
- `POST /v1/simulate/barge-in` — Executes a live 16 kHz full-duplex acoustic echo + barge-in cancellation probe
