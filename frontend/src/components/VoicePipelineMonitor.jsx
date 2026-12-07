import React, { useEffect, useState } from "react";

const STAGE_COLORS = {
  vad_trigger_ms: "#38bdf8",
  asr_final_ms: "#818cf8",
  llm_ttft_ms: "#c084fc",
  tts_ttfb_ms: "#34d399",
  rtc_jitter_ms: "#fbbf24",
};

const STAGE_LABELS = {
  vad_trigger_ms: "Silero VAD",
  asr_final_ms: "Streaming ASR",
  llm_ttft_ms: "LLM TTFT",
  tts_ttfb_ms: "TTS TTFB",
  rtc_jitter_ms: "NetEQ Jitter",
};

export default function VoicePipelineMonitor({ apiBase = "http://localhost:8080" }) {
  const [report, setReport] = useState(null);
  const [sampleTurns, setSampleTurns] = useState([]);
  const [bargeInSim, setBargeInSim] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch(`${apiBase}/v1/metrics/benchmark`)
      .then((res) => res.json())
      .then((data) => {
        setReport(data.report);
        setSampleTurns(data.sample_turns || []);
      })
      .catch(() => {});
  }, [apiBase]);

  const runBargeInProbe = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${apiBase}/v1/simulate/barge-in`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ n_echo_frames: 30, barge_in_frame: 15, echo_gain: 0.38 }),
      });
      setBargeInSim(await res.json());
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ fontFamily: "Inter, system-ui, sans-serif", padding: "24px", background: "#0f172a", color: "#f8fafc", minHeight: "100vh" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "24px" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: "22px" }}>VoxStream Sub-350ms WebRTC Pipeline Monitor</h1>
          <p style={{ margin: "4px 0 0", color: "#94a3b8", fontSize: "13px" }}>
            Full-Duplex NLMS AEC · Silero-Style Stateful VAD · NetEQ Playout Buffer · Generation-Barrier Barge-In
          </p>
        </div>
        <button
          onClick={runBargeInProbe}
          disabled={loading}
          style={{ padding: "10px 16px", background: "#2563eb", color: "#fff", border: "none", borderRadius: "8px", cursor: "pointer", fontWeight: 600 }}
        >
          {loading ? "Simulating Duplex Echo..." : "Trigger Barge-In Probe"}
        </button>
      </header>

      {report && (
        <section style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "12px", marginBottom: "24px" }}>
          <MetricCard label="P50 TTFA" value={`${report.p50_ttfa_ms} ms`} accent="#34d399" />
          <MetricCard label="P95 TTFA (SLA < 350ms)" value={`${report.p95_ttfa_ms} ms`} accent="#38bdf8" />
          <MetricCard label="Mean Barge-In Cancel" value={`${report.mean_barge_in_cancel_ms} ms`} accent="#f472b6" />
          <MetricCard label="Mean AEC ERLE" value={`${report.mean_aec_erle_db} dB`} accent="#fbbf24" />
        </section>
      )}

      {bargeInSim && (
        <section style={{ background: "#1e293b", padding: "16px", borderRadius: "10px", marginBottom: "24px", border: "1px solid #334155" }}>
          <h2 style={{ marginTop: 0, fontSize: "15px", color: "#38bdf8" }}>Live Full-Duplex Barge-In Verification</h2>
          <div style={{ display: "flex", gap: "24px", fontSize: "13px" }}>
            <span>State: <strong>{bargeInSim.final_state}</strong></span>
            <span>Gen Barrier: <strong>{bargeInSim.initial_generation_id} → {bargeInSim.final_generation_id}</strong></span>
            <span>Cancel Latency: <strong>{bargeInSim.barge_in_cancel_latency_ms} ms</strong></span>
            <span>Pre-Barge-In ERLE: <strong>{bargeInSim.pre_barge_in_mean_erle_db} dB</strong></span>
          </div>
        </section>
      )}

      <section style={{ background: "#1e293b", padding: "18px", borderRadius: "10px", border: "1px solid #334155" }}>
        <h2 style={{ marginTop: 0, fontSize: "16px" }}>Stage Latency Waterfall (Sample Turns)</h2>
        {sampleTurns.map((turn) => {
          const total =
            turn.vad_trigger_ms + turn.asr_final_ms + turn.llm_ttft_ms + turn.tts_ttfb_ms + turn.rtc_jitter_ms;
          return (
            <div key={turn.turn_id} style={{ marginBottom: "14px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "12px", marginBottom: "4px", color: "#cbd5e1" }}>
                <span>{turn.turn_id} ({turn.scenario})</span>
                <span>{total.toFixed(1)} ms {total <= 350 ? "✓ SLA" : "✗ BREACH"}</span>
              </div>
              <div style={{ display: "flex", height: "14px", borderRadius: "4px", overflow: "hidden", background: "#0f172a" }}>
                {Object.keys(STAGE_COLORS).map((key) => (
                  <div
                    key={key}
                    title={`${STAGE_LABELS[key]}: ${turn[key]} ms`}
                    style={{ width: `${(turn[key] / 400) * 100}%`, background: STAGE_COLORS[key] }}
                  />
                ))}
              </div>
            </div>
          );
        })}
      </section>
    </div>
  );
}

function MetricCard({ label, value, accent }) {
  return (
    <div style={{ background: "#1e293b", padding: "16px", borderRadius: "10px", borderLeft: `4px solid ${accent}` }}>
      <div style={{ fontSize: "12px", color: "#94a3b8" }}>{label}</div>
      <div style={{ fontSize: "24px", fontWeight: 700, marginTop: "6px" }}>{value}</div>
    </div>
  );
}
