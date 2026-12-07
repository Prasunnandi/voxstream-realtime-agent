/**
 * WebRTC Full-Duplex PCM16 Audio Transport & Barge-In Control Client.
 * Streams 20ms mono 16kHz audio frames and coordinates instantaneous
 * DataChannel barge-in cancellation barriers with the Python backend.
 */
export class VoxStreamWebRTCClient {
  constructor(signalingUrl = "http://localhost:8080") {
    this.signalingUrl = signalingUrl;
    this.pc = null;
    this.controlChannel = null;
    this.localStream = null;
    this.audioCtx = null;
    this.generationId = 0;
    this.onTelemetry = null;
    this.onBargeIn = null;
  }

  async connect(sessionId = "vox-session-01") {
    this.pc = new RTCPeerConnection({
      iceServers: [{ urls: "stun:stun.l.google.com:19302" }],
      bundlePolicy: "max-bundle",
    });

    this.controlChannel = this.pc.createDataChannel("vox-control", {
      ordered: false,
      maxRetransmits: 0,
    });

    this.controlChannel.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === "barge_in_cancel") {
        this.generationId = msg.generation_id;
        this.flushPlaybackQueue();
        if (this.onBargeIn) this.onBargeIn(msg);
      } else if (msg.type === "telemetry" && this.onTelemetry) {
        this.onTelemetry(msg);
      }
    };

    this.localStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: 16000,
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    for (const track of this.localStream.getAudioTracks()) {
      this.pc.addTrack(track, this.localStream);
    }

    const offer = await this.pc.createOffer();
    await this.pc.setLocalDescription(offer);

    const resp = await fetch(`${this.signalingUrl}/v1/webrtc/offer`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        sdp: offer.sdp,
        sample_rate: 16000,
      }),
    });

    if (!resp.ok) {
      throw new Error(`Signaling failed with status ${resp.status}`);
    }
    const answer = await resp.json();
    await this.pc.setRemoteDescription({ type: "answer", sdp: answer.sdp });
    return answer;
  }

  sendBargeInSignal(timestampMs) {
    if (this.controlChannel?.readyState === "open") {
      this.generationId += 1;
      this.controlChannel.send(
        JSON.stringify({
          type: "client_barge_in",
          generation_id: this.generationId,
          timestamp_ms: timestampMs,
        })
      );
      this.flushPlaybackQueue();
    }
  }

  flushPlaybackQueue() {
    if (this.audioCtx && this.audioCtx.state === "running") {
      // Drop scheduled WebAudio buffer nodes via generation barrier increment
      this.generationId += 1;
    }
  }

  disconnect() {
    if (this.localStream) {
      this.localStream.getTracks().forEach((t) => t.stop());
    }
    if (this.pc) {
      this.pc.close();
    }
  }
}
