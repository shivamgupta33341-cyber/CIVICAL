import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getApiBase, getVerdictStyle, isCloudHosting, readApiError } from "./api.js";
import { downloadVideoReport } from "./civicalReports.js";
import LlmCopilot from "./LlmCopilot.jsx";

const CLOUD_VIDEO_DIRECT_LIMIT = 4_100_000;
const MAX_VIDEO_FILE_BYTES = 30 * 1024 * 1024;

async function sha256Hex(file) {
  try {
    if (!window.crypto?.subtle) return "";
    const buf = await file.arrayBuffer();
    const digest = await window.crypto.subtle.digest("SHA-256", buf);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
  } catch {
    return "";
  }
}

async function extractVideoFramesClient(file, count = 8) {
  const objectUrl = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = objectUrl;

  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("Timed out reading MP4 metadata.")), 12000);
      video.onloadedmetadata = () => {
        clearTimeout(timer);
        resolve();
      };
      video.onerror = () => {
        clearTimeout(timer);
        reject(new Error("Browser could not decode this MP4 video."));
      };
    });

    const duration = Number(video.duration || 0);
    if (!Number.isFinite(duration) || duration <= 0) {
      throw new Error("Invalid MP4 duration.");
    }
    if (duration > 20.5) {
      throw new Error("Video must be 20 seconds or shorter.");
    }

    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const scale = Math.min(1, 880 / Math.max(vw, vh));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(vw * scale));
    canvas.height = Math.max(1, Math.round(vh * scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas unavailable for video frame sampling.");

    const n = Math.max(4, Math.min(16, count));
    const startTs = Math.min(0.05, duration * 0.05);
    const endTs = Math.max(startTs, duration - Math.min(0.1, duration * 0.05));
    const step = n > 1 ? (endTs - startTs) / (n - 1) : 0;

    const frames = [];
    const timestamps = [];
    const quality = n > 12 ? 0.72 : 0.8;

    for (let i = 0; i < n; i += 1) {
      const ts = Number((startTs + step * i).toFixed(2));
      await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error("Timed out seeking video frame.")), 8000);
        const onSeeked = () => {
          clearTimeout(timer);
          resolve();
        };
        video.addEventListener("seeked", onSeeked, { once: true });
        video.currentTime = ts;
      });
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", quality)
      );
      if (blob) {
        frames.push(blob);
        timestamps.push(ts);
      }
    }

    if (!frames.length) {
      throw new Error("No video frames could be sampled in the browser.");
    }

    return {
      duration: Number(duration.toFixed(2)),
      frames,
      timestamps,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export default function VideoDetector({ onScanSaved }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [detector, setDetector] = useState("mtcnn");
  const [modelMode, setModelMode] = useState("ensemble");
  const [sampleCount, setSampleCount] = useState(8);
  const [threshold, setThreshold] = useState(50);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    const id = Promise.resolve().then(() => setPreview(url));
    return () => {
      void id;
      URL.revokeObjectURL(url);
    };
  }, [file]);

  function chooseVideo(selected) {
    if (!selected) return;
    setError("");
    setResult(null);

    if (!selected.name.toLowerCase().endsWith(".mp4")) {
      setError("Only MP4 videos are supported.");
      setFile(null);
      setPreview("");
      return;
    }
    if (selected.size > MAX_VIDEO_FILE_BYTES) {
      setError("Video must be 30 MB or smaller.");
      setFile(null);
      setPreview("");
      return;
    }
    setFile(selected);
  }

  async function analyzeViaSampledFrames() {
    const [{ duration, frames, timestamps }, sha] = await Promise.all([
      extractVideoFramesClient(file, sampleCount),
      sha256Hex(file),
    ]);

    const formData = new FormData();
    frames.forEach((blob, idx) => {
      formData.append("frames", blob, `frame_${idx}.jpg`);
    });
    formData.append("timestamps_json", JSON.stringify(timestamps));
    formData.append("duration_seconds", String(duration));
    formData.append("filename", file.name || "video.mp4");
    if (sha) formData.append("evidence_sha256", sha);
    formData.append("detector", detector);
    formData.append("model_mode", modelMode);
    formData.append("threshold", String(threshold));
    formData.append("save_history", "true");

    const response = await fetch(`${getApiBase()}/api/detect/video-frames`, {
      method: "POST",
      body: formData,
    });
    if (!response.ok) {
      throw new Error(await readApiError(response, "Sampled frame video analysis failed."));
    }
    return response.json();
  }

  async function analyzeVideo() {
    if (!file || loading) return;
    setLoading(true);
    setError("");
    setResult(null);

    try {
      let data;
      const shouldSampleInBrowser = isCloudHosting() && file.size > CLOUD_VIDEO_DIRECT_LIMIT;
      if (shouldSampleInBrowser) {
        data = await analyzeViaSampledFrames();
      } else {
        const formData = new FormData();
        formData.append("file", file);
        formData.append("detector", detector);
        formData.append("model_mode", modelMode);
        formData.append("sample_count", String(sampleCount));
        formData.append("threshold", String(threshold));
        formData.append("save_history", "true");

        const response = await fetch(`${getApiBase()}/api/detect/video`, {
          method: "POST",
          body: formData,
        });
        if (response.status === 413) {
          data = await analyzeViaSampledFrames();
        } else if (!response.ok) {
          throw new Error(await readApiError(response, "Video analysis failed."));
        } else {
          data = await response.json();
        }
      }

      if (
        !Array.isArray(data.frame_results) ||
        typeof data.clip_fake_class_percentage !== "number"
      ) {
        throw new Error("Invalid backend response.");
      }
      setResult(data);
      onScanSaved?.(data);
    } catch (err) {
      setError(err.message || "Backend connection failed.");
    } finally {
      setLoading(false);
    }
  }

  const frames = result?.frame_results ?? [];
  const coverage = result?.frames_sampled
    ? (result.frames_analyzed / result.frames_sampled) * 100
    : 0;
  const insufficientEvidence = result && coverage < 50;
  const cal = result?.calibration;
  const vstyle = getVerdictStyle(cal?.verdict || result?.classification);
  const peak = result?.peak_frame_gradcam;

  return (
    <section id="video-detector" className="mx-auto max-w-6xl px-5 py-10 text-[var(--c-ink)]">
      <div className="mb-8 text-center">
        <p className="section-kicker">VIDEO ANALYSIS</p>
        <h2 className="mt-2 font-editorial text-3xl font-bold">
          AI Video Authenticity Check
        </h2>
        <p className="mt-2 text-sm text-[var(--c-muted)]">
          Inspect MP4 clips frame-by-frame with face alignment, dual-model scoring, and peak-frame visual explanations.
        </p>
      </div>

      <div className="h-card p-6 md:p-8">
        <div className="upload-zone">
          {file && preview && (
            <video
              src={preview}
              controls
              className="mx-auto mb-5 max-h-80 w-full rounded-2xl border border-[var(--c-border)] bg-black"
            />
          )}

          <input
            id="video-upload"
            type="file"
            accept=".mp4,video/mp4"
            className="hidden"
            disabled={loading}
            onChange={(e) => {
              chooseVideo(e.target.files[0]);
              e.target.value = "";
            }}
          />

          <label
            htmlFor="video-upload"
            className="inline-block cursor-pointer rounded-full border border-[var(--c-accent)] bg-[var(--c-surface)] px-6 py-2.5 text-sm font-semibold text-[var(--c-accent-text)] hover:bg-[var(--c-accent-soft)]"
          >
            Choose MP4 Video
          </label>

          {file && (
            <p className="mt-4 break-all text-sm text-[var(--c-ink)] font-medium">
              {file.name}
            </p>
          )}

          <p className="mt-3 text-xs text-[var(--c-subtle)]">
            MP4 • Maximum 20 seconds •{" "}
            {isCloudHosting()
              ? "Up to 30 MB (large MP4s auto-sample frames in browser)"
              : "Maximum 30 MB"}
          </p>
        </div>

        {/* Video Pipeline Options */}
        <div className="mt-5 grid gap-4 rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="block text-xs font-medium text-[var(--c-muted)]">
              Face Alignment
            </label>
            <select
              value={detector}
              onChange={(e) => setDetector(e.target.value)}
              className="h-input mt-1.5 w-full px-3 py-2 text-sm"
            >
              <option value="mtcnn">MTCNN (5-Landmark Aligned)</option>
              <option value="haar">Haar Cascade (Fast)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--c-muted)]">
              Model Engine
            </label>
            <select
              value={modelMode}
              onChange={(e) => setModelMode(e.target.value)}
              className="h-input mt-1.5 w-full px-3 py-2 text-sm"
            >
              <option value="ensemble">Dual Ensemble (Xception + EffNet)</option>
              <option value="xception">XceptionNet Only</option>
              <option value="efficientnet">EfficientNet-B4 Only</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--c-muted)]">
              Sampled Frames
            </label>
            <select
              value={sampleCount}
              onChange={(e) => setSampleCount(Number(e.target.value))}
              className="h-input mt-1.5 w-full px-3 py-2 text-sm"
            >
              <option value={8}>8 Frames (Standard)</option>
              <option value={12}>12 Frames (Detailed)</option>
              <option value={16}>16 Frames (Deep Scan)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--c-muted)]">
              Threshold: <strong className="text-[var(--c-accent-text)]">{threshold}%</strong>
            </label>
            <input
              type="range"
              min="30"
              max="70"
              step="5"
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="mt-3 w-full accent-[var(--c-accent)]"
            />
          </div>
        </div>

        <button
          disabled={!file || loading}
          onClick={analyzeVideo}
          className="analyze-button"
        >
          {loading ? "Reviewing Video Frames..." : "Analyze Video"}
        </button>

        {error && (
          <p role="alert" className="error-message">
            {error}
          </p>
        )}

        {result && (
          <div className="mt-8 space-y-6">
            <button
              type="button"
              onClick={() => {
                try {
                  downloadVideoReport(result, file?.name || "Uploaded Video");
                } catch (err) {
                  setError(err.message || "Video PDF generation failed.");
                }
              }}
              className="w-full rounded-2xl border border-[var(--c-accent)] bg-[var(--c-accent-soft)] px-6 py-3.5 font-bold text-[var(--c-accent-text)] transition hover:opacity-90"
            >
              ↓ Download Video Analysis PDF
            </button>

            <div className={`rounded-2xl border p-5 ${vstyle.border} ${vstyle.bg}`}>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <p className="text-xs uppercase tracking-wider opacity-80">
                    Clip Score & Calibrated Verdict
                  </p>
                  <div className="mt-2 flex flex-wrap items-baseline gap-4">
                    <h3 className="text-4xl font-extrabold">
                      {result.clip_fake_class_percentage.toFixed(2)}%
                    </h3>
                    <span
                      className={`rounded-full border px-3.5 py-1 text-sm font-bold ${vstyle.badgeBg}`}
                    >
                      {cal?.verdict || result.classification}
                    </span>
                  </div>
                </div>

                <div className="text-right text-xs space-y-1 opacity-90">
                  <div>
                    Confidence: <strong>{cal?.confidence || "N/A"}</strong>
                  </div>
                  <div>{cal?.model_agreement}</div>
                  {result.xception_clip_percentage != null && (
                    <div>Xception Mean: {result.xception_clip_percentage}%</div>
                  )}
                  {result.efficientnet_clip_percentage != null && (
                    <div>EfficientNet Mean: {result.efficientnet_clip_percentage}%</div>
                  )}
                </div>
              </div>

              <div className="mt-5 grid grid-cols-2 gap-4 border-t border-current/15 pt-4 text-sm sm:grid-cols-4">
                <div>Duration: {result.duration_seconds}s</div>
                <div>Sampled: {result.frames_sampled}</div>
                <div>Analyzed: {result.frames_analyzed}</div>
                <div>Detector: {result.face_detector}</div>
              </div>
              {result.evidence_sha256 && (
                <p className="mt-3 text-[11px] opacity-80 break-all">
                  <strong>Evidence SHA-256:</strong> {result.evidence_sha256}
                </p>
              )}
            </div>

            {insufficientEvidence && (
              <div className="v-card-warn rounded-2xl border p-5">
                <h3 className="font-bold">Limited Face Coverage</h3>
                <p className="mt-1.5 text-sm">
                  Only {result.frames_analyzed} of {result.frames_sampled} sampled frames
                  contained a clear face. Treat this clip score as partial evidence.
                </p>
              </div>
            )}

            {/* Peak Frame Grad-CAM */}
            {peak && (
              <div className="h-subcard p-5">
                <h3 className="font-bold text-[var(--c-ink)]">
                  Peak Suspicious Frame Grad-CAM (Frame {peak.frame_index} @ {peak.time_seconds}s —{" "}
                  {peak.fake_class_percentage}%)
                </h3>
                <div className="mt-4 grid gap-4 sm:grid-cols-3">
                  {[
                    ["Analyzed Face Crop", peak.original_face],
                    ["Grad-CAM Heatmap", peak.heatmap],
                    ["Grad-CAM Overlay", peak.gradcam_overlay],
                  ].map(([lbl, src]) => (
                    <div
                      key={lbl}
                      className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface)] p-3 text-center"
                    >
                      {src ? (
                        <img
                          src={src}
                          alt={lbl}
                          className="mx-auto aspect-square w-full rounded-xl"
                        />
                      ) : (
                        <p className="py-12 text-xs text-[var(--c-muted)]">Unavailable</p>
                      )}
                      <p className="mt-2 text-xs font-medium text-[var(--c-muted)]">{lbl}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="h-subcard p-5">
              <h3 className="mb-4 font-bold text-[var(--c-ink)]">Frame-by-Frame Timeline</h3>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={frames}>
                    <CartesianGrid stroke="var(--c-chart-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="time_seconds" stroke="var(--c-chart-axis)" />
                    <YAxis domain={[0, 100]} stroke="var(--c-chart-axis)" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--c-tooltip-bg)",
                        borderColor: "var(--c-tooltip-border)",
                        color: "var(--c-tooltip-text)",
                        borderRadius: "12px",
                      }}
                    />
                    <Legend />
                    <Line
                      type="linear"
                      name="Clip / Ensemble %"
                      dataKey="fake_class_percentage"
                      stroke="var(--c-accent)"
                      strokeWidth={3}
                      connectNulls={false}
                    />
                    {result.model_mode === "ensemble" && (
                      <>
                        <Line
                          type="linear"
                          name="XceptionNet %"
                          dataKey="xception_fake_percentage"
                          stroke="#2b7a9b"
                          strokeDasharray="4 4"
                          strokeWidth={1.8}
                          connectNulls={false}
                        />
                        <Line
                          type="linear"
                          name="EfficientNet-B4 %"
                          dataKey="efficientnet_fake_percentage"
                          stroke="var(--c-plum)"
                          strokeDasharray="4 4"
                          strokeWidth={1.8}
                          connectNulls={false}
                        />
                      </>
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <p className="mt-2 text-xs text-[var(--c-muted)]">
                Gaps indicate frames where no face was detected.
              </p>
            </div>

            <h3 className="text-xl font-bold">Analyzed Video Frames</h3>
            <div className="grid gap-4 sm:grid-cols-2">
              {frames.map((frame) => (
                <div key={frame.frame_index} className="h-subcard p-4">
                  {frame.preview && (
                    <img
                      src={frame.preview}
                      alt={`Video frame at ${frame.time_seconds} seconds`}
                      className="w-full rounded-xl border border-[var(--c-border)]"
                    />
                  )}
                  <p className="mt-3 text-sm font-medium">Timestamp: {frame.time_seconds}s</p>
                  <p className="mt-1 font-semibold text-[var(--c-accent-text)]">
                    {typeof frame.fake_class_percentage === "number"
                      ? `Score: ${frame.fake_class_percentage.toFixed(2)}%`
                      : "No Face Detected"}
                  </p>
                  {frame.xception_fake_percentage != null &&
                    frame.efficientnet_fake_percentage != null && (
                      <p className="mt-1 text-xs text-[var(--c-muted)]">
                        Xception: {frame.xception_fake_percentage}% • EfficientNet:{" "}
                        {frame.efficientnet_fake_percentage}%
                      </p>
                    )}
                </div>
              ))}
            </div>

            <div className="disclaimer">{result.note}</div>

            <LlmCopilot
              analysisResult={result}
              onNarrativeGenerated={(rev) =>
                setResult((prev) => (prev ? { ...prev, llm_narrative: rev } : prev))
              }
            />
          </div>
        )}
      </div>
    </section>
  );
}
