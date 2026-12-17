import { useCallback, useEffect, useRef, useState } from "react";
import {
  checkHealthWithFailover,
  getApiBase,
  getVerdictStyle,
  prepareImageForUpload,
  readApiError,
} from "./api.js";
import BatchDetector from "./BatchDetector.jsx";
import { downloadImageReport } from "./civicalReports.js";
import CompareSlider from "./CompareSlider.jsx";
import DatasetHub from "./DatasetHub.jsx";
import ForensicsSection from "./ForensicsSection.jsx";
import HistoryDashboard from "./HistoryDashboard.jsx";
import LlmCopilot from "./LlmCopilot.jsx";
import ModelAccuracy from "./ModelAccuracy.jsx";
import ModelComparison from "./ModelComparison.jsx";
import OverviewSection from "./OverviewSection.jsx";
import PrivacyStripperSection from "./PrivacyStripperSection.jsx";
import RobustnessLab from "./RobustnessLab.jsx";
import VideoDetector from "./VideoDetector.jsx";

const MAX_SIZE = 10 * 1024 * 1024;

const NAV_GROUPS = [
  {
    title: "Start",
    items: [{ id: "overview", label: "Overview & Tools", icon: "⌂" }],
  },
  {
    title: "Detect & Verify",
    items: [
      { id: "image", label: "Image Deepfake Check", icon: "◎" },
      { id: "batch", label: "Batch Image Checker", icon: "▤" },
      { id: "video", label: "Video Deepfake Check", icon: "▶" },
    ],
  },
  {
    title: "Forensics & Privacy",
    items: [
      { id: "forensics", label: "Forensic Toolkit (ELA/FFT)", icon: "◈" },
      { id: "privacy", label: "EXIF & Privacy Stripper", icon: "🛡" },
    ],
  },
  {
    title: "Models & Datasets",
    items: [
      { id: "compare", label: "Model Comparison", icon: "⇄" },
      { id: "robustness", label: "Robustness Stress Lab", icon: "⚗" },
      { id: "datasets", label: "Datasets & Live Eval", icon: "▦" },
      { id: "accuracy", label: "UADFV Benchmarks", icon: "◔" },
    ],
  },
  {
    title: "AI & Audit",
    items: [
      { id: "copilot", label: "Gemini AI Copilot", icon: "✦" },
      { id: "history", label: "Scan History", icon: "◷" },
    ],
  },
];

const ALL_SECTIONS = NAV_GROUPS.flatMap((g) => g.items);

export default function App() {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("civical_theme") || "human";
    } catch {
      return "human";
    }
  });
  const [activeSection, setActiveSection] = useState("overview");

  // Input source mode for Image Check: file | url | webcam
  const [inputSource, setInputSource] = useState("file");
  const [imageUrl, setImageUrl] = useState("");
  const [webcamActive, setWebcamActive] = useState(false);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const webcamWantedRef = useRef(false);

  // Single Image Check state (dedicated to deepfake face detection)
  const [file, setFile] = useState(null);
  const [sampleBadge, setSampleBadge] = useState(null);
  const [detector, setDetector] = useState("mtcnn");
  const [modelMode, setModelMode] = useState("ensemble");
  const [threshold, setThreshold] = useState(50);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copiedSha, setCopiedSha] = useState(false);

  // Cross-section shared state
  const [apiBase, setActiveApiBase] = useState(getApiBase);
  const [backendInfo, setBackendInfo] = useState({ status: "checking" });
  const [historyRefreshKey, setHistoryRefreshKey] = useState(0);
  const [compareRequest, setCompareRequest] = useState(null);
  const [robustnessRequest, setRobustnessRequest] = useState(null);
  const [latestScan, setLatestScan] = useState(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("civical_theme", theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

  const stopWebcam = useCallback(() => {
    webcamWantedRef.current = false;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setWebcamActive(false);
  }, []);

  useEffect(() => {
    return () => stopWebcam();
  }, [stopWebcam]);

  const refreshHealth = useCallback(async () => {
    const hit = await checkHealthWithFailover();
    if (hit) {
      setActiveApiBase(hit.base);
      setBackendInfo({
        ...hit.data,
        status: hit.data.ready ? "online" : "offline",
      });
    } else {
      setBackendInfo({ status: "offline" });
    }
  }, []);

  useEffect(() => {
    Promise.resolve().then(() => refreshHealth());
    const timer = setInterval(refreshHealth, 15000);
    return () => clearInterval(timer);
  }, [refreshHealth]);

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    const id = Promise.resolve().then(() => setPreview(url));
    return () => {
      void id;
      URL.revokeObjectURL(url);
    };
  }, [file]);

  const notifyHistoryUpdated = useCallback(() => {
    setHistoryRefreshKey((k) => k + 1);
    refreshHealth();
  }, [refreshHealth]);

  function navigateTo(sectionId) {
    if (sectionId !== "image") stopWebcam();
    setActiveSection(sectionId);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  async function startWebcam() {
    setError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Camera access is not supported in this browser.");
      return;
    }
    try {
      stopWebcam();
      webcamWantedRef.current = true;
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } },
        audio: false,
      });
      if (!webcamWantedRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      setWebcamActive(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      });
    } catch (err) {
      webcamWantedRef.current = false;
      setError(err.message || "Could not open camera. Check browser permissions.");
    }
  }

  function captureWebcamPhoto() {
    const videoEl = videoRef.current;
    if (!videoEl || videoEl.videoWidth === 0) {
      setError("Camera feed is still initializing. Try again in a moment.");
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = videoEl.videoWidth;
    canvas.height = videoEl.videoHeight;
    canvas.getContext("2d").drawImage(videoEl, 0, 0);
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setError("Could not capture camera image.");
          return;
        }
        const capturedFile = new File([blob], `webcam_${Date.now()}.jpg`, {
          type: "image/jpeg",
        });
        stopWebcam();
        setInputSource("file");
        selectFile(capturedFile, null);
        analyzeImage(capturedFile);
      },
      "image/jpeg",
      0.92
    );
  }

  function selectFile(selected, sampleMeta = null) {
    if (!selected) return;
    setResult(null);
    setError("");
    setCopiedSha(false);
    setSampleBadge(sampleMeta);

    const allowed =
      ["image/jpeg", "image/png", "image/webp"].includes(selected.type) ||
      /\.(jpe?g|png|webp)$/i.test(selected.name);
    if (!allowed) {
      setError("Only JPG, JPEG, PNG and WEBP images are supported.");
      setFile(null);
      setPreview("");
      return;
    }
    if (selected.size > MAX_SIZE) {
      setError("Image size must be less than 10 MB.");
      setFile(null);
      setPreview("");
      return;
    }
    setFile(selected);
  }

  async function analyzeImage(overrideFile = null) {
    const targetFile = overrideFile || file;
    if (loading) return;
    if (inputSource === "url" && !overrideFile) {
      await analyzeImageUrl();
      return;
    }
    if (!targetFile) return;

    setLoading(true);
    setError("");
    setResult(null);
    setCopiedSha(false);

    try {
      const uploadFile = await prepareImageForUpload(targetFile);
      const formData = new FormData();
      formData.append("file", uploadFile);
      formData.append("detector", detector);
      formData.append("model_mode", modelMode);
      formData.append("threshold", String(threshold));
      formData.append("include_forensics", "true");
      formData.append("allow_no_face_forensics", "true");
      formData.append("save_history", "true");

      const response = await fetch(`${getApiBase()}/api/analyze/image`, {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        throw new Error(await readApiError(response, "Analysis failed"));
      }
      const data = await response.json().catch(() => ({}));
      if (typeof data.fake_class_percentage !== "number") {
        throw new Error("Unexpected AI response format.");
      }

      setResult(data);
      setLatestScan(data);
      notifyHistoryUpdated();
    } catch (err) {
      setError(err.message || "Backend connection failed.");
    } finally {
      setLoading(false);
    }
  }

  async function analyzeImageUrl() {
    const trimmed = imageUrl.trim();
    if (!trimmed || loading) {
      setError("Please enter a public http:// or https:// image URL.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);
    setCopiedSha(false);

    const formData = new FormData();
    formData.append("url", trimmed);
    formData.append("detector", detector);
    formData.append("model_mode", modelMode);
    formData.append("threshold", String(threshold));
    formData.append("include_forensics", "true");
    formData.append("allow_no_face_forensics", "true");
    formData.append("save_history", "true");

    try {
      const response = await fetch(`${getApiBase()}/api/analyze/url`, {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        throw new Error(await readApiError(response, "URL analysis failed"));
      }
      const data = await response.json().catch(() => ({}));
      if (typeof data.fake_class_percentage !== "number") {
        throw new Error("Unexpected AI response format.");
      }
      setResult(data);
      setLatestScan(data);
      notifyHistoryUpdated();
    } catch (err) {
      setError(err.message || "Could not analyze image URL.");
    } finally {
      setLoading(false);
    }
  }

  function handleDatasetSampleToAnalyzer(sampleFile, sampleMeta) {
    stopWebcam();
    setInputSource("file");
    setActiveSection("image");
    selectFile(sampleFile, sampleMeta);
    analyzeImage(sampleFile);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function handleDatasetSampleToCompare(sampleFile, sampleMeta) {
    stopWebcam();
    setActiveSection("compare");
    setCompareRequest({ file: sampleFile, sample: sampleMeta, key: Date.now() });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function sendActiveToRobustness() {
    if (!file) return;
    setActiveSection("robustness");
    setRobustnessRequest({ file, key: Date.now() });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  async function copySha(hash) {
    if (!hash) return;
    try {
      await navigator.clipboard.writeText(hash);
      setCopiedSha(true);
      setTimeout(() => setCopiedSha(false), 2000);
    } catch {
      // Ignore clipboard failures
    }
  }

  const cal = result?.calibration;
  const vstyle = getVerdictStyle(cal?.verdict || result?.classification);
  const canSubmit = inputSource === "url" ? Boolean(imageUrl.trim()) : Boolean(file);
  const currentMeta = ALL_SECTIONS.find((s) => s.id === activeSection) || ALL_SECTIONS[0];

  return (
    <div className="app">
      {/* Compact Sticky Topbar */}
      <header className="topbar">
        <div className="flex items-center gap-4">
          <button
            type="button"
            onClick={() => navigateTo("overview")}
            className="brand bg-transparent border-0 p-0"
          >
            <span className="brand-symbol">◈</span>
            CIVICAL
          </button>

          <span className="hidden sm:inline-flex items-center gap-1.5 rounded-full border border-[var(--c-border)] bg-[var(--c-surface-soft)] px-3 py-1 text-xs font-semibold text-[var(--c-muted)]">
            <span>{currentMeta.icon}</span>
            <span>{currentMeta.label}</span>
          </span>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={refreshHealth}
            title="Click to refresh backend status"
            className={`status ${backendInfo.status}`}
          >
            ●{" "}
            {backendInfo.status === "online"
              ? `Ready (${backendInfo.device || "CPU"})`
              : backendInfo.status === "checking"
              ? "Connecting..."
              : "Backend Offline"}
          </button>

          <button
            type="button"
            onClick={() => setTheme((t) => (t === "human" ? "dusk" : "human"))}
            className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-surface)] px-3.5 py-1.5 text-xs font-semibold text-[var(--c-ink)] hover:border-[var(--c-accent)]"
            title="Switch between Warm Human and Soft Dusk theme"
          >
            {theme === "human" ? "☾ Dusk" : "☀ Warm"}
          </button>
        </div>
      </header>

      {/* Studio Layout: Dedicated Sidebar + Dedicated Section Viewport */}
      <div className="studio-layout">
        <aside className="studio-sidebar" aria-label="CIVICAL Sections">
          <div className="sidebar-groups-wrap">
            {NAV_GROUPS.map((group) => (
              <div key={group.title} className="sidebar-group">
                <div className="sidebar-group-title">{group.title}</div>
                {group.items.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => navigateTo(item.id)}
                    className={`sidebar-nav-btn ${
                      activeSection === item.id ? "active" : ""
                    }`}
                  >
                    <span className="sidebar-icon">{item.icon}</span>
                    <span>{item.label}</span>
                  </button>
                ))}
              </div>
            ))}
          </div>
        </aside>

        <div className="studio-main">
          <main className="flex-1">
            {/* SECTION 0: OVERVIEW DIRECTORY */}
            {activeSection === "overview" && (
              <OverviewSection
                backendInfo={backendInfo}
                onNavigate={navigateTo}
                hasActiveFile={Boolean(file)}
                activeFileName={file?.name || ""}
              />
            )}

            {/* SECTION 1: DEDICATED IMAGE DEEPFAKE CHECK */}
            {activeSection === "image" && (
              <section className="mx-auto max-w-6xl px-5 py-8 text-[var(--c-ink)]">
                <div className="section-header-box">
                  <div>
                    <p className="section-kicker">DETECT & VERIFY</p>
                    <h2>Image Deepfake Check</h2>
                    <p>
                      Dedicated workspace for real-vs-fake face detection via Upload, URL, or
                      Webcam with 5-point landmarks, Grad-CAM sliders, and calibrated verdicts.
                    </p>
                  </div>

                  {sampleBadge && (
                    <span className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-accent-soft)] px-3.5 py-1.5 text-xs font-semibold text-[var(--c-accent-text)]">
                      Dataset Ground Truth: {sampleBadge.category?.toUpperCase()} (
                      {sampleBadge.subtype})
                    </span>
                  )}
                </div>

                <div className="detector-card">
                  <div className="detector-header">
                    <div>
                      <h3>Choose Image Input Source</h3>
                      <p>Upload a photo, check a public image URL, or snap via live webcam</p>
                    </div>

                    <div className="flex flex-wrap gap-2">
                      {[
                        ["file", "Upload File"],
                        ["url", "Check URL"],
                        ["webcam", "Live Webcam"],
                      ].map(([srcKey, srcLabel]) => (
                        <button
                          key={srcKey}
                          type="button"
                          onClick={() => {
                            setError("");
                            setInputSource(srcKey);
                            if (srcKey === "webcam") startWebcam();
                            else stopWebcam();
                          }}
                          className={`rounded-full border px-3.5 py-1.5 text-xs font-semibold ${
                            inputSource === srcKey
                              ? "border-[var(--c-accent)] bg-[var(--c-accent-soft)] text-[var(--c-accent-text)]"
                              : "border-[var(--c-border)] bg-[var(--c-surface-soft)] text-[var(--c-muted)]"
                          }`}
                        >
                          {srcLabel}
                        </button>
                      ))}
                    </div>
                  </div>

                  {inputSource === "file" && (
                    <div
                      className="upload-zone"
                      onDragOver={(e) => e.preventDefault()}
                      onDrop={(e) => {
                        e.preventDefault();
                        if (!loading) selectFile(e.dataTransfer.files[0]);
                      }}
                    >
                      {file && preview ? (
                        <div className="image-preview">
                          <img src={preview} alt="Selected image" />
                          <p className="font-medium text-[var(--c-ink)]">{file.name}</p>
                          <button
                            className="remove-button"
                            disabled={loading}
                            onClick={() => {
                              setFile(null);
                              setPreview("");
                              setResult(null);
                              setSampleBadge(null);
                            }}
                          >
                            Remove Image
                          </button>
                        </div>
                      ) : (
                        <>
                          <div className="upload-icon">↑</div>
                          <h3>Upload Photo to Verify</h3>
                          <p>Drag and drop or browse JPG, PNG, or WEBP files</p>
                        </>
                      )}

                      <input
                        type="file"
                        accept=".jpg,.jpeg,.png,.webp"
                        id="upload"
                        disabled={loading}
                        onChange={(e) => {
                          selectFile(e.target.files[0]);
                          e.target.value = "";
                        }}
                        hidden
                      />

                      <label htmlFor="upload" className="upload-button">
                        Choose Image
                      </label>

                      <small>JPG, JPEG, PNG, WEBP • Maximum 10 MB</small>
                    </div>
                  )}

                  {inputSource === "url" && (
                    <div className="upload-zone">
                      <div className="upload-icon">🔗</div>
                      <h3>Check a Public Image URL</h3>
                      <p>Paste a direct JPG, PNG, or WEBP link for remote inspection</p>
                      <div className="mx-auto mt-4 flex max-w-xl flex-wrap gap-2.5">
                        <input
                          type="url"
                          value={imageUrl}
                          onChange={(e) => setImageUrl(e.target.value)}
                          placeholder="https://example.com/portrait.jpg"
                          className="h-input flex-1 min-w-[220px] px-4 py-2.5 text-sm"
                        />
                      </div>
                      <small>Internal/private network addresses are blocked for security</small>
                    </div>
                  )}

                  {inputSource === "webcam" && (
                    <div className="upload-zone">
                      <h3 className="mt-0">Live Webcam Verification</h3>
                      <p className="mb-4">
                        Capture a camera photo for instant face alignment and ensemble scoring.
                      </p>
                      <div className="mx-auto max-w-md overflow-hidden rounded-2xl border border-[var(--c-border)] bg-black">
                        <video
                          ref={videoRef}
                          autoPlay
                          playsInline
                          muted
                          className="w-full max-h-72 object-cover"
                        />
                      </div>
                      <div className="mt-4 flex flex-wrap justify-center gap-3">
                        {webcamActive ? (
                          <>
                            <button
                              type="button"
                              onClick={captureWebcamPhoto}
                              disabled={loading}
                              className="primary-button"
                            >
                              📸 Capture & Verify
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                stopWebcam();
                                setInputSource("file");
                              }}
                              className="outline-button"
                            >
                              Stop Camera
                            </button>
                          </>
                        ) : (
                          <button type="button" onClick={startWebcam} className="primary-button">
                            Enable Camera
                          </button>
                        )}
                      </div>
                    </div>
                  )}

                  {/* Focused Detection Settings */}
                  <div className="mt-5 grid gap-4 rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4 sm:grid-cols-3">
                    <div>
                      <label className="block text-xs font-medium text-[var(--c-muted)]">
                        Face Detector
                      </label>
                      <select
                        value={detector}
                        onChange={(e) => setDetector(e.target.value)}
                        className="h-input mt-1.5 w-full px-3 py-2 text-sm"
                      >
                        <option value="mtcnn">MTCNN (5-Landmark Aligned)</option>
                        <option value="haar">Haar Cascade</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs font-medium text-[var(--c-muted)]">
                        AI Model Engine
                      </label>
                      <select
                        value={modelMode}
                        onChange={(e) => setModelMode(e.target.value)}
                        className="h-input mt-1.5 w-full px-3 py-2 text-sm"
                      >
                        <option value="ensemble">Hybrid Ensemble (Deepfake + AI-Gen)</option>
                        <option value="ai_gen">AI-Generated Photo Detector (SwinV2 + SigLIP)</option>
                        <option value="xception">XceptionNet Only</option>
                        <option value="efficientnet">EfficientNet-B4 Only</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs font-medium text-[var(--c-muted)]">
                        Decision Threshold:{" "}
                        <strong className="text-[var(--c-accent-text)]">{threshold}%</strong>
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

                  {inputSource !== "webcam" && (
                    <button
                      className="analyze-button"
                      onClick={() => analyzeImage()}
                      disabled={!canSubmit || loading}
                    >
                      {loading
                        ? "◌ Running AI Authenticity Check..."
                        : inputSource === "url"
                        ? "◈ Fetch URL & Check Real vs Fake"
                        : "◈ Check Image Real vs Fake"}
                    </button>
                  )}

                  {error && (
                    <div className="error-message" role="alert">
                      ⚠ {error}
                    </div>
                  )}

                  {/* Clean Focused Deepfake Results */}
                  {result && (
                    <div className="result-card">
                      <div className={`rounded-2xl border p-5 ${vstyle.border} ${vstyle.bg}`}>
                        <div className="flex flex-wrap items-center justify-between gap-4">
                          <div>
                            <p className="text-xs font-semibold uppercase tracking-wider opacity-80">
                              Calibrated Verdict & Fake-Class Score
                            </p>
                            <div className="mt-2 flex flex-wrap items-center gap-4">
                              <span className="text-4xl font-extrabold">
                                {Number(result.fake_class_percentage ?? 0).toFixed(2)}%
                              </span>
                              <span
                                className={`rounded-full border px-4 py-1 text-sm font-bold ${vstyle.badgeBg}`}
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
                            {(result?.threat_source || cal?.threat_source) && (
                              <div className="font-semibold text-[var(--c-accent-text)]">
                                {result?.threat_source || cal?.threat_source}
                              </div>
                            )}
                            {cal?.uncertainty_band && (
                              <div className="opacity-75">
                                Uncertain range: {cal.uncertainty_band[0]}% –{" "}
                                {cal.uncertainty_band[1]}%
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="mt-4 score-track">
                          <div
                            className="score-progress"
                            style={{
                              width: `${Math.max(
                                0,
                                Math.min(100, result.fake_class_percentage)
                              )}%`,
                            }}
                          />
                        </div>
                      </div>

                      {result.evidence_sha256 && (
                        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface)] px-4 py-3 text-xs">
                          <div className="min-w-0">
                            <span className="font-bold text-[var(--c-accent-text)]">
                              Evidence SHA-256:{" "}
                            </span>
                            <code className="break-all text-[var(--c-muted)]">
                              {result.evidence_sha256}
                            </code>
                          </div>
                          <button
                            type="button"
                            onClick={() => copySha(result.evidence_sha256)}
                            className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-surface-soft)] px-3 py-1 font-semibold text-[var(--c-ink)]"
                          >
                            {copiedSha ? "Copied ✓" : "Copy Hash"}
                          </button>
                        </div>
                      )}

                      <div className="result-grid">
                        <Info name="AI Engine" value={result.model} />
                        <Info name="Face Detector" value={result.face_detector} />
                        <Info
                          name="Faces Analyzed / Detected"
                          value={`${result.faces_analyzed ?? 0} / ${result.faces_detected ?? 0}`}
                        />
                        <Info
                          name="Model Breakdown"
                          value={
                            [
                              result.ai_generated_percentage != null
                                ? `AI-Gen ${result.ai_generated_percentage}%`
                                : null,
                              result.xception_fake_percentage != null
                                ? `Xception ${result.xception_fake_percentage}%`
                                : null,
                              result.efficientnet_fake_percentage != null
                                ? `EffNet-B4 ${result.efficientnet_fake_percentage}%`
                                : null,
                            ]
                              .filter(Boolean)
                              .join(" | ") || `${result.device}`
                          }
                        />
                      </div>

                      {result.annotated_image && (
                        <div className="mt-6 rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface)] p-5">
                          <h3 className="font-editorial text-lg font-bold text-[var(--c-ink)]">
                            Detected Faces & 5-Point Landmarks
                          </h3>
                          <p className="mt-1 text-xs text-[var(--c-muted)]">
                            Color-coded bounding boxes and facial alignment landmarks.
                          </p>
                          <img
                            src={result.annotated_image}
                            alt="Annotated face detections and landmarks"
                            className="mt-4 mx-auto max-h-96 rounded-2xl border border-[var(--c-border)] object-contain"
                          />
                        </div>
                      )}

                      {Array.isArray(result.faces) && result.faces.length > 0 && (
                        <div className="faces-panel">
                          <h3 className="font-editorial text-xl font-bold text-[var(--c-ink)] mb-4">
                            Face-Wise Grad-CAM & Interactive Blend
                          </h3>
                          {result.faces.map((face) => {
                            const fvs = getVerdictStyle(face.calibration?.verdict);
                            return (
                              <div className="face-result-card mt-4" key={face.face_id}>
                                <div className="flex flex-wrap items-center justify-between gap-3">
                                  <h4 className="text-lg font-bold text-[var(--c-ink)]">
                                    Face {face.face_id}
                                  </h4>
                                  <div className="flex flex-wrap items-center gap-3">
                                    <span className="text-sm font-bold text-[var(--c-accent-text)]">
                                      Score: {Number(face.fake_class_percentage ?? 0).toFixed(2)}%
                                    </span>
                                    {face.calibration?.verdict && (
                                      <span
                                        className={`rounded-full border px-3 py-0.5 text-xs font-semibold ${fvs.badgeBg}`}
                                      >
                                        {face.calibration.verdict}
                                      </span>
                                    )}
                                  </div>
                                </div>

                                {(face.xception_fake_percentage != null ||
                                  face.efficientnet_fake_percentage != null) && (
                                  <p className="mt-2 text-xs text-[var(--c-muted)]">
                                    {face.xception_fake_percentage != null &&
                                      `XceptionNet: ${face.xception_fake_percentage}% `}
                                    {face.efficientnet_fake_percentage != null &&
                                      `• EfficientNet-B4: ${face.efficientnet_fake_percentage}%`}
                                  </p>
                                )}

                                <div className="mt-4 grid gap-5 lg:grid-cols-2 items-start">
                                  <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface)] p-4">
                                    <p className="mb-3 text-center text-xs font-bold text-[var(--c-ink)]">
                                      Interactive Blend: Original ↔ Grad-CAM
                                    </p>
                                    <CompareSlider
                                      beforeSrc={face.original_face}
                                      afterSrc={face.gradcam_overlay}
                                      beforeLabel="Original Face"
                                      afterLabel="Grad-CAM"
                                      alt={`Face ${face.face_id} Grad-CAM slider`}
                                    />
                                  </div>

                                  <div className="face-images">
                                    {[
                                      ["Aligned Face", face.original_face],
                                      ["Xception Grad-CAM", face.gradcam_overlay],
                                      [
                                        face.efficientnet_gradcam_overlay
                                          ? "EfficientNet Grad-CAM"
                                          : "Grad-CAM Heatmap",
                                        face.efficientnet_gradcam_overlay || face.heatmap,
                                      ],
                                    ].map(([label, src]) => (
                                      <div className="face-image-box" key={label}>
                                        {src ? (
                                          <img
                                            src={src}
                                            alt={`${label} for face ${face.face_id}`}
                                          />
                                        ) : (
                                          <p className="py-10 text-xs text-[var(--c-muted)]">
                                            Unavailable
                                          </p>
                                        )}
                                        <p>{label}</p>
                                      </div>
                                    ))}
                                  </div>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      )}

                      <div className="disclaimer">
                        <strong>Context:</strong> {result.note}
                      </div>

                      {/* Clean Action Bar to Dedicated Sections */}
                      <div className="mt-6 rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface)] p-4">
                        <p className="text-xs font-bold uppercase tracking-wider text-[var(--c-muted)] mb-3">
                          Continue With This Image in Dedicated Sections
                        </p>
                        <div className="flex flex-wrap gap-2.5">
                          <button
                            type="button"
                            onClick={() => navigateTo("forensics")}
                            className="outline-button"
                          >
                            ◈ Open Forensic Toolkit (ELA & FFT) →
                          </button>
                          {file && (
                            <button
                              type="button"
                              onClick={() => navigateTo("privacy")}
                              className="outline-button"
                            >
                              🛡 Strip EXIF / Metadata →
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => navigateTo("copilot")}
                            className="outline-button"
                          >
                            ✦ Ask Gemini AI Copilot →
                          </button>
                          {file && (
                            <button
                              type="button"
                              onClick={sendActiveToRobustness}
                              className="outline-button"
                            >
                              ⚗ Stress-Test in Lab →
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => {
                              try {
                                downloadImageReport(
                                  result,
                                  result.filename || file?.name || "Uploaded Image"
                                );
                              } catch (err) {
                                setError(err.message || "PDF download failed.");
                              }
                            }}
                            className="primary-button ml-auto"
                          >
                            ↓ Download Certified PDF
                          </button>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </section>
            )}

            {/* SECTION 2: BATCH CHECK */}
            {activeSection === "batch" && <BatchDetector onScanSaved={notifyHistoryUpdated} />}

            {/* SECTION 3: VIDEO DETECTOR */}
            {activeSection === "video" && (
              <VideoDetector
                onScanSaved={(videoRes) => {
                  if (videoRes) setLatestScan(videoRes);
                  notifyHistoryUpdated();
                }}
              />
            )}

            {/* SECTION 4: DEDICATED FORENSIC TOOLKIT */}
            {activeSection === "forensics" && (
              <ForensicsSection
                sharedFile={file}
                sharedForensics={result?.forensics || null}
                onScanSaved={notifyHistoryUpdated}
              />
            )}

            {/* SECTION 5: DEDICATED EXIF & PRIVACY STRIPPER */}
            {activeSection === "privacy" && <PrivacyStripperSection sharedFile={file} />}

            {/* SECTION 6: MODEL COMPARISON */}
            {activeSection === "compare" && (
              <ModelComparison
                externalRequest={compareRequest}
                onScanSaved={(cmpRes) => {
                  if (cmpRes) setLatestScan(cmpRes);
                  notifyHistoryUpdated();
                }}
              />
            )}

            {/* SECTION 7: ROBUSTNESS STRESS-TEST LAB */}
            {activeSection === "robustness" && (
              <RobustnessLab externalRequest={robustnessRequest} />
            )}

            {/* SECTION 8: DATASETS & LIVE EVALUATION */}
            {activeSection === "datasets" && (
              <DatasetHub
                key={apiBase}
                onTestSampleInAnalyzer={handleDatasetSampleToAnalyzer}
                onTestSampleInCompare={handleDatasetSampleToCompare}
                onEvaluationSaved={notifyHistoryUpdated}
              />
            )}

            {/* SECTION 9: UADFV BENCHMARKS */}
            {activeSection === "accuracy" && <ModelAccuracy />}

            {/* SECTION 10: DEDICATED GEMINI AI COPILOT */}
            {activeSection === "copilot" && (
              <LlmCopilot
                key={apiBase}
                standalone
                analysisResult={latestScan || result}
                sourceFile={file}
                onNarrativeGenerated={(rev) => {
                  setLatestScan((prev) => (prev ? { ...prev, llm_narrative: rev } : prev));
                  setResult((prev) => (prev ? { ...prev, llm_narrative: rev } : prev));
                }}
              />
            )}

            {/* SECTION 11: SCAN HISTORY */}
            {activeSection === "history" && <HistoryDashboard key={apiBase} refreshKey={historyRefreshKey} />}
          </main>

          <footer className="footer">
            <div className="footer-brand">◈ CIVICAL</div>
            <p>Detect with Clarity. Understand the Evidence.</p>
            <small>Media Authenticity, Forensics, Datasets & Gemini Copilot</small>
          </footer>
        </div>
      </div>
    </div>
  );
}

function Info({ name, value }) {
  return (
    <div className="info-box">
      <small>{name}</small>
      <strong>{value ?? "N/A"}</strong>
    </div>
  );
}
