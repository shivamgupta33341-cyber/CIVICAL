import { Component, useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  Camera,
  CheckCircle2,
  Cpu,
  Database,
  Download,
  Film,
  FlaskConical,
  GitCompareArrows,
  History,
  Home,
  Layers,
  Link2,
  Menu,
  Microscope,
  Moon,
  RefreshCw,
  ScanFace,
  ShieldCheck,
  Sparkles,
  Sun,
  Upload,
  Wand2,
  X,
} from "lucide-react";
import {
  checkHealthWithFailover,
  getApiBase,
  getVerdictStyle,
  prepareImageForUpload,
  readApiError,
} from "./api.js";
import { suggestAiEngine } from "./forensicsApi.js";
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
    items: [{ id: "overview", label: "Overview & Tools", Icon: Home }],
  },
  {
    title: "Detect & Verify",
    items: [
      { id: "image", label: "Image Deepfake Check", Icon: ScanFace },
      { id: "batch", label: "Batch Image Checker", Icon: Layers },
      { id: "video", label: "Video Deepfake Check", Icon: Film },
    ],
  },
  {
    title: "Forensics & Privacy",
    items: [
      { id: "forensics", label: "Forensic Toolkit (ELA/FFT)", Icon: Microscope },
      { id: "privacy", label: "EXIF & Privacy Stripper", Icon: ShieldCheck },
    ],
  },
  {
    title: "Models & Datasets",
    items: [
      { id: "compare", label: "Model Comparison", Icon: GitCompareArrows },
      { id: "robustness", label: "Robustness Stress Lab", Icon: FlaskConical },
      { id: "datasets", label: "Datasets & Live Eval", Icon: Database },
      { id: "accuracy", label: "UADFV Benchmarks", Icon: BarChart3 },
    ],
  },
  {
    title: "AI & Audit",
    items: [
      { id: "copilot", label: "Gemini AI Copilot", Icon: Sparkles },
      { id: "history", label: "Scan History", Icon: History },
    ],
  },
];

const MOBILE_QUICK_TABS = [
  { id: "overview", label: "Home", Icon: Home },
  { id: "image", label: "Check", Icon: ScanFace },
  { id: "forensics", label: "Forensics", Icon: Microscope },
  { id: "privacy", label: "Privacy", Icon: ShieldCheck },
];

const ALL_SECTIONS = NAV_GROUPS.flatMap((g) => g.items);

class SectionErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error) {
    return {
      hasError: true,
      message: error?.message || "Unexpected rendering error in this panel.",
    };
  }

  render() {
    if (this.state.hasError) {
      return (
        <section className="section-stack">
          <div className="panel">
            <div className="error-box" style={{ marginTop: 0 }}>
              Could not display this view cleanly: {this.state.message}
            </div>
            <div className="action-row">
              <button
                type="button"
                className="ghost-btn"
                onClick={() => {
                  this.setState({ hasError: false, message: "" });
                  this.props.onReset?.();
                }}
              >
                Reload Section
              </button>
            </div>
          </div>
        </section>
      );
    }
    return this.props.children;
  }
}

export default function App() {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("civical_theme") || "human";
    } catch {
      return "human";
    }
  });
  const [activeSection, setActiveSection] = useState("overview");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  // Input source mode for Image Check: file | url | webcam
  const [inputSource, setInputSource] = useState("file");
  const [imageUrl, setImageUrl] = useState("");
  const [webcamActive, setWebcamActive] = useState(false);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const webcamWantedRef = useRef(false);

  // Single Image Check state (dedicated to deepfake + behavior-routed detection)
  const [file, setFile] = useState(null);
  const [sampleBadge, setSampleBadge] = useState(null);
  const [detector, setDetector] = useState("mtcnn");
  const [modelMode, setModelMode] = useState("auto");
  const [threshold, setThreshold] = useState(50);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copiedSha, setCopiedSha] = useState(false);
  const [engineAdvisor, setEngineAdvisor] = useState(null);
  const [advisorLoading, setAdvisorLoading] = useState(false);
  const [advisorError, setAdvisorError] = useState("");
  const advisorReqRef = useRef(0);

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

  const missedHealthRef = useRef(0);
  const loadingRef = useRef(false);

  useEffect(() => {
    loadingRef.current = loading;
  }, [loading]);

  const refreshHealth = useCallback(async ({ force = false } = {}) => {
    if (!force && loadingRef.current) return;
    const hit = await checkHealthWithFailover();
    if (hit) {
      missedHealthRef.current = 0;
      setActiveApiBase(hit.base);
      setBackendInfo({
        ...hit.data,
        status: hit.data.ready || hit.data.status === "running" ? "online" : "offline",
      });
    } else {
      missedHealthRef.current += 1;
      setBackendInfo((prev) => {
        if (!force && prev.status === "online" && missedHealthRef.current < 2) {
          return prev;
        }
        return { ...prev, status: "offline" };
      });
    }
  }, []);

  useEffect(() => {
    Promise.resolve().then(() => refreshHealth({ force: true }));
    const timer = setInterval(() => {
      void refreshHealth();
    }, 25000);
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
    setMobileNavOpen(false);
    setActiveSection(sectionId);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  useEffect(() => {
    if (!mobileNavOpen) return undefined;
    function onKeyDown(e) {
      if (e.key === "Escape") setMobileNavOpen(false);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileNavOpen]);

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

  const runBehaviorAdvisor = useCallback(async ({ targetFile = null, targetUrl = "" }) => {
    const reqId = ++advisorReqRef.current;
    setAdvisorLoading(true);
    setAdvisorError("");
    try {
      const suggestion = await suggestAiEngine({ file: targetFile, url: targetUrl });
      if (reqId !== advisorReqRef.current) return;
      setEngineAdvisor(suggestion);
    } catch (err) {
      if (reqId !== advisorReqRef.current) return;
      setAdvisorError(err.message || "Could not inspect photo behavior.");
    } finally {
      if (reqId === advisorReqRef.current) setAdvisorLoading(false);
    }
  }, []);

  function selectFile(selected, sampleMeta = null) {
    if (!selected) return;
    setResult(null);
    setError("");
    setCopiedSha(false);
    setSampleBadge(sampleMeta);
    setEngineAdvisor(null);
    setAdvisorError("");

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
    void runBehaviorAdvisor({ targetFile: selected });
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
      const sendAnalyze = async (candidateFile) => {
        const formData = new FormData();
        formData.append("file", candidateFile);
        formData.append("detector", detector);
        formData.append("model_mode", modelMode);
        formData.append("threshold", String(threshold));
        formData.append("include_forensics", "true");
        formData.append("allow_no_face_forensics", "true");
        formData.append("save_history", "true");
        return fetch(`${getApiBase()}/api/analyze/image`, {
          method: "POST",
          body: formData,
        });
      };

      const uploadFile = await prepareImageForUpload(targetFile);
      let response = await sendAnalyze(uploadFile);
      if (response.status === 413) {
        const compactFile = await prepareImageForUpload(targetFile, {
          maxBytes: 2_000_000,
          maxDim: 1280,
          preserveMetadata: false,
        });
        response = await sendAnalyze(compactFile);
      }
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
  const CurrentSectionIcon = currentMeta.Icon || Home;

  return (
    <div className="app">
      {/* Compact Sticky Topbar */}
      <header className="topbar">
        <div className="flex items-center gap-2.5 sm:gap-4 min-w-0">
          <button
            type="button"
            className="mobile-menu-btn"
            onClick={() => setMobileNavOpen((prev) => !prev)}
            aria-label={mobileNavOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={mobileNavOpen}
          >
            {mobileNavOpen ? <X size={19} /> : <Menu size={19} />}
          </button>

          <button
            type="button"
            onClick={() => navigateTo("overview")}
            className="brand bg-transparent border-0 p-0 shrink-0"
          >
            <span className="brand-symbol">
              <ShieldCheck size={16} strokeWidth={2.2} />
            </span>
            <span>CIVICAL</span>
          </button>

          <span className="hidden md:inline-flex items-center gap-1.5 rounded-full border border-[var(--c-border)] bg-[var(--c-surface-soft)] px-3 py-1 text-xs font-semibold text-[var(--c-muted)]">
            <CurrentSectionIcon size={13} />
            <span>{currentMeta.label}</span>
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => refreshHealth({ force: true })}
            title="Click to refresh backend status"
            className={`status ${backendInfo.status}`}
          >
            <span className="status-dot" />
            <span className="hidden sm:inline">
              {backendInfo.status === "online"
                ? `Ready (${backendInfo.device || "CPU"})`
                : backendInfo.status === "checking"
                ? "Connecting..."
                : "Backend Offline"}
            </span>
            <span className="sm:hidden">
              {backendInfo.status === "online"
                ? "Live"
                : backendInfo.status === "checking"
                ? "..."
                : "Offline"}
            </span>
          </button>

          <button
            type="button"
            onClick={() => setTheme((t) => (t === "human" ? "dusk" : "human"))}
            className="theme-toggle-btn"
            title="Switch between Warm Human and Soft Dusk theme"
          >
            {theme === "human" ? <Moon size={14} /> : <Sun size={14} />}
            <span className="hidden xs:inline">{theme === "human" ? "Dusk" : "Warm"}</span>
          </button>
        </div>
      </header>

      {/* Mobile Drawer Backdrop */}
      {mobileNavOpen && (
        <div
          className="mobile-drawer-backdrop"
          onClick={() => setMobileNavOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Studio Layout: Dedicated Sidebar / Mobile Drawer + Dedicated Section Viewport */}
      <div className="studio-layout">
        <aside
          className={`studio-sidebar ${mobileNavOpen ? "mobile-open" : ""}`}
          aria-label="CIVICAL Sections"
        >
          <div className="sidebar-mobile-head">
            <span className="font-bold text-sm">CIVICAL Navigation</span>
            <button
              type="button"
              className="icon-chip-btn"
              onClick={() => setMobileNavOpen(false)}
              aria-label="Close navigation"
            >
              <X size={16} />
            </button>
          </div>
          <div className="sidebar-groups-wrap">
            {NAV_GROUPS.map((group) => (
              <div key={group.title} className="sidebar-group">
                <div className="sidebar-group-title">{group.title}</div>
                {group.items.map((item) => {
                  const NavIcon = item.Icon;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => navigateTo(item.id)}
                      className={`sidebar-nav-btn ${
                        activeSection === item.id ? "active" : ""
                      }`}
                    >
                      <span className="sidebar-icon">
                        <NavIcon size={16} strokeWidth={2} />
                      </span>
                      <span>{item.label}</span>
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        </aside>

        <div className="studio-main">
          <main className="flex-1">
            <SectionErrorBoundary key={activeSection} onReset={() => setResult(null)}>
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
                        ["file", "Upload File", Upload],
                        ["url", "Check URL", Link2],
                        ["webcam", "Live Webcam", Camera],
                      ].map(([srcKey, srcLabel, SrcIcon]) => (
                        <button
                          key={srcKey}
                          type="button"
                          onClick={() => {
                            setError("");
                            setInputSource(srcKey);
                            if (srcKey === "webcam") startWebcam();
                            else stopWebcam();
                          }}
                          className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-semibold transition ${
                            inputSource === srcKey
                              ? "border-[var(--c-accent)] bg-[var(--c-accent-soft)] text-[var(--c-accent-text)]"
                              : "border-[var(--c-border)] bg-[var(--c-surface-soft)] text-[var(--c-muted)]"
                          }`}
                        >
                          <SrcIcon size={13} />
                          <span>{srcLabel}</span>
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
                            type="button"
                            className="remove-button"
                            disabled={loading}
                            onClick={() => {
                              setFile(null);
                              setPreview("");
                              setResult(null);
                              setSampleBadge(null);
                              setEngineAdvisor(null);
                              setAdvisorError("");
                            }}
                          >
                            Remove Image
                          </button>
                        </div>
                      ) : (
                        <>
                          <div className="upload-icon">
                            <Upload size={26} strokeWidth={2} />
                          </div>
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
                      <div className="upload-icon">
                        <Link2 size={24} strokeWidth={2} />
                      </div>
                      <h3>Check a Public Image URL</h3>
                      <p>Paste a direct JPG, PNG, or WEBP link for remote inspection</p>
                      <div className="mx-auto mt-4 flex max-w-xl flex-wrap justify-center gap-2.5">
                        <input
                          type="url"
                          value={imageUrl}
                          onChange={(e) => {
                            setImageUrl(e.target.value);
                            setEngineAdvisor(null);
                          }}
                          placeholder="https://example.com/portrait.jpg"
                          className="h-input flex-1 min-w-[200px] px-4 py-2.5 text-sm"
                        />
                        <button
                          type="button"
                          onClick={() => runBehaviorAdvisor({ targetUrl: imageUrl })}
                          disabled={!imageUrl.trim() || advisorLoading}
                          className="ghost-btn small-btn"
                        >
                          <Wand2 size={14} />
                          {advisorLoading ? "Analyzing..." : "Inspect Behavior"}
                        </button>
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

                  {/* Behavior-Based Smart AI Engine Advisor */}
                  {(advisorLoading || engineAdvisor || advisorError) && (
                    <div className="behavior-advisor-card">
                      <div className="advisor-head">
                        <div className="advisor-title-group">
                          <span className="advisor-icon">
                            <Wand2 size={16} />
                          </span>
                          <div>
                            <strong>Smart Photo-Behavior Engine Advisor</strong>
                            <small>
                              {advisorLoading
                                ? "Inspecting face framing, camera EXIF, skin grain & sharpness..."
                                : engineAdvisor
                                ? `${engineAdvisor.photo_behavior?.scene_type} · ${engineAdvisor.photo_behavior?.dimensions}`
                                : "Behavior inspection status"}
                            </small>
                          </div>
                        </div>

                        {engineAdvisor && !advisorLoading && (
                          <div className="advisor-badge-row">
                            <span className="advisor-rec-pill">
                              <Cpu size={13} /> Suggested: {engineAdvisor.engine_short}
                            </span>
                            {modelMode !== "auto" && modelMode !== engineAdvisor.recommended_engine && (
                              <button
                                type="button"
                                className="ghost-btn small-btn"
                                onClick={() => setModelMode(engineAdvisor.recommended_engine)}
                              >
                                Apply Recommended
                              </button>
                            )}
                            {modelMode === "auto" && (
                              <span className="advisor-auto-pill">
                                <CheckCircle2 size={12} /> Auto-Routing Enabled
                              </span>
                            )}
                          </div>
                        )}
                      </div>

                      {advisorLoading && (
                        <div className="advisor-loading-bar">
                          <RefreshCw size={14} className="spin-icon" /> Profiling photo signals...
                        </div>
                      )}

                      {advisorError && (
                        <div className="text-xs text-[var(--c-danger)] mt-2 flex items-center gap-1.5">
                          <AlertTriangle size={13} /> {advisorError}
                        </div>
                      )}

                      {engineAdvisor && !advisorLoading && (
                        <>
                          <div className="behavior-chips-row">
                            <span className="behavior-chip">
                              Faces: {engineAdvisor.photo_behavior?.faces_detected ?? 0}
                            </span>
                            <span className="behavior-chip">
                              Sharpness: {engineAdvisor.photo_behavior?.sharpness_score ?? "—"}
                            </span>
                            <span className="behavior-chip">
                              {engineAdvisor.photo_behavior?.has_camera_exif
                                ? `Camera EXIF: ${engineAdvisor.photo_behavior?.camera_summary || "Verified"}`
                                : "No Camera EXIF"}
                            </span>
                            <span className="behavior-chip">
                              {engineAdvisor.photo_behavior?.has_ai_provenance_marker
                                ? "AI Provenance Tag Found"
                                : engineAdvisor.photo_behavior?.compression_profile}
                            </span>
                          </div>
                          <ul className="advisor-reasons-list">
                            {(engineAdvisor.reasons || []).map((reason, idx) => (
                              <li key={idx}>{reason}</li>
                            ))}
                          </ul>
                        </>
                      )}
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
                        <option value="auto">
                          {engineAdvisor
                            ? `Auto (Suggested: ${engineAdvisor.engine_short})`
                            : "Auto (Smart Photo-Behavior Routing)"}
                        </option>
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
                      type="button"
                      className="analyze-button"
                      onClick={() => analyzeImage()}
                      disabled={!canSubmit || loading}
                    >
                      <ScanFace size={18} />
                      {loading
                        ? "Running AI Authenticity Check..."
                        : inputSource === "url"
                        ? "Fetch URL & Check Real vs Fake"
                        : "Check Image Real vs Fake"}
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

                      {result.engine_recommendation && (
                        <div className="mt-4 rounded-2xl border border-[var(--c-border)] bg-[var(--c-accent-soft)]/60 px-4 py-3 text-xs text-[var(--c-ink)] flex flex-wrap items-center justify-between gap-2">
                          <span className="inline-flex items-center gap-1.5 font-semibold">
                            <Wand2 size={14} className="text-[var(--c-accent-text)]" />
                            Auto-Routed by Photo Behavior →{" "}
                            <strong>{result.engine_recommendation.engine_label}</strong>
                          </span>
                          <span className="text-[var(--c-muted)]">
                            {result.engine_recommendation.photo_behavior?.scene_type}
                          </span>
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
                            className="outline-button inline-flex items-center gap-1.5"
                          >
                            <Microscope size={14} /> Open Forensic Toolkit
                          </button>
                          {(file || imageUrl.trim()) && (
                            <button
                              type="button"
                              onClick={() => navigateTo("privacy")}
                              className="outline-button inline-flex items-center gap-1.5"
                            >
                              <ShieldCheck size={14} /> Strip EXIF / Metadata
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => navigateTo("copilot")}
                            className="outline-button inline-flex items-center gap-1.5"
                          >
                            <Sparkles size={14} /> Ask Gemini AI Copilot
                          </button>
                          {file && (
                            <button
                              type="button"
                              onClick={sendActiveToRobustness}
                              className="outline-button inline-flex items-center gap-1.5"
                            >
                              <FlaskConical size={14} /> Stress-Test in Lab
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
                            className="primary-button ml-auto inline-flex items-center gap-1.5"
                          >
                            <Download size={14} /> Download Certified PDF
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
                sharedImageUrl={imageUrl}
                sharedForensics={result?.forensics || null}
                onScanSaved={notifyHistoryUpdated}
                onSendToPrivacy={(targetFile) => {
                  if (targetFile) setFile(targetFile);
                  navigateTo("privacy");
                }}
              />
            )}

            {/* SECTION 5: DEDICATED EXIF & PRIVACY STRIPPER */}
            {activeSection === "privacy" && (
              <PrivacyStripperSection
                sharedFile={file}
                sharedImageUrl={imageUrl}
                onUseCleanInDetector={(cleanFile) => {
                  setInputSource("file");
                  selectFile(cleanFile);
                  navigateTo("image");
                }}
              />
            )}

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
            </SectionErrorBoundary>
          </main>

          <footer className="footer">
            <div className="footer-brand">
              <ShieldCheck size={16} /> CIVICAL
            </div>
            <p>Detect with Clarity. Understand the Evidence.</p>
            <small>Media Authenticity, Forensics, Privacy Hygiene & Gemini Copilot</small>
          </footer>
        </div>
      </div>

      {/* Mobile Sticky Bottom Quick Bar */}
      <nav className="mobile-bottom-nav" aria-label="Quick Mobile Navigation">
        {MOBILE_QUICK_TABS.map((tab) => {
          const TabIcon = tab.Icon;
          const isActive = activeSection === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              className={`mobile-tab-btn ${isActive ? "active" : ""}`}
              onClick={() => navigateTo(tab.id)}
            >
              <TabIcon size={18} />
              <span>{tab.label}</span>
            </button>
          );
        })}
        <button
          type="button"
          className={`mobile-tab-btn ${mobileNavOpen ? "active" : ""}`}
          onClick={() => setMobileNavOpen((prev) => !prev)}
        >
          <Menu size={18} />
          <span>More</span>
        </button>
      </nav>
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
