import {
  ArrowRight,
  BarChart3,
  Cpu,
  Database,
  Film,
  FlaskConical,
  GitCompareArrows,
  History,
  Layers,
  Microscope,
  ScanFace,
  ShieldCheck,
  Sparkles,
  Wand2,
} from "lucide-react";

const TOOL_CARDS = [
  {
    group: "Detect & Verify",
    items: [
      {
        id: "image",
        Icon: ScanFace,
        title: "Image Deepfake Check",
        desc: "Behavior-guided Hybrid Ensemble fusing XceptionNet, EfficientNet-B4, SwinV2, SigLIP & Grad-CAM.",
        action: "Check an Image",
        badge: "Smart Engine",
      },
      {
        id: "batch",
        Icon: Layers,
        title: "Batch Image Checker",
        desc: "Analyze up to 30 images in parallel with CSV/JSON summaries & per-model agreement.",
        action: "Open Batch",
      },
      {
        id: "video",
        Icon: Film,
        title: "Video Deepfake Check",
        desc: "Sample timeline frames (MP4 up to 20s) with peak suspicious Grad-CAM inspection.",
        action: "Inspect Video",
      },
    ],
  },
  {
    group: "Forensics & Privacy",
    items: [
      {
        id: "forensics",
        Icon: Microscope,
        title: "Forensic Toolkit",
        desc: "Error Level Analysis (ELA), 2D FFT spectrum, sensor noise profile, and SubIFD/AI chunk inspection.",
        action: "Open Forensics",
      },
      {
        id: "privacy",
        Icon: ShieldCheck,
        title: "EXIF & Privacy Stripper",
        desc: "Audit GPS coordinates, camera hardware serials & AI prompt chunks, then download a verified clean copy.",
        action: "Sanitize Photo",
        badge: "Verified Clean",
      },
    ],
  },
  {
    group: "Models, Stress & Datasets",
    items: [
      {
        id: "compare",
        Icon: GitCompareArrows,
        title: "Model Comparison",
        desc: "Side-by-side XceptionNet vs EfficientNet-B4 Grad-CAM disagreement matrix.",
        action: "Compare Models",
      },
      {
        id: "robustness",
        Icon: FlaskConical,
        title: "Robustness Stress Lab",
        desc: "Test score stability across JPEG compression, blur, resize, crop, and noise.",
        action: "Run Stress Lab",
      },
      {
        id: "datasets",
        Icon: Database,
        title: "Datasets & Live Eval",
        desc: "Browse CIPLab, OpenRL Diffusion/InsightFace, UADFV & custom sets with ROC metrics.",
        action: "Explore Datasets",
      },
      {
        id: "accuracy",
        Icon: BarChart3,
        title: "UADFV Benchmarks",
        desc: "Frame & video accuracy telemetry across pretrained and fine-tuned models.",
        action: "View Metrics",
      },
    ],
  },
  {
    group: "Assistant & Audit",
    items: [
      {
        id: "copilot",
        Icon: Sparkles,
        title: "Gemini Forensic Copilot",
        desc: "Interactive case synthesis and plain-language authenticity walkthrough powered by Gemini.",
        action: "Open Copilot",
      },
      {
        id: "history",
        Icon: History,
        title: "Scan History & Logs",
        desc: "Searchable authenticity ledger with verdicts, SHA-256 hashes, and timestamps.",
        action: "View History",
      },
    ],
  },
];

export default function OverviewSection({
  backendInfo,
  onNavigate,
  hasActiveFile,
  activeFileName,
}) {
  const deviceLabel = (backendInfo?.device || "Checking...").toUpperCase();
  const datasetCount = backendInfo?.datasets_available ?? 4;
  const historyCount = backendInfo?.history_count ?? 0;
  const llmMode = backendInfo?.llm_ready ? "Gemini Cloud Live" : "Offline Guided Mode";
  const aiGenReady = Boolean(backendInfo?.ai_gen_detector_available);

  return (
    <section className="section-stack">
      <div className="hero-card hero-showcase">
        <div className="hero-copy">
          <div className="hero-badge">
            <span className="pulse-dot" /> Human-Centered Media Authenticity Studio
          </div>
          <h2>Understand What’s Real, With Calm Clarity.</h2>
          <p className="hero-desc">
            CIVICAL combines four fine-tuned neural detectors (<strong>XceptionNet</strong>,{" "}
            <strong>EfficientNet-B4</strong>, <strong>SwinV2</strong>, and <strong>SigLIP</strong>),
            automatic photo-behavior engine routing, pixel-level ELA/FFT forensics, and verified EXIF
            privacy stripping.
          </p>

          <div className="hero-cta-row">
            <button
              type="button"
              className="primary-btn"
              onClick={() => onNavigate("image")}
            >
              <ScanFace size={17} /> Start Image Check <ArrowRight size={15} />
            </button>
            <button
              type="button"
              className="ghost-btn"
              onClick={() => onNavigate("forensics")}
            >
              <Microscope size={16} /> Forensic Toolkit
            </button>
            <button
              type="button"
              className="ghost-btn"
              onClick={() => onNavigate("privacy")}
            >
              <ShieldCheck size={16} /> EXIF Stripper
            </button>
          </div>

          <div className="hero-feature-pills">
            <span>
              <Wand2 size={13} /> Behavior-Based Engine Advisor
            </span>
            <span>
              <Cpu size={13} /> {aiGenReady ? "4-Model Hybrid AI Ready" : "Core CNN Suite Ready"}
            </span>
            <span>
              <ShieldCheck size={13} /> Mobile-Ready Atelier UI
            </span>
          </div>
        </div>

        <div className="hero-summary-card">
          <div className="summary-head">
            <span>Live System Telemetry</span>
            <span className={`tag-badge ${backendInfo ? "online-tag" : ""}`}>
              {backendInfo?.status || "connecting"}
            </span>
          </div>
          <div className="summary-grid">
            <div className="summary-tile">
              <span>Inference Runtime</span>
              <strong>{deviceLabel}</strong>
            </div>
            <div className="summary-tile">
              <span>Benchmark Sets</span>
              <strong>{datasetCount} Curated</strong>
            </div>
            <div className="summary-tile">
              <span>Copilot Engine</span>
              <strong>{llmMode}</strong>
            </div>
            <div className="summary-tile">
              <span>Logged Audits</span>
              <strong>{historyCount} Scans</strong>
            </div>
          </div>

          {hasActiveFile && (
            <div className="active-file-banner">
              <span>
                Active photo: <strong>{activeFileName}</strong>
              </span>
              <button
                type="button"
                className="link-btn"
                onClick={() => onNavigate("image")}
              >
                Inspect <ArrowRight size={13} />
              </button>
            </div>
          )}
        </div>
      </div>

      {TOOL_CARDS.map((group) => (
        <div key={group.group} className="tool-group-block">
          <div className="group-header-row">
            <h3>{group.group}</h3>
          </div>
          <div className="tool-cards-grid">
            {group.items.map((tool) => {
              const Icon = tool.Icon;
              return (
                <button
                  key={tool.id}
                  type="button"
                  className="tool-nav-card"
                  onClick={() => onNavigate(tool.id)}
                >
                  <div className="tool-card-top">
                    <span className="tool-icon-box">
                      <Icon size={20} strokeWidth={2} />
                    </span>
                    <div className="tool-top-right">
                      {tool.badge && <span className="tool-badge">{tool.badge}</span>}
                      <span className="tool-arrow">
                        {tool.action} <ArrowRight size={13} />
                      </span>
                    </div>
                  </div>
                  <h4>{tool.title}</h4>
                  <p>{tool.desc}</p>
                </button>
              );
            })}
          </div>
        </div>
      ))}
    </section>
  );
}
