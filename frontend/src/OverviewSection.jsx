export default function OverviewSection({
  backendInfo,
  onNavigate,
  hasActiveFile,
  activeFileName,
}) {
  const groups = [
    {
      title: "Detect & Verify",
      subtitle: "Neural deepfake detection with calibrated verdicts and Grad-CAM",
      items: [
        {
          id: "image",
          icon: "◎",
          title: "Image Deepfake Check",
          desc: "Check uploaded photos, public URLs, or live webcam snapshots with 5-point landmarks & Grad-CAM slider.",
        },
        {
          id: "batch",
          icon: "▤",
          title: "Batch Image Checker",
          desc: "Scan up to 30 images together, filter Real/Uncertain/Fake results, and export CSV or PDF.",
        },
        {
          id: "video",
          icon: "▶",
          title: "Video Deepfake Check",
          desc: "Sample MP4 frames with MTCNN/Haar alignment, frame timeline chart, and peak-frame Grad-CAM.",
        },
      ],
    },
    {
      title: "Forensics & Privacy",
      subtitle: "Model-agnostic checks that work on any image — with or without faces",
      items: [
        {
          id: "forensics",
          icon: "◈",
          title: "Forensic Toolkit (ELA & FFT)",
          desc: "Inspect Error Level Analysis heatmaps, 2D FFT spectral peaks, and local sensor noise consistency.",
        },
        {
          id: "privacy",
          icon: "🛡",
          title: "EXIF & Privacy Stripper",
          desc: "Inspect camera/AI generator tags, GPS flags, SHA-256 hash, and download a metadata-free copy.",
        },
      ],
    },
    {
      title: "Models, Stress-Testing & Datasets",
      subtitle: "Compare architectures, simulate social-media compression, and benchmark datasets",
      items: [
        {
          id: "compare",
          icon: "⇄",
          title: "Side-by-Side Model Comparison",
          desc: "Compare XceptionNet and EfficientNet-B4 on identical MTCNN-aligned crops with dual Grad-CAMs.",
        },
        {
          id: "robustness",
          icon: "⚗",
          title: "Robustness Stress-Test Lab",
          desc: "Measure score stability across JPEG compression, downscaling, Gaussian blur, and noise.",
        },
        {
          id: "datasets",
          icon: "▦",
          title: "Datasets & Live Evaluation",
          desc: "Browse 4 curated Real/Fake datasets (614 images), upload custom sets, and run live ROC/confusion benchmarks.",
        },
        {
          id: "accuracy",
          icon: "◔",
          title: "UADFV Reference Metrics",
          desc: "View static UADFV confusion matrices, ROC curves, and exportable validation report.",
        },
      ],
    },
    {
      title: "AI Assistant & Audit Logs",
      subtitle: "Plain-English explanations with Gemini Vision and local scan history",
      items: [
        {
          id: "copilot",
          icon: "✦",
          title: "Gemini AI Forensic Copilot",
          desc: "Multimodal visual artifact review, plain-language case briefings, and interactive Q&A chat.",
        },
        {
          id: "history",
          icon: "◷",
          title: "Scan History Dashboard",
          desc: "Review past image, video, batch, forensic, and benchmark runs stored locally in SQLite.",
        },
      ],
    },
  ];

  return (
    <section className="mx-auto max-w-6xl px-5 py-8 text-[var(--c-ink)]">
      {/* Compact Humanized Hero Banner */}
      <div className="h-card p-6 md:p-8 mb-8">
        <div className="grid gap-8 lg:grid-cols-12 items-center">
          <div className="lg:col-span-7">
            <div className="eyebrow">
              <span className="live-dot" />
              HUMAN-CENTERED MEDIA AUTHENTICITY STUDIO
            </div>

            <h1 className="mt-4 font-editorial text-3xl sm:text-5xl font-bold leading-tight text-[var(--c-ink)]">
              Understand What’s Real,{" "}
              <span className="text-[var(--c-accent)]">With Calm Clarity.</span>
            </h1>

            <p className="mt-4 text-sm sm:text-base leading-relaxed text-[var(--c-muted)] max-w-2xl">
              Every tool in CIVICAL now lives in its own focused section — pick a specific check
              below for deepfake detection, ELA/FFT forensics, EXIF privacy scrubbing, dataset
              benchmarking, or Gemini AI guidance.
            </p>

            <div className="mt-6 flex flex-wrap gap-3">
              <button
                type="button"
                onClick={() => onNavigate("image")}
                className="primary-button"
              >
                Start Image Check →
              </button>
              <button
                type="button"
                onClick={() => onNavigate("datasets")}
                className="outline-button"
              >
                Explore Datasets
              </button>
              <button
                type="button"
                onClick={() => onNavigate("copilot")}
                className="outline-button"
              >
                ✦ Open AI Copilot
              </button>
            </div>
          </div>

          <div className="lg:col-span-5">
            <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-5 space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-bold uppercase tracking-wider text-[var(--c-muted)]">
                  System Snapshot
                </span>
                <span className={`status ${backendInfo.status}`}>
                  ● {backendInfo.status === "online" ? "Online" : backendInfo.status}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <SnapshotStat
                  label="Compute Device"
                  value={backendInfo.device ? backendInfo.device.toUpperCase() : "Checking"}
                />
                <SnapshotStat
                  label="Benchmark Datasets"
                  value={`${backendInfo.datasets_count ?? 4} Sets`}
                />
                <SnapshotStat
                  label="Gemini Copilot"
                  value={backendInfo.llm_configured ? "Live Key Set" : "Offline Ready"}
                />
                <SnapshotStat
                  label="Recorded Scans"
                  value={`${backendInfo.history_count ?? 0} Logged`}
                />
              </div>

              {hasActiveFile && (
                <div className="rounded-xl border border-[var(--c-border)] bg-[var(--c-surface)] px-3.5 py-2.5 flex items-center justify-between gap-2">
                  <span className="truncate text-[var(--c-muted)]">
                    Active image: <strong className="text-[var(--c-ink)]">{activeFileName}</strong>
                  </span>
                  <button
                    type="button"
                    onClick={() => onNavigate("image")}
                    className="shrink-0 font-bold text-[var(--c-accent-text)] hover:underline"
                  >
                    View →
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Categorized Dedicated Sections Directory */}
      <div className="space-y-8">
        {groups.map((group) => (
          <div key={group.title}>
            <div className="mb-4">
              <h2 className="font-editorial text-xl font-bold text-[var(--c-ink)]">
                {group.title}
              </h2>
              <p className="text-xs text-[var(--c-muted)]">{group.subtitle}</p>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {group.items.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onNavigate(item.id)}
                  className="group h-card p-5 text-left transition hover:-translate-y-0.5 hover:border-[var(--c-accent)]"
                >
                  <div className="flex items-center justify-between">
                    <span className="feature-icon">{item.icon}</span>
                    <span className="text-xs font-bold text-[var(--c-accent-text)] opacity-0 transition group-hover:opacity-100">
                      Open →
                    </span>
                  </div>
                  <h3 className="mt-4 text-base font-bold text-[var(--c-ink)]">
                    {item.title}
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-[var(--c-muted)]">
                    {item.desc}
                  </p>
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

function SnapshotStat({ label, value }) {
  return (
    <div className="rounded-xl border border-[var(--c-border)] bg-[var(--c-surface)] p-3">
      <p className="text-[11px] text-[var(--c-muted)]">{label}</p>
      <p className="mt-1 text-sm font-bold text-[var(--c-ink)]">{value}</p>
    </div>
  );
}
