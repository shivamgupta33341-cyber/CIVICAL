import {
  Activity,
  AlertTriangle,
  Camera,
  CheckCircle2,
  Download,
  FileCode2,
  Info,
  MapPin,
  Microscope,
  ShieldAlert,
} from "lucide-react";

function formatRatioPct(value) {
  if (value == null || Number.isNaN(Number(value))) return "N/A";
  const num = Number(value);
  return `${(num <= 1 ? num * 100 : num).toFixed(1)}%`;
}

function getElaLevel(ela) {
  if (ela.suspicion_level) return ela.suspicion_level;
  const cv = Number(ela.ela_spatial_cv ?? ela.patch_inconsistency ?? 0);
  const p95 = Number(ela.ela_p95 ?? ela.p95_residual ?? 0);
  if (cv >= 0.85) return "Elevated Variance";
  if (p95 >= 28) return "High Residual";
  return "Normal";
}

function getScoreClass(score) {
  if (score == null) return "uncertain";
  if (score >= 60) return "fake";
  if (score >= 35) return "uncertain";
  return "real";
}

export default function ForensicsPanel({
  forensics,
  originalPreviewUrl = null,
  title = "Forensic Toolkit Analysis",
  filename = "evidence",
}) {
  if (!forensics) return null;

  const ela = forensics.ela || {};
  const fft = forensics.fft || {};
  const noise = forensics.noise || {};
  const metadata = forensics.metadata || {};
  const indicators = forensics.indicators || [];
  const score = forensics.forensic_anomaly_score;
  const hasAiProvenance = Boolean(
    forensics.has_ai_provenance_marker || metadata.has_ai_provenance_marker
  );
  const exifEntries = Object.entries(metadata.exif || {});
  const textChunkEntries = Object.entries(metadata.text_chunks || {});
  const markers = metadata.detected_software_markers || [];
  const totalExifCount = metadata.total_exif_tags ?? exifEntries.length;

  const elaMean = ela.ela_mean ?? ela.mean_residual ?? "N/A";
  const elaP95 = ela.ela_p95 ?? ela.p95_residual ?? "N/A";
  const elaCv = ela.ela_spatial_cv ?? ela.patch_inconsistency ?? "N/A";
  const elaSrc = ela.ela_image || ela.ela_heatmap || null;

  const fftSrc = fft.fft_spectrum || fft.fft_image || null;
  const fftHigh = formatRatioPct(fft.high_freq_ratio);
  const fftMid = formatRatioPct(fft.mid_freq_ratio);
  const fftPeak = fft.high_freq_peak_ratio ?? fft.azimuthal_spike ?? "N/A";

  const noiseSigma = noise.noise_residual_std ?? noise.noise_std ?? "N/A";
  const noiseCv = noise.noise_block_cv ?? noise.noise_inconsistency ?? "N/A";
  const sharpnessLap = noise.laplacian_variance ?? noise.sharpness_laplacian ?? "N/A";

  function downloadDataUrl(dataUrl, suffix) {
    if (!dataUrl) return;
    const link = document.createElement("a");
    const stem = (filename || "evidence").replace(/\.[^.]+$/, "");
    link.href = dataUrl;
    link.download = `${stem}_${suffix}.jpg`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  function exportJsonReport() {
    const payload = {
      exported_at: new Date().toISOString(),
      filename,
      forensic_anomaly_score: score,
      has_ai_provenance_marker: hasAiProvenance,
      metadata,
      noise,
      ela: { ...ela, ela_image: undefined, ela_heatmap: undefined },
      fft: { ...fft, fft_image: undefined, fft_spectrum: undefined },
      indicators,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stem = (filename || "evidence").replace(/\.[^.]+$/, "");
    link.href = url;
    link.download = `${stem}_forensics.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  const scoreCls = getScoreClass(score);

  return (
    <div className="forensics-panel">
      <div className="forensics-header">
        <div className="forensics-title-wrap">
          <div className="section-kicker">
            <Microscope size={14} /> Signal & Provenance Inspection
          </div>
          <h3>{title}</h3>
          <p className="muted-caption">
            Model-agnostic Error Level Analysis (ELA), 2D FFT spectrum, sensor noise profile, and SubIFD/XMP audit.
          </p>
        </div>

        <div className="forensics-header-actions">
          <button
            type="button"
            className="ghost-btn small-btn"
            onClick={exportJsonReport}
          >
            <Download size={14} /> Export JSON
          </button>
          <div className={`forensic-score-pill ${scoreCls}`}>
            <span>Anomaly Index</span>
            <strong>{score != null ? `${score}%` : "N/A"}</strong>
          </div>
        </div>
      </div>

      {hasAiProvenance && (
        <div className="provenance-banner">
          <ShieldAlert size={18} />
          <div>
            <strong>AI Provenance Marker Detected in File Header / Chunks:</strong>{" "}
            {(markers.length > 0 ? markers : ["Generative Signature"]).join(", ")}
          </div>
        </div>
      )}

      {!hasAiProvenance && metadata.has_camera_exif && (
        <div className="camera-provenance-banner">
          <Camera size={18} />
          <div>
            <strong>Camera Hardware EXIF Verified:</strong>{" "}
            {[metadata.exif?.Make, metadata.exif?.Model, metadata.exif?.LensModel]
              .filter(Boolean)
              .join(" · ") || "Hardware capture metadata present"}
          </div>
        </div>
      )}

      <div className={`forensic-visuals-grid ${originalPreviewUrl ? "three-up" : "two-up"}`}>
        {originalPreviewUrl && (
          <div className="forensic-img-card">
            <div className="forensic-img-head">
              <span>Inspected Source</span>
              <span className="tag-badge">
                {metadata.width || "?"} × {metadata.height || "?"}
              </span>
            </div>
            <img src={originalPreviewUrl} alt="Original inspected photo" />
            <p className="forensic-caption">
              {metadata.format || "IMAGE"} · {metadata.mode || "RGB"} ·{" "}
              {metadata.file_size_kb != null ? `${metadata.file_size_kb} KB` : ""}
            </p>
          </div>
        )}

        {elaSrc && (
          <div className="forensic-img-card">
            <div className="forensic-img-head">
              <span>Error Level Analysis (ELA)</span>
              <div className="forensic-head-right">
                <span className="tag-badge">{getElaLevel(ela)}</span>
                <button
                  type="button"
                  className="icon-chip-btn"
                  title="Download ELA Map"
                  onClick={() => downloadDataUrl(elaSrc, "ela")}
                >
                  <Download size={13} />
                </button>
              </div>
            </div>
            <img src={elaSrc} alt="Error Level Analysis map" />
            <p className="forensic-caption">
              Mean residual: <strong>{elaMean}</strong> · P95: <strong>{elaP95}</strong> · Spatial CV:{" "}
              <strong>{elaCv}</strong>
            </p>
          </div>
        )}

        {fftSrc && (
          <div className="forensic-img-card">
            <div className="forensic-img-head">
              <span>2D FFT Frequency Spectrum</span>
              <div className="forensic-head-right">
                <span className="tag-badge">HF {fftHigh}</span>
                <button
                  type="button"
                  className="icon-chip-btn"
                  title="Download FFT Spectrum"
                  onClick={() => downloadDataUrl(fftSrc, "fft")}
                >
                  <Download size={13} />
                </button>
              </div>
            </div>
            <img src={fftSrc} alt="2D FFT spectrum" />
            <p className="forensic-caption">
              High-freq energy: <strong>{fftHigh}</strong> · Mid-freq:{" "}
              <strong>{fftMid}</strong> · HF peak spike: <strong>{fftPeak}</strong>
            </p>
          </div>
        )}
      </div>

      <div className="forensic-metrics-grid">
        <div className="forensic-stat">
          <span className="stat-label-icon">
            <Activity size={13} /> Sensor Noise Sigma
          </span>
          <strong>{noiseSigma}</strong>
          <small>Patch CV: {noiseCv}</small>
        </div>

        <div className="forensic-stat">
          <span className="stat-label-icon">
            <Microscope size={13} /> Sharpness (Laplacian)
          </span>
          <strong>{sharpnessLap}</strong>
          <small>
            Resolution:{" "}
            {metadata.width ? `${metadata.width} × ${metadata.height}` : "Unknown"}
          </small>
        </div>

        <div className="forensic-stat">
          <span className="stat-label-icon">
            <Camera size={13} /> EXIF / Camera Tags
          </span>
          <strong>
            {metadata.has_exif ? `${totalExifCount} tags found` : "Stripped / None"}
          </strong>
          <small>
            {metadata.exif?.Make || metadata.exif?.Model
              ? `${metadata.exif?.Make || ""} ${metadata.exif?.Model || ""}`.trim()
              : metadata.has_exif
              ? "Generic metadata only"
              : "No camera hardware EXIF"}
          </small>
        </div>

        <div className="forensic-stat">
          <span className="stat-label-icon">
            <MapPin size={13} /> GPS & ICC Profile
          </span>
          <strong className={metadata.has_gps ? "risk-text" : ""}>
            {metadata.has_gps ? "GPS Exposed" : "No GPS"}
          </strong>
          <small>
            {metadata.has_icc_profile ? "ICC Profile Embedded" : "No ICC"} ·{" "}
            {metadata.file_size_kb != null ? `${metadata.file_size_kb} KB` : ""}
          </small>
        </div>
      </div>

      {(exifEntries.length > 0 || textChunkEntries.length > 0 || markers.length > 0) && (
        <div className="forensic-meta-card">
          <div className="meta-card-title">
            <FileCode2 size={15} /> Complete Metadata, SubIFD EXIF & Chunk Signatures
          </div>

          {markers.length > 0 && (
            <div className="marker-chips">
              {markers.map((marker) => (
                <span key={marker} className="marker-chip">
                  {marker}
                </span>
              ))}
            </div>
          )}

          {exifEntries.length > 0 && (
            <div className="meta-kv-section">
              <div className="meta-sublabel">EXIF & SubIFD Telemetry ({exifEntries.length} fields)</div>
              <div className="meta-kv-grid">
                {exifEntries.map(([key, val]) => (
                  <div key={key} className="meta-kv-item">
                    <span>{key}</span>
                    <strong title={String(val)}>{String(val)}</strong>
                  </div>
                ))}
              </div>
            </div>
          )}

          {textChunkEntries.length > 0 && (
            <div className="meta-kv-section">
              <div className="meta-sublabel">
                Embedded Text / XMP / PNG Chunks ({textChunkEntries.length})
              </div>
              <div className="meta-kv-grid">
                {textChunkEntries.map(([key, val]) => (
                  <div key={key} className="meta-kv-item chunk-item">
                    <span>{key}</span>
                    <strong title={String(val)}>{String(val)}</strong>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {indicators.length > 0 && (
        <div className="forensic-indicators">
          <div className="meta-card-title">
            {score >= 50 ? <AlertTriangle size={15} /> : <CheckCircle2 size={15} />}{" "}
            Forensic Evidence Breakdown
          </div>
          <ul>
            {indicators.map((item, idx) => {
              if (item && typeof item === "object") {
                const sev = String(item.severity || "info").toLowerCase();
                return (
                  <li key={idx} className="forensic-indicator-row">
                    <span className={`indicator-sev ${sev}`}>{sev}</span>
                    <span>
                      <strong>{item.signal || "Signal"}:</strong>{" "}
                      {item.detail || JSON.stringify(item)}
                    </span>
                  </li>
                );
              }
              return <li key={idx}>{String(item)}</li>;
            })}
          </ul>
        </div>
      )}

      {forensics.note && (
        <p className="forensic-footnote">
          <Info size={13} /> {forensics.note}
        </p>
      )}
    </div>
  );
}
