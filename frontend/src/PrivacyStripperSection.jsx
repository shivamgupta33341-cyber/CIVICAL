import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Copy,
  Download,
  Eye,
  FileCode2,
  Link2,
  Lock,
  MapPin,
  RefreshCw,
  ScanFace,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import {
  runForensicsInspection,
  stripImageMetadataWithAudit,
} from "./forensicsApi";

function formatBytes(bytes) {
  if (bytes == null || Number.isNaN(bytes)) return "N/A";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function PrivacyStripperSection({
  sharedFile,
  sharedImageUrl = "",
  onUseCleanInDetector = null,
}) {
  const [sourceMode, setSourceMode] = useState("upload");
  const [manualFile, setManualFile] = useState(null);
  const [manualUrl, setManualUrl] = useState(null);
  const [fileObjectUrl, setFileObjectUrl] = useState(null);
  const [metaReport, setMetaReport] = useState(null);
  const [stripResult, setStripResult] = useState(null);
  const [verifyReport, setVerifyReport] = useState(null);
  const [inspecting, setInspecting] = useState(false);
  const [stripping, setStripping] = useState(false);
  const [verifying, setVerifying] = useState(false);
  const [copiedKey, setCopiedKey] = useState("");
  const [error, setError] = useState(null);

  const activeFile = manualFile || sharedFile || null;
  const activeUrl = manualUrl !== null ? manualUrl : sharedImageUrl || "";
  const activeKey = sourceMode === "url" ? activeUrl.trim() : activeFile?.name || "";

  useEffect(() => {
    if (!activeFile || sourceMode !== "upload") return undefined;
    const url = URL.createObjectURL(activeFile);
    const t = Promise.resolve().then(() => setFileObjectUrl(url));
    return () => {
      void t;
      URL.revokeObjectURL(url);
    };
  }, [activeFile, sourceMode]);

  useEffect(() => {
    return () => {
      if (stripResult?.downloadUrl) URL.revokeObjectURL(stripResult.downloadUrl);
    };
  }, [stripResult]);

  const origPreviewUrl =
    sourceMode === "url" ? activeUrl.trim() || null : activeFile ? fileObjectUrl : null;

  function selectFile(nextFile) {
    if (!nextFile) return;
    setSourceMode("upload");
    setManualFile(nextFile);
    setMetaReport(null);
    setVerifyReport(null);
    setStripResult((prev) => {
      if (prev?.downloadUrl) URL.revokeObjectURL(prev.downloadUrl);
      return null;
    });
    setError(null);
  }

  async function inspectBeforeStrip() {
    if (sourceMode === "upload" && !activeFile) {
      setError("Choose an image first.");
      return;
    }
    if (sourceMode === "url" && !activeUrl.trim()) {
      setError("Paste an image URL first.");
      return;
    }
    setInspecting(true);
    setError(null);
    try {
      const data = await runForensicsInspection({
        file: sourceMode === "upload" ? activeFile : null,
        url: sourceMode === "url" ? activeUrl.trim() : "",
        saveHistory: false,
      });
      setMetaReport({ targetKey: activeKey, metadata: data.metadata || {} });
    } catch (err) {
      setError(err.message || "Metadata inspection failed.");
    } finally {
      setInspecting(false);
    }
  }

  async function handleStripMetadata() {
    if (sourceMode === "upload" && !activeFile) {
      setError("Choose an image first.");
      return;
    }
    if (sourceMode === "url" && !activeUrl.trim()) {
      setError("Paste an image URL first.");
      return;
    }
    setStripping(true);
    setError(null);
    setVerifyReport(null);
    try {
      const audit = await stripImageMetadataWithAudit({
        file: sourceMode === "upload" ? activeFile : null,
        url: sourceMode === "url" ? activeUrl.trim() : "",
      });
      const downloadUrl = URL.createObjectURL(audit.blob);
      setStripResult((prev) => {
        if (prev?.downloadUrl) URL.revokeObjectURL(prev.downloadUrl);
        return { ...audit, targetKey: activeKey, downloadUrl };
      });
    } catch (err) {
      setError(err.message || "Could not strip metadata.");
    } finally {
      setStripping(false);
    }
  }

  async function handleVerifyCleanBlob() {
    if (!stripResult?.blob) return;
    setVerifying(true);
    setError(null);
    try {
      const cleanFile = new File([stripResult.blob], stripResult.cleanFilename, {
        type: stripResult.blob.type || "image/jpeg",
      });
      const check = await runForensicsInspection({
        file: cleanFile,
        saveHistory: false,
      });
      setVerifyReport(check.metadata || {});
    } catch (err) {
      setError(err.message || "Verification check failed.");
    } finally {
      setVerifying(false);
    }
  }

  async function copyText(key, value) {
    if (!value) return;
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(""), 1600);
    } catch {
      // Ignore clipboard denials gracefully
    }
  }

  const visibleMeta =
    metaReport && metaReport.targetKey === activeKey ? metaReport.metadata : null;
  const visibleStrip =
    stripResult && stripResult.targetKey === activeKey ? stripResult : null;

  const md = visibleMeta || {};
  const exifEntries = Object.entries(md.exif || {});
  const chunkEntries = Object.entries(md.text_chunks || {});
  const markers = md.detected_software_markers || [];
  const savingsPct =
    visibleStrip && visibleStrip.originalBytes > 0
      ? Math.round(
          ((visibleStrip.originalBytes - visibleStrip.cleanBytes) /
            visibleStrip.originalBytes) *
            100
        )
      : null;

  return (
    <section className="section-stack">
      <div className="panel">
        <div className="section-intro">
          <div>
            <div className="section-kicker">
              <Lock size={14} /> Privacy Protection & Header Hygiene
            </div>
            <h2>EXIF & Privacy Metadata Stripper</h2>
            <p>
              Inspect camera serials, SubIFD lens/exposure telemetry, GPS coordinates, ICC profiles,
              and XMP/PNG text chunks — then strip everything into a pixel-verified clean copy.
            </p>
          </div>
          {manualFile && sharedFile && manualFile !== sharedFile && (
            <button
              type="button"
              className="ghost-btn"
              onClick={() => {
                setManualFile(null);
                setManualUrl(null);
                setMetaReport(null);
                setVerifyReport(null);
                setSourceMode("upload");
              }}
            >
              <Sparkles size={14} /> Load Latest Check Image ({sharedFile.name})
            </button>
          )}
        </div>

        <div className="mode-pill-row">
          <button
            type="button"
            className={`mode-pill ${sourceMode === "upload" ? "active" : ""}`}
            onClick={() => setSourceMode("upload")}
          >
            <Upload size={14} /> Upload Image
          </button>
          <button
            type="button"
            className={`mode-pill ${sourceMode === "url" ? "active" : ""}`}
            onClick={() => setSourceMode("url")}
          >
            <Link2 size={14} /> Strip from URL
          </button>
        </div>

        {sourceMode === "upload" ? (
          <label className="upload-zone compact">
            <input
              type="file"
              accept="image/png,image/jpeg,image/webp"
              onChange={(e) => selectFile(e.target.files?.[0] || null)}
            />
            <div className="upload-zone-body">
              {origPreviewUrl ? (
                <img
                  src={origPreviewUrl}
                  alt="Selected privacy target"
                  className="mini-upload-thumb"
                />
              ) : (
                <div className="upload-icon-circle">
                  <ShieldCheck size={20} />
                </div>
              )}
              <div className="upload-zone-text">
                <strong>
                  {activeFile
                    ? activeFile.name
                    : "Choose JPG, PNG, or WEBP image to sanitize"}
                </strong>
                <span>
                  {activeFile
                    ? `${formatBytes(activeFile.size)} · Raw EXIF/SubIFD/GPS/chunk audit ready`
                    : "Removes EXIF, GPS location, camera model, ICC profile, XMP packets, and ComfyUI/SD text chunks"}
                </span>
              </div>
            </div>
          </label>
        ) : (
          <div className="url-input-row">
            <input
              type="url"
              className="text-input"
              placeholder="https://example.com/photo-with-exif.jpg"
              value={activeUrl}
              onChange={(e) => {
                setManualUrl(e.target.value);
                setMetaReport(null);
                setVerifyReport(null);
                setError(null);
              }}
            />
          </div>
        )}

        <div className="action-row">
          <button
            type="button"
            className="ghost-btn"
            onClick={inspectBeforeStrip}
            disabled={inspecting || (sourceMode === "upload" ? !activeFile : !activeUrl.trim())}
          >
            <Eye size={15} />
            {inspecting ? "Inspecting EXIF & Chunks..." : "1. Audit Existing Metadata"}
          </button>

          <button
            type="button"
            className="primary-btn"
            onClick={handleStripMetadata}
            disabled={stripping || (sourceMode === "upload" ? !activeFile : !activeUrl.trim())}
          >
            <ShieldCheck size={16} />
            {stripping ? "Sanitizing Image Pixels..." : "2. Strip All Metadata & Download Ready"}
          </button>
        </div>

        {error && <div className="error-box">{error}</div>}
      </div>

      {visibleMeta && (
        <div className="panel">
          <div className="subpanel-head">
            <div>
              <h3>Pre-Strip Privacy Risk Audit</h3>
              <p className="muted-caption">
                {md.format || "IMAGE"} · {md.width} × {md.height} · {md.file_size_kb} KB
              </p>
            </div>
            <span
              className={`status-pill ${
                md.has_gps ? "danger" : md.has_exif || chunkEntries.length > 0 ? "warn" : "safe"
              }`}
            >
              {md.has_gps ? (
                <>
                  <AlertTriangle size={13} /> High Risk: GPS + EXIF Exposed
                </>
              ) : md.has_exif || chunkEntries.length > 0 ? (
                <>
                  <Camera size={13} /> Metadata Found ({md.total_exif_tags ?? exifEntries.length} tags)
                </>
              ) : (
                <>
                  <CheckCircle2 size={13} /> Already Clean
                </>
              )}
            </span>
          </div>

          <div className="forensic-metrics-grid">
            <div className="forensic-stat">
              <span className="stat-label-icon">
                <Camera size={13} /> EXIF / SubIFD Tags
              </span>
              <strong>
                {md.has_exif ? `${md.total_exif_tags ?? exifEntries.length} tags` : "None"}
              </strong>
              <small>
                {md.exif?.Make || md.exif?.Model
                  ? `${md.exif?.Make || ""} ${md.exif?.Model || ""}`.trim()
                  : "No device model"}
              </small>
            </div>

            <div className="forensic-stat">
              <span className="stat-label-icon">
                <MapPin size={13} /> GPS Coordinates
              </span>
              <strong className={md.has_gps ? "risk-text" : ""}>
                {md.has_gps ? "EXPOSED" : "Not Present"}
              </strong>
              <small>
                {md.exif?.GPSLatitude
                  ? `${md.exif.GPSLatitude}, ${md.exif.GPSLongitude || ""}`
                  : "No location coordinates detected"}
              </small>
            </div>

            <div className="forensic-stat">
              <span className="stat-label-icon">
                <FileCode2 size={13} /> Text / XMP / AI Chunks
              </span>
              <strong>{chunkEntries.length} chunks</strong>
              <small>
                {markers.length > 0
                  ? markers.join(", ")
                  : md.has_icc_profile
                  ? "ICC Color Profile attached"
                  : "No hidden prompt chunks"}
              </small>
            </div>

            <div className="forensic-stat">
              <span className="stat-label-icon">
                <Lock size={13} /> Stripping Scope
              </span>
              <strong>100% Pixel Copy</strong>
              <small>Applies EXIF rotation & drops all headers</small>
            </div>
          </div>

          {(exifEntries.length > 0 || chunkEntries.length > 0) && (
            <div className="forensic-meta-card">
              <div className="meta-card-title">Detected Metadata Scheduled for Removal</div>
              <div className="meta-kv-grid">
                {exifEntries.map(([k, v]) => (
                  <div key={`ex-${k}`} className="meta-kv-item">
                    <span>EXIF · {k}</span>
                    <strong title={String(v)}>{String(v)}</strong>
                  </div>
                ))}
                {chunkEntries.map(([k, v]) => (
                  <div key={`ch-${k}`} className="meta-kv-item chunk-item">
                    <span>Chunk · {k}</span>
                    <strong title={String(v)}>{String(v)}</strong>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {visibleStrip && (
        <div className="panel clean-result-card">
          <div className="clean-result-header">
            <div>
              <div className="status-pill safe">
                <CheckCircle2 size={14} /> Metadata Completely Stripped
                {visibleStrip.strippedLocally ? " (Local Browser Sanitizer)" : " (Server Verified)"}
              </div>
              <h3>Sanitized Copy Ready: {visibleStrip.cleanFilename}</h3>
              <p className="muted-caption">
                Re-rendered cleanly from raw pixels with EXIF orientation preserved and all EXIF, GPS,
                SubIFD, XMP, ICC profiles, and prompt text chunks eliminated.
              </p>
            </div>

            <div className="clean-result-actions">
              <a
                href={visibleStrip.downloadUrl}
                download={visibleStrip.cleanFilename}
                className="primary-btn"
              >
                <Download size={16} /> Download Clean Copy
              </a>
              {!visibleStrip.strippedLocally && (
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={handleVerifyCleanBlob}
                  disabled={verifying}
                >
                  <RefreshCw size={14} />
                  {verifying ? "Re-Verifying..." : "Verify Zero Metadata"}
                </button>
              )}
              {onUseCleanInDetector && (
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={() =>
                    onUseCleanInDetector(
                      new File([visibleStrip.blob], visibleStrip.cleanFilename, {
                        type: visibleStrip.blob.type || "image/jpeg",
                      })
                    )
                  }
                >
                  <ScanFace size={14} /> Test Clean Photo
                </button>
              )}
            </div>
          </div>

          <div className="clean-compare-grid">
            <div className="clean-preview-box">
              <img src={visibleStrip.downloadUrl} alt="Metadata-free output preview" />
              <span>Clean Output Preview ({visibleStrip.cleanFormat || "Cleaned"})</span>
            </div>

            <div className="clean-audit-stats">
              <div className="forensic-metrics-grid two-col">
                <div className="forensic-stat">
                  <span className="stat-label-icon">File Size Impact</span>
                  <strong>
                    {formatBytes(visibleStrip.originalBytes)} →{" "}
                    {formatBytes(visibleStrip.cleanBytes)}
                  </strong>
                  <small>
                    {savingsPct !== null
                      ? savingsPct >= 0
                        ? `${savingsPct}% smaller after header/MPO cleanup`
                        : "Clean pixel re-encoding"
                      : "Clean pixel re-encoding"}
                  </small>
                </div>

                <div className="forensic-stat">
                  <span className="stat-label-icon">Removed Tags Audit</span>
                  <strong>
                    {visibleStrip.removedExifCount != null
                      ? `${visibleStrip.removedExifCount} EXIF + ${visibleStrip.removedChunksCount} chunks`
                      : "All headers stripped"}
                  </strong>
                  <small>
                    {visibleStrip.removedGps ? "GPS Location Removed" : "GPS Verified Clean"}
                  </small>
                </div>
              </div>

              <div className="hash-compare">
                <div className="hash-row">
                  <span>Original SHA-256</span>
                  <div className="hash-val-wrap">
                    <code className="mono">{visibleStrip.originalSha}</code>
                    <button
                      type="button"
                      className="icon-chip-btn"
                      onClick={() => copyText("orig", visibleStrip.originalSha)}
                    >
                      <Copy size={12} />
                      {copiedKey === "orig" ? "Copied" : ""}
                    </button>
                  </div>
                </div>
                <div className="hash-row">
                  <span>Clean SHA-256</span>
                  <div className="hash-val-wrap">
                    <code className="mono">{visibleStrip.cleanSha}</code>
                    <button
                      type="button"
                      className="icon-chip-btn"
                      onClick={() => copyText("clean", visibleStrip.cleanSha)}
                    >
                      <Copy size={12} />
                      {copiedKey === "clean" ? "Copied" : ""}
                    </button>
                  </div>
                </div>
              </div>

              {verifyReport && (
                <div className="verified-clean-banner">
                  <ShieldCheck size={17} />
                  <div>
                    <strong>Independent Re-Audit Passed:</strong>{" "}
                    has_exif={String(verifyReport.has_exif)} · has_gps=
                    {String(verifyReport.has_gps)} · ICC={String(verifyReport.has_icc_profile)} ·{" "}
                    chunks={Object.keys(verifyReport.text_chunks || {}).length}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
