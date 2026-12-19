import { useEffect, useState } from "react";
import {
  FileCode2,
  Link2,
  Microscope,
  Shield,
  Sparkles,
  Upload,
} from "lucide-react";
import { formatTimestamp } from "./api";
import { runForensicsInspection } from "./forensicsApi";
import ForensicsPanel from "./ForensicsPanel";

export default function ForensicsSection({
  sharedFile,
  sharedImageUrl = "",
  sharedForensics,
  onScanSaved,
  onSendToPrivacy = null,
}) {
  const [sourceMode, setSourceMode] = useState("upload");
  const [manualFile, setManualFile] = useState(null);
  const [manualUrl, setManualUrl] = useState(null);
  const [fileObjectUrl, setFileObjectUrl] = useState(null);
  const [localResult, setLocalResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const activeFile = manualFile || sharedFile || null;
  const activeUrl = manualUrl !== null ? manualUrl : sharedImageUrl || "";
  const activeTargetKey = sourceMode === "url" ? activeUrl.trim() : activeFile?.name || "";
  const activeForensics =
    localResult && localResult.targetKey === activeTargetKey
      ? localResult.data
      : !manualFile
      ? sharedForensics
      : null;

  useEffect(() => {
    if (!activeFile || sourceMode !== "upload") return undefined;
    const objUrl = URL.createObjectURL(activeFile);
    const t = Promise.resolve().then(() => setFileObjectUrl(objUrl));
    return () => {
      void t;
      URL.revokeObjectURL(objUrl);
    };
  }, [activeFile, sourceMode]);

  const previewUrl =
    sourceMode === "url" ? activeUrl.trim() || null : activeFile ? fileObjectUrl : null;

  function handleSelectFile(nextFile) {
    if (!nextFile) return;
    setSourceMode("upload");
    setManualFile(nextFile);
    setLocalResult(null);
    setError(null);
  }

  function handleUseShared() {
    setManualFile(null);
    setManualUrl(null);
    setLocalResult(null);
    setError(null);
    setSourceMode(sharedFile ? "upload" : "url");
  }

  async function handleInspect(e) {
    e?.preventDefault();
    if (sourceMode === "upload" && !activeFile) {
      setError("Please select an image first.");
      return;
    }
    if (sourceMode === "url" && !activeUrl.trim()) {
      setError("Please paste an image URL first.");
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const data = await runForensicsInspection({
        file: sourceMode === "upload" ? activeFile : null,
        url: sourceMode === "url" ? activeUrl.trim() : "",
        saveHistory: true,
      });
      setLocalResult({
        targetKey: activeTargetKey,
        data,
      });
      onScanSaved?.();
    } catch (err) {
      setError(err.message || "Forensic inspection failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="section-stack">
      <div className="panel">
        <div className="section-intro">
          <div>
            <div className="section-kicker">
              <Microscope size={14} /> Neural-Free Signal Verification
            </div>
            <h2>Forensic Toolkit (ELA + 2D FFT + Noise + Metadata)</h2>
            <p>
              Model-agnostic pixel & header forensics built for non-face photos, editing traces,
              diffusion parameters, and SubIFD camera authentication — even when AI faces are absent.
            </p>
          </div>
          <div className="intro-actions">
            {manualFile && sharedFile && manualFile !== sharedFile && (
              <button
                type="button"
                className="ghost-btn"
                onClick={handleUseShared}
              >
                <Sparkles size={14} /> Load Latest Check Image ({sharedFile.name})
              </button>
            )}
            {activeFile && onSendToPrivacy && (
              <button
                type="button"
                className="ghost-btn"
                onClick={() => onSendToPrivacy(activeFile)}
              >
                <Shield size={14} /> Open in Privacy Stripper
              </button>
            )}
          </div>
        </div>

        <form onSubmit={handleInspect} className="forensics-upload-form">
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
              <Link2 size={14} /> Inspect by URL
            </button>
          </div>

          {sourceMode === "upload" ? (
            <label className="upload-zone compact">
              <input
                type="file"
                accept="image/png,image/jpeg,image/webp"
                onChange={(e) => handleSelectFile(e.target.files?.[0] || null)}
              />
              <div className="upload-zone-body">
                {previewUrl ? (
                  <img
                    src={previewUrl}
                    alt="Selected forensic target"
                    className="mini-upload-thumb"
                  />
                ) : (
                  <div className="upload-icon-circle">
                    <FileCode2 size={20} />
                  </div>
                )}
                <div className="upload-zone-text">
                  <strong>
                    {activeFile
                      ? activeFile.name
                      : "Choose JPG, PNG, or WEBP image for forensic scan"}
                  </strong>
                  <span>
                    {activeFile
                      ? `${Math.round(activeFile.size / 1024)} KB · Raw bytes preserved up to 4.2 MB for exact EXIF/XMP parsing`
                      : "Generates Error Level Analysis map, 2D FFT frequency spectrum, noise sigma, and full EXIF chunks"}
                  </span>
                </div>
              </div>
            </label>
          ) : (
            <div className="url-input-row">
              <input
                type="url"
                className="text-input"
                placeholder="https://example.com/photo.jpg"
                value={activeUrl}
                onChange={(e) => {
                  setManualUrl(e.target.value);
                  setLocalResult(null);
                  setError(null);
                }}
              />
            </div>
          )}

          <button type="submit" className="primary-btn" disabled={loading}>
            <Microscope size={16} />
            {loading ? "Computing ELA, FFT & Metadata Audit..." : "Run Forensic Inspection"}
          </button>
        </form>

        {error && <div className="error-box">{error}</div>}
      </div>

      {activeForensics && (
        <div className="panel">
          {localResult?.data?.evidence_sha256 && (
            <div className="evidence-strip">
              <span>
                Evidence SHA-256:{" "}
                <strong className="mono">{localResult.data.evidence_sha256}</strong>
              </span>
              <span>Scanned: {formatTimestamp(localResult.data.analyzed_at_utc)}</span>
            </div>
          )}
          <ForensicsPanel
            forensics={activeForensics}
            originalPreviewUrl={previewUrl}
            filename={
              localResult?.data?.filename || activeFile?.name || "evidence"
            }
          />
        </div>
      )}
    </section>
  );
}
