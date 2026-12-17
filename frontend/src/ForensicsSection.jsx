import { useEffect, useState } from "react";
import { getApiBase, prepareImageForUpload, readApiError } from "./api.js";
import ForensicsPanel from "./ForensicsPanel.jsx";

export default function ForensicsSection({
  sharedFile = null,
  sharedForensics = null,
  onScanSaved,
}) {
  const [file, setFile] = useState(sharedFile);
  const [forensics, setForensics] = useState(sharedForensics);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (sharedForensics) {
      setForensics(sharedForensics);
      if (sharedFile) setFile(sharedFile);
    } else if (sharedFile && !file) {
      setFile(sharedFile);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sharedFile, sharedForensics]);

  function handleSelect(selected) {
    if (!selected) return;
    setError("");
    setForensics(null);
    const allowed =
      ["image/jpeg", "image/png", "image/webp"].includes(selected.type) ||
      /\.(jpe?g|png|webp)$/i.test(selected.name);
    if (!allowed) {
      setError("Only JPG, PNG, and WEBP images are supported.");
      setFile(null);
      return;
    }
    if (selected.size > 10 * 1024 * 1024) {
      setError("Image size must be less than 10 MB.");
      setFile(null);
      return;
    }
    setFile(selected);
  }

  async function runForensics(targetOverride = null) {
    const target = targetOverride || file;
    if (!target || loading) return;
    setLoading(true);
    setError("");

    try {
      const uploadTarget = await prepareImageForUpload(target);
      const fd = new FormData();
      fd.append("file", uploadTarget);
      fd.append("save_history", "true");

      const res = await fetch(`${getApiBase()}/api/forensics/analyze`, {
        method: "POST",
        body: fd,
      });
      if (!res.ok) throw new Error(await readApiError(res, "Forensic analysis failed."));
      const data = await res.json();
      setForensics(data);
      onScanSaved?.();
    } catch (err) {
      setError(err.message || "Could not analyze image forensics.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="mx-auto max-w-6xl px-5 py-8 text-[var(--c-ink)]">
      <div className="section-header-box">
        <div>
          <p className="section-kicker">MODEL-AGNOSTIC FORENSICS</p>
          <h2>Forensic Toolkit (ELA & 2D FFT)</h2>
          <p>
            Analyze compression levels, frequency artifacts, and sensor noise on any photo,
            document, or AI illustration — even when no human face is present.
          </p>
        </div>

        {sharedFile && sharedFile !== file && (
          <button
            type="button"
            onClick={() => {
              setFile(sharedFile);
              runForensics(sharedFile);
            }}
            className="outline-button"
          >
            Load Active Image ({sharedFile.name})
          </button>
        )}
      </div>

      <div className="h-card p-6 md:p-8">
        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            if (!loading) handleSelect(e.dataTransfer.files[0]);
          }}
          className="upload-zone"
        >
          <div className="upload-icon">◈</div>
          <h3>Upload Any Image for Forensic Inspection</h3>
          <p>JPG, PNG, or WEBP • Works on portraits, scenes, screenshots, and AI art</p>

          <input
            id="forensics-upload"
            type="file"
            accept=".jpg,.jpeg,.png,.webp"
            className="hidden"
            disabled={loading}
            onChange={(e) => {
              handleSelect(e.target.files[0]);
              e.target.value = "";
            }}
          />

          <label htmlFor="forensics-upload" className="upload-button">
            Choose Image
          </label>

          {file && (
            <p className="mt-4 break-all text-sm font-semibold text-[var(--c-ink)]">{file.name}</p>
          )}
        </div>

        <button
          type="button"
          disabled={!file || loading}
          onClick={() => runForensics()}
          className="analyze-button"
        >
          {loading ? "Running ELA, FFT & Noise Analysis..." : "Run Forensic Inspection"}
        </button>

        {error && <div className="error-message">{error}</div>}
      </div>

      {forensics && (
        <div className="mt-6">
          {forensics.evidence_sha256 && (
            <div className="h-subcard mb-4 px-4 py-3 text-xs">
              <strong className="text-[var(--c-accent-text)]">Evidence SHA-256: </strong>
              <code className="break-all text-[var(--c-muted)]">{forensics.evidence_sha256}</code>
            </div>
          )}
          <ForensicsPanel forensics={forensics} sourceFile={file} />
        </div>
      )}
    </section>
  );
}
