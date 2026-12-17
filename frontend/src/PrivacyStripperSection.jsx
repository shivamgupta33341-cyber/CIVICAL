import { useEffect, useState } from "react";
import { getApiBase, prepareImageForUpload, readApiError } from "./api.js";

export default function PrivacyStripperSection({ sharedFile = null }) {
  const [file, setFile] = useState(sharedFile);
  const [metaReport, setMetaReport] = useState(null);
  const [loading, setLoading] = useState(false);
  const [stripping, setStripping] = useState(false);
  const [stripResult, setStripResult] = useState(null);
  const [error, setError] = useState("");

  async function inspectFile(targetFile) {
    if (!targetFile) return;
    setLoading(true);
    setError("");
    setStripResult(null);

    try {
      const uploadFile = await prepareImageForUpload(targetFile);
      const fd = new FormData();
      fd.append("file", uploadFile);
      fd.append("save_history", "false");

      const res = await fetch(`${getApiBase()}/api/forensics/analyze`, {
        method: "POST",
        body: fd,
      });
      if (!res.ok) throw new Error(await readApiError(res, "Metadata inspection failed."));
      const data = await res.json();
      setMetaReport(data);
    } catch (err) {
      setError(err.message || "Could not read image metadata.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (sharedFile && !file) {
      setFile(sharedFile);
      inspectFile(sharedFile);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sharedFile]);

  function chooseImage(selected) {
    if (!selected) return;
    setError("");
    setMetaReport(null);
    setStripResult(null);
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
    inspectFile(selected);
  }

  async function downloadCleanCopy() {
    if (!file || stripping) return;
    setStripping(true);
    setError("");
    setStripResult(null);

    try {
      const uploadFile = await prepareImageForUpload(file);
      const fd = new FormData();
      fd.append("file", uploadFile);

      const res = await fetch(`${getApiBase()}/api/forensics/strip-metadata`, {
        method: "POST",
        body: fd,
      });
      if (!res.ok) {
        throw new Error(await readApiError(res, "Metadata removal failed."));
      }

      const cleanSha = res.headers.get("X-Clean-SHA256") || "";
      const origSha = res.headers.get("X-Original-SHA256") || "";
      const disp = res.headers.get("Content-Disposition") || "";
      const match = disp.match(/filename="([^"]+)"/);
      const outName = match ? match[1] : `clean_${file.name}`;

      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = outName;
      a.click();
      URL.revokeObjectURL(url);

      setStripResult({
        filename: outName,
        cleanSha,
        origSha,
        cleanSizeKb: (blob.size / 1024).toFixed(1),
      });
    } catch (err) {
      setError(err.message || "Could not strip metadata.");
    } finally {
      setStripping(false);
    }
  }

  const md = metaReport?.metadata;

  return (
    <section className="mx-auto max-w-6xl px-5 py-8 text-[var(--c-ink)]">
      <div className="section-header-box">
        <div>
          <p className="section-kicker">PRIVACY & PROVENANCE</p>
          <h2>EXIF Inspector & Privacy Metadata Stripper</h2>
          <p>
            Inspect camera EXIF, GPS location flags, AI generator tags, and SHA-256 hashes — then
            download a privacy-clean image with all hidden metadata removed.
          </p>
        </div>

        {sharedFile && sharedFile !== file && (
          <button
            type="button"
            onClick={() => chooseImage(sharedFile)}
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
            if (!loading) chooseImage(e.dataTransfer.files[0]);
          }}
          className="upload-zone"
        >
          <div className="upload-icon">🛡</div>
          <h3>Select Image to Inspect & Clean</h3>
          <p>JPG, PNG, or WEBP • Orientation is preserved before stripping EXIF, GPS & XMP</p>

          <input
            id="privacy-upload"
            type="file"
            accept=".jpg,.jpeg,.png,.webp"
            className="hidden"
            onChange={(e) => {
              chooseImage(e.target.files[0]);
              e.target.value = "";
            }}
          />

          <label htmlFor="privacy-upload" className="upload-button">
            Choose Image
          </label>

          {file && (
            <p className="mt-4 break-all text-sm font-semibold text-[var(--c-ink)]">{file.name}</p>
          )}
        </div>

        {loading && (
          <p className="mt-5 text-center text-sm text-[var(--c-muted)]">
            Inspecting EXIF, PNG chunks, XMP, and SHA-256 hash...
          </p>
        )}

        {error && <div className="error-message">{error}</div>}

        {md && (
          <div className="mt-6 space-y-5">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <MetaStat label="Format" value={`${md.format} (${md.mode})`} />
              <MetaStat label="Resolution" value={`${md.width} × ${md.height}`} />
              <MetaStat
                label="EXIF Headers"
                value={md.has_exif ? "Present" : "None"}
                alert={md.has_exif}
              />
              <MetaStat
                label="GPS Coordinates"
                value={md.has_gps ? "⚠ Embedded GPS" : "Clean (No GPS)"}
                alert={md.has_gps}
              />
            </div>

            <div className="grid gap-5 md:grid-cols-2">
              <div className="h-subcard p-5">
                <h3 className="text-sm font-bold text-[var(--c-ink)]">
                  Detected Tags & AI Markers
                </h3>
                <div className="mt-3 space-y-2 text-xs">
                  <div className="flex justify-between border-b border-[var(--c-border)] pb-2">
                    <span className="text-[var(--c-muted)]">Software / AI Signatures</span>
                    <span className="font-semibold text-[var(--c-accent-text)] text-right">
                      {md.detected_software_markers?.length
                        ? md.detected_software_markers.join(", ")
                        : "None detected"}
                    </span>
                  </div>

                  {Object.keys(md.exif || {}).length === 0 ? (
                    <p className="text-[var(--c-muted)] py-2">No readable EXIF fields found.</p>
                  ) : (
                    Object.entries(md.exif).map(([k, v]) => (
                      <div
                        key={k}
                        className="flex justify-between gap-3 border-b border-[var(--c-border)] pb-1.5"
                      >
                        <span className="text-[var(--c-muted)]">{k}</span>
                        <span className="max-w-[65%] truncate font-medium text-right">{v}</span>
                      </div>
                    ))
                  )}
                </div>
              </div>

              <div className="h-subcard p-5 flex flex-col justify-between">
                <div>
                  <h3 className="text-sm font-bold text-[var(--c-ink)]">
                    SHA-256 Fingerprint & Scrubbing
                  </h3>
                  <p className="mt-2 text-xs text-[var(--c-muted)]">Original File SHA-256:</p>
                  <code className="mt-1 block break-all rounded-xl border border-[var(--c-border)] bg-[var(--c-surface)] p-2.5 text-[11px] text-[var(--c-muted)]">
                    {metaReport.evidence_sha256 || "N/A"}
                  </code>
                </div>

                <button
                  type="button"
                  disabled={stripping}
                  onClick={downloadCleanCopy}
                  className="analyze-button mt-5"
                >
                  {stripping
                    ? "Removing EXIF, GPS & XMP..."
                    : "🛡 Download Metadata-Free Clean Image"}
                </button>
              </div>
            </div>

            {stripResult && (
              <div className="v-card-real rounded-2xl border p-5 text-xs space-y-2">
                <p className="text-sm font-bold">
                  ✓ Downloaded Clean Image: {stripResult.filename} ({stripResult.cleanSizeKb} KB)
                </p>
                <p>
                  <strong>Clean SHA-256:</strong>{" "}
                  <code className="break-all">{stripResult.cleanSha}</code>
                </p>
                <p className="opacity-85">
                  All EXIF, GPS, XMP, and PNG text metadata tags were stripped via clean pixel
                  re-encoding.
                </p>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

function MetaStat({ label, value, alert = false }) {
  return (
    <div
      className={`rounded-2xl border p-4 ${
        alert ? "v-card-warn" : "border-[var(--c-border)] bg-[var(--c-surface-soft)]"
      }`}
    >
      <p className="text-xs opacity-80">{label}</p>
      <p className="mt-1 text-base font-bold">{value}</p>
    </div>
  );
}
