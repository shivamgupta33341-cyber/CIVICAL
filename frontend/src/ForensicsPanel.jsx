import { useState } from "react";
import { getApiBase, prepareImageForUpload, readApiError } from "./api.js";
import CompareSlider from "./CompareSlider.jsx";

export default function ForensicsPanel({ forensics, sourceFile = null }) {
  const [stripping, setStripping] = useState(false);
  const [stripInfo, setStripInfo] = useState(null);
  const [stripError, setStripError] = useState("");

  if (!forensics) return null;

  const { ela, fft, noise, metadata, indicators, forensic_anomaly_score, note } = forensics;

  const severityClasses = {
    high: "v-card-fake",
    medium: "v-card-warn",
    low: "border-[var(--c-border-strong)] bg-[var(--c-surface)] text-[var(--c-ink)]",
    info: "v-card-real",
  };

  async function handleStripMetadata() {
    if (!sourceFile || stripping) return;
    setStripping(true);
    setStripError("");
    setStripInfo(null);

    try {
      const uploadFile = await prepareImageForUpload(sourceFile);
      const fd = new FormData();
      fd.append("file", uploadFile);

      const res = await fetch(`${getApiBase()}/api/forensics/strip-metadata`, {
        method: "POST",
        body: fd,
      });
      if (!res.ok) {
        throw new Error(await readApiError(res, "Failed to strip metadata"));
      }
      const cleanSha = res.headers.get("X-Clean-SHA256") || "";
      const disp = res.headers.get("Content-Disposition") || "";
      const match = disp.match(/filename="([^"]+)"/);
      const outName = match ? match[1] : `clean_${sourceFile.name}`;

      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = outName;
      a.click();
      URL.revokeObjectURL(url);
      setStripInfo({ filename: outName, cleanSha });
    } catch (err) {
      setStripError(err.message || "Metadata removal failed");
    } finally {
      setStripping(false);
    }
  }

  return (
    <div className="mt-8 rounded-3xl border border-[var(--c-border)] bg-[var(--c-surface)] p-5 md:p-7 shadow-[var(--c-shadow-sm)]">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--c-border)] pb-4">
        <div>
          <p className="text-xs font-bold tracking-widest text-[var(--c-accent-text)]">
            HUMAN-READABLE IMAGE FORENSICS
          </p>
          <h3 className="mt-1 font-editorial text-xl font-bold text-[var(--c-ink)]">
            Compression, Frequency & Metadata Check
          </h3>
          <p className="mt-1 text-xs text-[var(--c-muted)]">
            Helpful context for any photo — works even without a detectable face.
          </p>
        </div>

        <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] px-4 py-3 text-right">
          <p className="text-xs text-[var(--c-muted)]">Forensic Signal Index</p>
          <p className="text-2xl font-extrabold text-[var(--c-accent-text)]">
            {Number(forensic_anomaly_score ?? 0).toFixed(1)}%
          </p>
        </div>
      </div>

      {/* Forensic Indicators */}
      {Array.isArray(indicators) && indicators.length > 0 && (
        <div className="mt-5 grid gap-3 sm:grid-cols-2">
          {indicators.map((ind, idx) => (
            <div
              key={`${ind.signal}-${idx}`}
              className={`rounded-2xl border p-4 text-sm ${
                severityClasses[ind.severity] || severityClasses.info
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <strong className="font-semibold">{ind.signal}</strong>
                <span className="rounded-full border border-current/25 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider">
                  {ind.severity}
                </span>
              </div>
              <p className="mt-1.5 text-xs opacity-90 leading-relaxed">{ind.detail}</p>
            </div>
          ))}
        </div>
      )}

      {/* Visual Maps + Interactive ELA Comparison Slider */}
      <div className="mt-6 grid gap-5 lg:grid-cols-3">
        <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4">
          <p className="mb-3 text-center text-xs font-bold text-[var(--c-ink)]">
            Interactive ELA Compare (RGB ↔ Heatmap)
          </p>
          <CompareSlider
            beforeSrc={ela?.ela_image}
            afterSrc={ela?.ela_heatmap}
            beforeLabel="ELA RGB"
            afterLabel="Heatmap"
            alt="Error Level Analysis comparison"
          />
          <p className="mt-2 text-center text-[11px] text-[var(--c-muted)]">
            Mean {ela?.ela_mean} • Spatial CV {ela?.ela_spatial_cv}
          </p>
        </div>

        <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4 text-center">
          <p className="mb-3 text-xs font-bold text-[var(--c-ink)]">ELA Intensity Heatmap</p>
          {ela?.ela_heatmap ? (
            <img
              src={ela.ela_heatmap}
              alt="Error Level Analysis Heatmap"
              className="mx-auto aspect-square w-full max-w-[340px] rounded-2xl object-contain bg-neutral-900"
            />
          ) : (
            <p className="py-12 text-xs text-[var(--c-muted)]">ELA heatmap unavailable</p>
          )}
          <p className="mt-2.5 text-[11px] text-[var(--c-muted)]">
            Max {ela?.ela_max} • 95th pct {ela?.ela_p95}
          </p>
        </div>

        <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4 text-center">
          <p className="mb-3 text-xs font-bold text-[var(--c-ink)]">2D FFT Frequency Spectrum</p>
          {fft?.fft_spectrum ? (
            <img
              src={fft.fft_spectrum}
              alt="2D FFT Log Magnitude Spectrum"
              className="mx-auto aspect-square w-full max-w-[340px] rounded-2xl object-contain bg-neutral-900"
            />
          ) : (
            <p className="py-12 text-xs text-[var(--c-muted)]">FFT spectrum unavailable</p>
          )}
          <p className="mt-2.5 text-[11px] text-[var(--c-muted)]">
            HF Ratio {((fft?.high_freq_ratio ?? 0) * 100).toFixed(2)}% • Peak{" "}
            {fft?.high_freq_peak_ratio}
          </p>
        </div>
      </div>

      {/* Metrics & Metadata + Privacy EXIF Stripper */}
      <div className="mt-6 grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4">
          <h4 className="text-sm font-bold text-[var(--c-ink)]">Signal & Noise Metrics</h4>
          <dl className="mt-3 space-y-2 text-xs text-[var(--c-ink)]">
            <div className="flex justify-between border-b border-[var(--c-border)] pb-1.5">
              <dt className="text-[var(--c-muted)]">Low / Mid / High Freq Energy</dt>
              <dd className="font-medium">
                {((fft?.low_freq_ratio ?? 0) * 100).toFixed(1)}% /{" "}
                {((fft?.mid_freq_ratio ?? 0) * 100).toFixed(1)}% /{" "}
                {((fft?.high_freq_ratio ?? 0) * 100).toFixed(2)}%
              </dd>
            </div>
            <div className="flex justify-between border-b border-[var(--c-border)] pb-1.5">
              <dt className="text-[var(--c-muted)]">High-Freq Spectral Peak Ratio</dt>
              <dd className="font-medium">{fft?.high_freq_peak_ratio ?? "N/A"}</dd>
            </div>
            <div className="flex justify-between border-b border-[var(--c-border)] pb-1.5">
              <dt className="text-[var(--c-muted)]">Laplacian Sharpness Variance</dt>
              <dd className="font-medium">{noise?.laplacian_variance ?? "N/A"}</dd>
            </div>
            <div className="flex justify-between border-b border-[var(--c-border)] pb-1.5">
              <dt className="text-[var(--c-muted)]">Noise Residual Std / Block CV</dt>
              <dd className="font-medium">
                {noise?.noise_residual_std ?? "N/A"} / {noise?.noise_block_cv ?? "N/A"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[var(--c-muted)]">ELA Mean / Spatial CV</dt>
              <dd className="font-medium">
                {ela?.ela_mean ?? "N/A"} / {ela?.ela_spatial_cv ?? "N/A"}
              </dd>
            </div>
          </dl>
        </div>

        <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4 flex flex-col justify-between">
          <div>
            <h4 className="text-sm font-bold text-[var(--c-ink)]">EXIF & Privacy Metadata</h4>
            <dl className="mt-3 space-y-2 text-xs text-[var(--c-ink)]">
              <div className="flex justify-between border-b border-[var(--c-border)] pb-1.5">
                <dt className="text-[var(--c-muted)]">Format & Dimensions</dt>
                <dd className="font-medium">
                  {metadata?.format} • {metadata?.width}×{metadata?.height} ({metadata?.file_size_kb}{" "}
                  KB)
                </dd>
              </div>
              <div className="flex justify-between border-b border-[var(--c-border)] pb-1.5">
                <dt className="text-[var(--c-muted)]">EXIF Headers / GPS Tag</dt>
                <dd className="font-medium">
                  {metadata?.has_exif ? "Present" : "Absent"} /{" "}
                  {metadata?.has_gps ? "GPS Found" : "No GPS"}
                </dd>
              </div>
              <div className="flex justify-between border-b border-[var(--c-border)] pb-1.5">
                <dt className="text-[var(--c-muted)]">Software / AI Markers</dt>
                <dd className="max-w-[60%] text-right font-semibold text-[var(--c-accent-text)]">
                  {metadata?.detected_software_markers?.length
                    ? metadata.detected_software_markers.join(", ")
                    : "None detected"}
                </dd>
              </div>
              {metadata?.exif &&
                Object.entries(metadata.exif).slice(0, 3).map(([k, v]) => (
                  <div
                    key={k}
                    className="flex justify-between gap-3 border-b border-[var(--c-border)] pb-1.5"
                  >
                    <dt className="text-[var(--c-muted)]">{k}</dt>
                    <dd className="max-w-[65%] truncate text-right font-medium">{v}</dd>
                  </div>
                ))}
            </dl>
          </div>

          {sourceFile && (
            <div className="mt-4 border-t border-[var(--c-border)] pt-3">
              <button
                type="button"
                disabled={stripping}
                onClick={handleStripMetadata}
                className="w-full rounded-full border border-[var(--c-accent)] bg-[var(--c-surface)] px-4 py-2 text-xs font-bold text-[var(--c-accent-text)] hover:bg-[var(--c-accent-soft)] disabled:opacity-50"
              >
                {stripping
                  ? "Stripping EXIF / GPS / XMP..."
                  : "🛡 Download Privacy-Clean Image (Strip EXIF & GPS)"}
              </button>
              {stripInfo && (
                <p className="mt-2 text-[11px] v-text-real break-all">
                  Saved {stripInfo.filename} • Clean SHA-256: {stripInfo.cleanSha.slice(0, 24)}...
                </p>
              )}
              {stripError && <p className="mt-2 text-[11px] v-text-fake">{stripError}</p>}
            </div>
          )}
        </div>
      </div>

      {note && (
        <p className="mt-4 rounded-xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-3.5 text-xs leading-5 text-[var(--c-muted)]">
          {note}
        </p>
      )}
    </div>
  );
}
