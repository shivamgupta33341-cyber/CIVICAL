import { useState } from "react";
import {
  getApiBase,
  getVerdictStyle,
  prepareImageForUpload,
  readApiError,
} from "./api.js";
import { downloadBatchReport } from "./civicalReports.js";

export default function BatchDetector({ onScanSaved }) {
  const [files, setFiles] = useState([]);
  const [detector, setDetector] = useState("mtcnn");
  const [modelMode, setModelMode] = useState("ensemble");
  const [threshold, setThreshold] = useState(50);
  const [includeForensics, setIncludeForensics] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [verdictFilter, setVerdictFilter] = useState("all");

  function addFiles(fileList) {
    const incoming = Array.from(fileList || []).filter(
      (f) =>
        ["image/jpeg", "image/png", "image/webp"].includes(f.type) ||
        /\.(jpe?g|png|webp)$/i.test(f.name)
    );
    if (!incoming.length) {
      setError("Please select JPG, PNG, or WEBP image files.");
      return;
    }
    setError("");
    setResult(null);
    setFiles((prev) => [...prev, ...incoming].slice(0, 30));
  }

  async function runBatch() {
    if (!files.length || loading) return;
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const prepared = await Promise.all(
        files.map((f) => prepareImageForUpload(f, { maxBytes: 950_000, maxDim: 1280 }))
      );

      // Chunk uploads under 3 MB per request so cloud limits never reject multi-file batches.
      const chunks = [];
      let current = [];
      let currentBytes = 0;
      for (const f of prepared) {
        if (current.length > 0 && currentBytes + f.size > 2_800_000) {
          chunks.push(current);
          current = [];
          currentBytes = 0;
        }
        current.push(f);
        currentBytes += f.size;
      }
      if (current.length > 0) chunks.push(current);

      let merged = null;
      let nextIndex = 1;
      for (let i = 0; i < chunks.length; i += 1) {
        const formData = new FormData();
        chunks[i].forEach((f) => formData.append("files", f));
        formData.append("detector", detector);
        formData.append("model_mode", modelMode);
        formData.append("threshold", String(threshold));
        formData.append("include_forensics", String(includeForensics));
        formData.append("save_history", i === chunks.length - 1 ? "true" : "false");

        const res = await fetch(`${getApiBase()}/api/detect/batch`, {
          method: "POST",
          body: formData,
        });
        if (!res.ok) {
          throw new Error(await readApiError(res, "Batch failed"));
        }
        const chunkData = await res.json();
        const reindexed = (chunkData.items || []).map((item) => ({
          ...item,
          index: nextIndex++,
        }));
        if (!merged) {
          merged = { ...chunkData, items: reindexed };
        } else {
          merged.items.push(...reindexed);
          merged.total_files += chunkData.total_files || 0;
          merged.analyzed_count += chunkData.analyzed_count || 0;
          for (const [k, v] of Object.entries(chunkData.verdict_counts || {})) {
            merged.verdict_counts[k] = (merged.verdict_counts[k] || 0) + v;
          }
        }
      }

      if (merged) {
        const scored = merged.items
          .map((it) => it.ensemble_fake_percentage)
          .filter((v) => typeof v === "number");
        merged.mean_fake_percentage = scored.length
          ? Number((scored.reduce((a, b) => a + b, 0) / scored.length).toFixed(2))
          : null;
      }
      setResult(merged);
      onScanSaved?.();
    } catch (err) {
      setError(err.message || "Batch analysis failed.");
    } finally {
      setLoading(false);
    }
  }

  function exportCsv() {
    if (!result?.items?.length) return;
    const headers = [
      "index",
      "filename",
      "status",
      "faces_detected",
      "xception_fake_percentage",
      "efficientnet_fake_percentage",
      "ai_generated_percentage",
      "ensemble_fake_percentage",
      "forensic_anomaly_score",
      "verdict",
      "confidence",
    ];
    const rows = result.items.map((it) =>
      headers
        .map((h) => `"${String(it[h] ?? "").replace(/"/g, '""')}"`)
        .join(",")
    );
    const csv = [headers.join(","), ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `CIVICAL_Batch_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const filteredItems = (result?.items || []).filter((item) => {
    if (verdictFilter === "all") return true;
    if (verdictFilter === "no_face") return item.status === "no_face";
    return item.verdict === verdictFilter;
  });

  const vc = result?.verdict_counts || {};

  return (
    <section id="batch-detector" className="mx-auto max-w-6xl px-5 py-10 text-[var(--c-ink)]">
      <div className="mb-8 text-center">
        <p className="section-kicker">MULTI-IMAGE WORKFLOW</p>
        <h2 className="mt-2 font-editorial text-3xl font-bold">
          Batch Image Real vs Fake Checker
        </h2>
        <p className="mt-2 text-sm text-[var(--c-muted)]">
          Upload up to 30 photos together, review clear ensemble & forensic verdicts, and export CSV or PDF summaries.
        </p>
      </div>

      <div className="h-card p-6 md:p-8">
        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            if (!loading) addFiles(e.dataTransfer.files);
          }}
          className="upload-zone"
        >
          <div className="upload-icon">▤</div>
          <h3>Drop Multiple Images Here</h3>
          <p>JPG, PNG, WEBP • Up to 30 images per batch (10 MB max each)</p>

          <input
            id="batch-upload-input"
            type="file"
            multiple
            accept=".jpg,.jpeg,.png,.webp"
            className="hidden"
            disabled={loading}
            onChange={(e) => {
              addFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <div className="mt-5 flex flex-wrap justify-center gap-3">
            <label
              htmlFor="batch-upload-input"
              className="rounded-full border border-[var(--c-accent)] bg-[var(--c-surface)] px-5 py-2.5 text-sm font-semibold text-[var(--c-accent-text)] cursor-pointer hover:bg-[var(--c-accent-soft)]"
            >
              Add Images ({files.length}/30)
            </label>
            {files.length > 0 && (
              <button
                type="button"
                disabled={loading}
                onClick={() => {
                  setFiles([]);
                  setResult(null);
                }}
                className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-surface)] px-4 py-2.5 text-sm text-[var(--c-muted)] hover:text-[var(--c-secondary)]"
              >
                Clear Queue
              </button>
            )}
          </div>

          {files.length > 0 && (
            <div className="mt-5 flex flex-wrap justify-center gap-2">
              {files.map((f, idx) => (
                <span
                  key={`${f.name}-${idx}`}
                  className="inline-flex items-center gap-2 rounded-full border border-[var(--c-border)] bg-[var(--c-surface)] px-3 py-1 text-xs text-[var(--c-ink)]"
                >
                  <span className="max-w-[140px] truncate">{f.name}</span>
                  <button
                    type="button"
                    onClick={() => setFiles((prev) => prev.filter((_, i) => i !== idx))}
                    className="text-[var(--c-subtle)] hover:text-[var(--c-secondary)]"
                  >
                    ✕
                  </button>
                </span>
              ))}
            </div>
          )}
        </div>

        {/* Options */}
        <div className="mt-5 grid gap-4 rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="block text-xs font-medium text-[var(--c-muted)]">
              Face Detector
            </label>
            <select
              value={detector}
              onChange={(e) => setDetector(e.target.value)}
              className="h-input mt-1.5 w-full px-3 py-2 text-sm"
            >
              <option value="mtcnn">MTCNN (Aligned)</option>
              <option value="haar">Haar Cascade</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--c-muted)]">
              Model Engine
            </label>
            <select
              value={modelMode}
              onChange={(e) => setModelMode(e.target.value)}
              className="h-input mt-1.5 w-full px-3 py-2 text-sm"
            >
              <option value="ensemble">Hybrid Ensemble (Deepfake + AI-Gen)</option>
              <option value="ai_gen">AI-Generated Photo Detector</option>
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

          <label className="flex items-center gap-2.5 pt-4 text-sm text-[var(--c-ink)] cursor-pointer">
            <input
              type="checkbox"
              checked={includeForensics}
              onChange={(e) => setIncludeForensics(e.target.checked)}
              className="h-4 w-4 accent-[var(--c-accent)]"
            />
            Compute Forensic Anomaly Score
          </label>
        </div>

        <button
          type="button"
          onClick={runBatch}
          disabled={!files.length || loading}
          className="analyze-button"
        >
          {loading
            ? `Reviewing ${files.length} image(s)...`
            : `Run Batch Check (${files.length} images)`}
        </button>

        {error && <div className="error-message">{error}</div>}

        {result && (
          <div className="mt-8 space-y-6">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
              <MiniCard label="Total Files" value={result.total_files} colorClass="text-[var(--c-ink)]" />
              <MiniCard label="Likely Fake" value={vc["Likely Fake"] || 0} colorClass="v-text-fake" />
              <MiniCard label="Uncertain" value={vc["Uncertain"] || 0} colorClass="v-text-warn" />
              <MiniCard label="Likely Real" value={vc["Likely Real"] || 0} colorClass="v-text-real" />
              <MiniCard
                label="Mean Fake Score"
                value={
                  result.mean_fake_percentage != null
                    ? `${result.mean_fake_percentage.toFixed(1)}%`
                    : "N/A"
                }
                colorClass="text-[var(--c-accent-text)]"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap gap-2">
                {[
                  ["all", "All"],
                  ["Likely Fake", "Likely Fake"],
                  ["Uncertain", "Uncertain"],
                  ["Likely Real", "Likely Real"],
                  ["no_face", "No Face"],
                ].map(([val, lbl]) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => setVerdictFilter(val)}
                    className={`rounded-full border px-3.5 py-1.5 text-xs font-semibold ${
                      verdictFilter === val
                        ? "border-[var(--c-accent)] bg-[var(--c-accent-soft)] text-[var(--c-accent-text)]"
                        : "border-[var(--c-border)] bg-[var(--c-surface-soft)] text-[var(--c-muted)]"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>

              <div className="flex gap-3">
                <button
                  type="button"
                  onClick={exportCsv}
                  className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-surface)] px-4 py-2 text-xs font-semibold text-[var(--c-ink)] hover:border-[var(--c-accent)]"
                >
                  Export CSV
                </button>
                <button
                  type="button"
                  onClick={() => downloadBatchReport(result)}
                  className="rounded-full bg-[var(--c-accent)] px-4 py-2 text-xs font-bold text-[var(--c-accent-ink)] hover:bg-[var(--c-accent-hover)]"
                >
                  Download Batch PDF
                </button>
              </div>
            </div>

            <div className="overflow-x-auto rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface)]">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-[var(--c-border)] bg-[var(--c-surface-soft)] text-xs uppercase text-[var(--c-muted)]">
                  <tr>
                    <th className="px-4 py-3">Preview</th>
                    <th className="px-4 py-3">Filename</th>
                    <th className="px-4 py-3">XceptionNet</th>
                    <th className="px-4 py-3">EfficientNet-B4</th>
                    <th className="px-4 py-3">AI-Gen</th>
                    <th className="px-4 py-3">Final Score</th>
                    <th className="px-4 py-3">Forensics</th>
                    <th className="px-4 py-3">Verdict</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--c-border)]">
                  {filteredItems.map((item) => {
                    const vs = getVerdictStyle(item.verdict);
                    return (
                      <tr
                        key={`${item.index}-${item.filename}`}
                        className="hover:bg-[var(--c-surface-soft)]"
                      >
                        <td className="px-4 py-3">
                          {item.thumbnail ? (
                            <img
                              src={item.thumbnail}
                              alt={item.filename}
                              className="h-11 w-11 rounded-lg object-cover border border-[var(--c-border)]"
                            />
                          ) : (
                            <span className="text-xs text-[var(--c-subtle)]">N/A</span>
                          )}
                        </td>
                        <td className="px-4 py-3 max-w-[210px] truncate font-medium">
                          {item.filename}
                          {item.error && (
                            <p className="text-xs v-text-fake">{item.error}</p>
                          )}
                        </td>
                        <td className="px-4 py-3">
                          {item.xception_fake_percentage != null
                            ? `${item.xception_fake_percentage.toFixed(2)}%`
                            : "—"}
                        </td>
                        <td className="px-4 py-3">
                          {item.efficientnet_fake_percentage != null
                            ? `${item.efficientnet_fake_percentage.toFixed(2)}%`
                            : "—"}
                        </td>
                        <td className="px-4 py-3">
                          {item.ai_generated_percentage != null
                            ? `${item.ai_generated_percentage.toFixed(2)}%`
                            : "—"}
                        </td>
                        <td className="px-4 py-3 font-bold text-[var(--c-accent-text)]">
                          {item.ensemble_fake_percentage != null
                            ? `${item.ensemble_fake_percentage.toFixed(2)}%`
                            : "—"}
                        </td>
                        <td className="px-4 py-3 text-[var(--c-muted)]">
                          {item.forensic_anomaly_score != null
                            ? `${item.forensic_anomaly_score.toFixed(1)}%`
                            : "—"}
                        </td>
                        <td className="px-4 py-3">
                          <span
                            className={`inline-block rounded-full border px-3 py-0.5 text-xs font-semibold ${vs.badgeBg}`}
                          >
                            {item.verdict}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

function MiniCard({ label, value, colorClass }) {
  return (
    <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4">
      <p className="text-xs text-[var(--c-muted)]">{label}</p>
      <p className={`mt-1 text-2xl font-extrabold ${colorClass}`}>{value}</p>
    </div>
  );
}
