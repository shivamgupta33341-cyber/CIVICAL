import { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  getApiBase,
  getVerdictStyle,
  prepareImageForUpload,
  readApiError,
} from "./api.js";

export default function RobustnessLab({ externalRequest }) {
  const [file, setFile] = useState(null);
  const [detector, setDetector] = useState("mtcnn");
  const [threshold, setThreshold] = useState(50);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [report, setReport] = useState(null);

  function selectFile(selected) {
    if (!selected) return;
    setError("");
    setReport(null);
    const allowed =
      ["image/jpeg", "image/png", "image/webp"].includes(selected.type) ||
      /\.(jpe?g|png|webp)$/i.test(selected.name);
    if (!allowed) {
      setError("Only JPG, PNG, and WEBP images are supported.");
      setFile(null);
      return;
    }
    if (selected.size > 10 * 1024 * 1024) {
      setError("Image size must be under 10 MB.");
      setFile(null);
      return;
    }
    setFile(selected);
  }

  const runStressTest = useCallback(
    async (overrideFile = null) => {
      const target = overrideFile || file;
      if (!target || loading) return;
      setLoading(true);
      setError("");
      setReport(null);

      try {
        const uploadTarget = await prepareImageForUpload(target);
        const fd = new FormData();
        fd.append("file", uploadTarget);
        fd.append("detector", detector);
        fd.append("threshold", String(threshold));

        const res = await fetch(`${getApiBase()}/api/robustness/test`, {
          method: "POST",
          body: fd,
        });
        if (!res.ok) {
          throw new Error(await readApiError(res, "Stress test failed"));
        }
        const data = await res.json();
        setReport(data);
      } catch (err) {
        setError(err.message || "Robustness test failed.");
      } finally {
        setLoading(false);
      }
    },
    [file, detector, threshold, loading]
  );

  useEffect(() => {
    if (externalRequest?.file) {
      setFile(externalRequest.file);
      runStressTest(externalRequest.file);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalRequest?.key]);

  const stabilityStyle =
    report?.stability_rating === "High Stability"
      ? "v-card-real"
      : report?.stability_rating === "Moderate Sensitivity"
      ? "v-card-warn"
      : "v-card-fake";

  return (
    <section id="robustness-lab" className="mx-auto max-w-6xl px-5 py-10 text-[var(--c-ink)]">
      <div className="mb-8 text-center">
        <p className="section-kicker">COMPRESSION & PERTURBATION LAB</p>
        <h2 className="mt-2 font-editorial text-3xl font-bold">
          Model Robustness Stress-Test Lab
        </h2>
        <p className="mt-2 text-sm text-[var(--c-muted)]">
          See how social-media JPEG recompression, resizing, soft blur, and noise affect XceptionNet and EfficientNet-B4 predictions.
        </p>
      </div>

      <div className="h-card p-6 md:p-8">
        <div className="upload-zone">
          <div className="upload-icon">⚗</div>
          <h3>Upload Face Image to Stress-Test</h3>
          <p>Evaluates 6 real-world degradation conditions side-by-side</p>

          <input
            id="robustness-upload"
            type="file"
            accept=".jpg,.jpeg,.png,.webp"
            className="hidden"
            disabled={loading}
            onChange={(e) => {
              selectFile(e.target.files[0]);
              e.target.value = "";
            }}
          />

          <label htmlFor="robustness-upload" className="upload-button">
            Choose Image
          </label>

          {file && (
            <p className="mt-4 break-all text-sm font-medium text-[var(--c-ink)]">{file.name}</p>
          )}
        </div>

        <div className="mt-5 grid gap-4 rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4 sm:grid-cols-2">
          <div>
            <label className="block text-xs font-medium text-[var(--c-muted)]">
              Face Alignment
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
              Verdict Threshold:{" "}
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

        <button
          type="button"
          onClick={() => runStressTest()}
          disabled={!file || loading}
          className="analyze-button"
        >
          {loading
            ? "Running 6-Condition Stress Test..."
            : "Run Compression & Perturbation Stress Test"}
        </button>

        {error && <div className="error-message">{error}</div>}

        {report && (
          <div className="mt-8 space-y-6">
            {/* Summary Banner */}
            <div className={`rounded-2xl border p-5 ${stabilityStyle}`}>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <p className="text-xs font-bold uppercase tracking-wider opacity-80">
                    Prediction Stability Index
                  </p>
                  <div className="mt-1.5 flex flex-wrap items-baseline gap-4">
                    <span className="text-4xl font-extrabold">{report.stability_score}%</span>
                    <span className="rounded-full border border-current/30 px-3.5 py-1 text-sm font-bold">
                      {report.stability_rating}
                    </span>
                  </div>
                </div>

                <div className="text-right text-xs space-y-1 opacity-90">
                  <div>
                    Baseline Verdict: <strong>{report.baseline_verdict}</strong> (
                    {report.baseline_score}%)
                  </div>
                  <div>
                    Mean Shift: <strong>±{report.mean_score_shift}%</strong> • Max Shift:{" "}
                    <strong>±{report.max_score_shift}%</strong>
                  </div>
                  <div>
                    Verdict Flip Detected:{" "}
                    <strong>{report.verdict_flipped ? "Yes (Sensitive)" : "No (Consistent)"}</strong>
                  </div>
                </div>
              </div>
            </div>

            {report.verdict_flipped && (
              <div className="v-card-warn rounded-2xl border p-4 text-sm">
                <strong>Compression Sensitivity Notice:</strong> One or more simulated social-media
                perturbations flipped the verdict away from the baseline (
                <strong>{report.baseline_verdict}</strong>). Interpret single-score predictions with
                caution.
              </div>
            )}

            {/* Chart */}
            <div className="h-subcard p-5">
              <h3 className="mb-4 font-bold text-[var(--c-ink)]">
                Score Shift Across Real-World Perturbations
              </h3>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={report.variants}>
                    <CartesianGrid stroke="var(--c-chart-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="label" stroke="var(--c-chart-axis)" fontSize={11} />
                    <YAxis domain={[0, 100]} stroke="var(--c-chart-axis)" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--c-tooltip-bg)",
                        borderColor: "var(--c-tooltip-border)",
                        color: "var(--c-tooltip-text)",
                        borderRadius: "12px",
                      }}
                    />
                    <Legend />
                    <Bar dataKey="xception_score" name="XceptionNet %" fill="var(--c-accent)" radius={[5, 5, 0, 0]} />
                    <Bar dataKey="efficientnet_score" name="EfficientNet-B4 %" fill="var(--c-plum)" radius={[5, 5, 0, 0]} />
                    <Bar dataKey="ensemble_score" name="Dual Ensemble %" fill="var(--c-secondary)" radius={[5, 5, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Perturbation Cards */}
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {report.variants.map((item) => {
                const vs = getVerdictStyle(item.verdict);
                return (
                  <div
                    key={item.key}
                    className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4"
                  >
                    <div className="flex items-start gap-3.5">
                      {item.preview && (
                        <img
                          src={item.preview}
                          alt={item.label}
                          className="h-20 w-20 shrink-0 rounded-xl border border-[var(--c-border)] object-cover"
                        />
                      )}
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-2">
                          <h4 className="text-sm font-bold text-[var(--c-ink)] truncate">
                            {item.label}
                          </h4>
                          {item.key !== "baseline" && (
                            <span className="rounded-full bg-[var(--c-surface)] border border-[var(--c-border)] px-2 py-0.5 text-[11px] font-semibold text-[var(--c-muted)]">
                              {item.delta_from_baseline >= 0 ? "+" : ""}
                              {item.delta_from_baseline}%
                            </span>
                          )}
                        </div>
                        <p className="mt-0.5 text-[11px] text-[var(--c-muted)]">
                          {item.description}
                        </p>
                        <div className="mt-2.5 flex items-center justify-between gap-2">
                          <span className="text-base font-extrabold text-[var(--c-accent-text)]">
                            {item.ensemble_score}%
                          </span>
                          <span
                            className={`rounded-full border px-2.5 py-0.5 text-[10px] font-bold ${vs.badgeBg}`}
                          >
                            {item.verdict}
                          </span>
                        </div>
                        <p className="mt-1 text-[11px] text-[var(--c-subtle)]">
                          X: {item.xception_score}% • E: {item.efficientnet_score}%
                        </p>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="disclaimer">{report.note}</div>
          </div>
        )}
      </div>
    </section>
  );
}
