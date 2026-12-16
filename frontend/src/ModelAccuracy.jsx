import { useEffect, useState } from "react";
import { downloadEvaluationReport } from "./evaluationReportPdf.js";

const BASE = "/evaluation/";

const models = [
  {
    name: "XceptionNet",
    color: "var(--c-accent)",
    matrix: "cm_xceptionnet.png",
  },
  {
    name: "EfficientNet-B4",
    color: "var(--c-plum)",
    matrix: "cm_efficientnet_b4.png",
  },
];

const metricLabels = [
  ["accuracy", "Accuracy"],
  ["precision", "Precision"],
  ["recall", "Recall"],
  ["f1_score", "F1-Score"],
  ["roc_auc", "ROC-AUC"],
];

function formatMetric(value, isAuc = false) {
  if (typeof value !== "number") return "N/A";
  return isAuc ? value.toFixed(4) : `${(value * 100).toFixed(2)}%`;
}

export default function ModelAccuracy() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [exporting, setExporting] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetch(`${BASE}metrics.json`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error("Evaluation metrics not found.");
        return response.json();
      })
      .then(setData)
      .catch((err) => {
        if (err.name !== "AbortError") setError(err.message);
      });
    return () => controller.abort();
  }, []);

  const video = data?.metrics?.video;
  const frame = data?.metrics?.frame;

  async function handleEvaluationPdf() {
    if (!data || exporting) return;
    setExporting(true);
    setError("");
    try {
      await downloadEvaluationReport(data);
    } catch (err) {
      setError(err.message || "Evaluation PDF generation failed.");
    } finally {
      setExporting(false);
    }
  }

  return (
    <section id="model-accuracy" className="mx-auto max-w-6xl px-5 py-10 text-[var(--c-ink)]">
      <div className="mb-8 text-center">
        <p className="section-kicker">DATASET-BASED EVALUATION</p>
        <h2 className="mt-2 font-editorial text-3xl font-bold">
          AI Model Performance (UADFV)
        </h2>
        <p className="mt-2 text-sm text-[var(--c-muted)]">
          XceptionNet vs EfficientNet-B4 exploratory benchmark on UADFV video frames.
        </p>
      </div>

      {error && <div className="error-message">{error}</div>}

      {!data && !error && (
        <p className="text-center text-[var(--c-muted)]">Loading evaluation metrics...</p>
      )}

      {video && (
        <div className="space-y-6">
          <div className="h-card p-5">
            <h3 className="font-bold text-[var(--c-ink)]">Evaluation Dataset</h3>
            <div className="mt-4 grid grid-cols-2 gap-4 text-sm text-[var(--c-muted)] sm:grid-cols-4">
              <p>Dataset: <strong className="text-[var(--c-ink)]">{data.dataset}</strong></p>
              <p>Videos: <strong className="text-[var(--c-ink)]">{data.evaluated_videos}</strong></p>
              <p>Frames: <strong className="text-[var(--c-ink)]">{data.valid_frames}</strong></p>
              <p>Threshold: <strong className="text-[var(--c-ink)]">{data.threshold}%</strong></p>
            </div>
          </div>

          <button
            type="button"
            onClick={handleEvaluationPdf}
            disabled={exporting}
            className="w-full rounded-2xl bg-[var(--c-accent)] px-6 py-4 font-bold text-[var(--c-accent-ink)] shadow-[var(--c-shadow-sm)] hover:bg-[var(--c-accent-hover)] disabled:opacity-50"
          >
            {exporting ? "Generating Evaluation PDF..." : "Download Model Evaluation PDF"}
          </button>

          <div className="grid gap-4 md:grid-cols-2">
            {models.map((model) => {
              const metrics = video[model.name];
              return (
                <div key={model.name} className="h-card p-6">
                  <h3 className="text-xl font-bold">{model.name}</h3>
                  <p className="mt-4 text-xs text-[var(--c-muted)]">Video-Level Accuracy</p>
                  <p className="mt-1 text-4xl font-extrabold" style={{ color: model.color }}>
                    {formatMetric(metrics.accuracy)}
                  </p>

                  <div className="mt-4 h-3 overflow-hidden rounded-full bg-[var(--c-surface-soft)] border border-[var(--c-border)]">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${metrics.accuracy * 100}%`,
                        backgroundColor: model.color,
                      }}
                    />
                  </div>

                  <p className="mt-4 text-sm text-[var(--c-muted)]">
                    F1-Score: <strong className="text-[var(--c-ink)]">{formatMetric(metrics.f1_score)}</strong>
                  </p>
                  <p className="mt-1.5 text-sm text-[var(--c-muted)]">
                    ROC-AUC: <strong className="text-[var(--c-ink)]">{formatMetric(metrics.roc_auc, true)}</strong>
                  </p>
                </div>
              );
            })}
          </div>

          <div className="h-card overflow-x-auto p-5">
            <h3 className="mb-4 text-xl font-bold">Video-Level Performance Comparison</h3>
            <table className="w-full text-left text-sm">
              <thead className="text-[var(--c-muted)]">
                <tr>
                  <th className="py-3">Metric</th>
                  <th className="py-3">XceptionNet</th>
                  <th className="py-3">EfficientNet-B4</th>
                </tr>
              </thead>
              <tbody>
                {metricLabels.map(([key, label]) => (
                  <tr key={key} className="border-t border-[var(--c-border)]">
                    <td className="py-3 font-medium">{label}</td>
                    {models.map((model) => (
                      <td key={model.name} className="py-3">
                        {formatMetric(video[model.name][key], key === "roc_auc")}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="h-card p-5">
            <h3 className="mb-4 text-xl font-bold">Confusion Matrices</h3>
            <div className="grid gap-5 md:grid-cols-2">
              {models.map((model) => (
                <div key={model.name}>
                  <h4 className="mb-3 font-semibold">{model.name}</h4>
                  <img
                    src={`${BASE}${model.matrix}`}
                    alt={`${model.name} confusion matrix`}
                    className="w-full rounded-2xl border border-[var(--c-border)] bg-white p-2"
                  />
                </div>
              ))}
            </div>
          </div>

          <div className="h-card p-5">
            <h3 className="mb-4 text-xl font-bold">ROC Curve Comparison</h3>
            <img
              src={`${BASE}roc_curve.png`}
              alt="ROC curves comparing XceptionNet and EfficientNet-B4"
              className="mx-auto w-full max-w-2xl rounded-2xl border border-[var(--c-border)] bg-white p-2"
            />
          </div>

          {frame && (
            <div className="h-card p-5">
              <h3 className="mb-3 font-bold">Frame-Level Results</h3>
              <p className="text-sm text-[var(--c-muted)]">
                XceptionNet Accuracy:{" "}
                <strong className="text-[var(--c-ink)]">{formatMetric(frame.XceptionNet.accuracy)}</strong>
              </p>
              <p className="mt-2 text-sm text-[var(--c-muted)]">
                EfficientNet-B4 Accuracy:{" "}
                <strong className="text-[var(--c-ink)]">
                  {formatMetric(frame["EfficientNet-B4"].accuracy)}
                </strong>
              </p>
              <p className="mt-3 text-xs text-[var(--c-subtle)]">
                Frames from the same video are correlated. Video-level metrics are the primary results.
              </p>
            </div>
          )}

          <div className="disclaimer">
            <strong>Research limitations:</strong> These are exploratory results on UADFV. Model
            scores are threshold-calibrated rather than true probabilities, and performance on
            unseen datasets may differ.
          </div>
        </div>
      )}
    </section>
  );
}
