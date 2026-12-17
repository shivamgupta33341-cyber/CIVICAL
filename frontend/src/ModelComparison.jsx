import { useCallback, useEffect, useState } from "react";
import {
  getApiBase,
  getVerdictStyle,
  prepareImageForUpload,
  readApiError,
} from "./api.js";
import { downloadComparisonReport } from "./civicalReports.js";
import CompareSlider from "./CompareSlider.jsx";
import LlmCopilot from "./LlmCopilot.jsx";

export default function ModelComparison({ externalRequest, onScanSaved }) {
  const [file, setFile] = useState(null);
  const [sampleBadge, setSampleBadge] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function selectImage(selected) {
    setResult(null);
    setError("");
    setFile(null);
    setSampleBadge(null);

    if (!selected) return;

    const allowed =
      ["image/jpeg", "image/png", "image/webp"].includes(selected.type) ||
      /\.(jpe?g|png|webp)$/i.test(selected.name || "");
    if (!allowed) {
      setError("Only JPG, PNG, and WEBP images are supported.");
      return;
    }
    if (selected.size > 10 * 1024 * 1024) {
      setError("Maximum image size is 10 MB.");
      return;
    }
    setFile(selected);
  }

  const compareModels = useCallback(
    async (overrideFile = null) => {
      const target = overrideFile || file;
      if (!target || loading) return;

      setLoading(true);
      setError("");
      setResult(null);

      try {
        const uploadTarget = await prepareImageForUpload(target);
        const formData = new FormData();
        formData.append("file", uploadTarget);

        const response = await fetch(`${getApiBase()}/api/compare/image`, {
          method: "POST",
          body: formData,
        });
        if (!response.ok) {
          throw new Error(await readApiError(response, "Comparison failed"));
        }
        const data = await response.json();
        if (!Array.isArray(data.faces)) {
          throw new Error("Invalid comparison response");
        }
        setResult(data);
        onScanSaved?.(data);
      } catch (err) {
        setError(err.message || "Comparison failed");
      } finally {
        setLoading(false);
      }
    },
    [file, loading, onScanSaved]
  );

  useEffect(() => {
    if (externalRequest?.file) {
      setFile(externalRequest.file);
      setSampleBadge(externalRequest.sample || null);
      compareModels(externalRequest.file);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalRequest?.key]);

  const cal = result?.calibration;
  const vstyle = getVerdictStyle(cal?.verdict || result?.classification);

  return (
    <section id="model-comparison" className="mx-auto max-w-6xl px-5 py-10 text-[var(--c-ink)]">
      <div className="mb-8 text-center">
        <p className="section-kicker">DUAL MODEL PERSPECTIVE</p>
        <h2 className="mt-2 font-editorial text-3xl font-bold">
          Side-by-Side AI Model Comparison
        </h2>
        <p className="mt-2 text-sm text-[var(--c-muted)]">
          Compare XceptionNet and EfficientNet-B4 on identical aligned faces with Grad-CAM heatmaps.
        </p>
      </div>

      <div className="h-card p-6 md:p-8">
        <div className="upload-zone">
          <div className="upload-icon">◈</div>
          <h3>Upload Image for Side-by-Side Review</h3>
          <p>JPG, PNG, or WEBP • Maximum 10 MB</p>

          <input
            id="compare-image-upload"
            type="file"
            accept=".jpg,.jpeg,.png,.webp"
            className="hidden"
            disabled={loading}
            onChange={(e) => {
              selectImage(e.target.files[0]);
              e.target.value = "";
            }}
          />

          <label
            htmlFor="compare-image-upload"
            className="upload-button"
          >
            Choose Image
          </label>

          {file && (
            <p className="mt-4 break-all text-sm font-medium text-[var(--c-ink)]">
              {file.name}
              {sampleBadge && (
                <span className="ml-2 rounded-full bg-[var(--c-accent-soft)] px-2.5 py-0.5 text-xs font-semibold text-[var(--c-accent-text)]">
                  Ground Truth: {sampleBadge.category?.toUpperCase()}
                </span>
              )}
            </p>
          )}
        </div>

        <button
          onClick={() => compareModels()}
          disabled={!file || loading}
          className="analyze-button"
        >
          {loading ? "Comparing both models..." : "Compare AI Models"}
        </button>

        {error && (
          <div role="alert" className="error-message">
            {error}
          </div>
        )}

        {result && (
          <div className="mt-8 space-y-6">
            <div className={`rounded-2xl border p-5 ${vstyle.border} ${vstyle.bg}`}>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h3 className="font-bold">
                    ✓ Comparison Completed —{" "}
                    <span className="underline decoration-current/30">
                      {cal?.verdict || result.classification}
                    </span>
                  </h3>
                  <p className="mt-1 text-sm opacity-90">
                    Faces analyzed: {result.faces_analyzed} / {result.faces_detected} detected •
                    Detector: MTCNN • {cal?.model_agreement} ({cal?.confidence} confidence)
                  </p>
                </div>

                <button
                  type="button"
                  onClick={() => {
                    try {
                      downloadComparisonReport(result, file?.name);
                    } catch (err) {
                      setError(err.message || "PDF generation failed");
                    }
                  }}
                  className="rounded-full bg-[var(--c-accent)] px-5 py-2.5 text-sm font-bold text-[var(--c-accent-ink)] hover:bg-[var(--c-accent-hover)]"
                >
                  Download PDF Report
                </button>
              </div>
              {result.evidence_sha256 && (
                <p className="mt-2.5 text-[11px] opacity-80 break-all">
                  <strong>Evidence SHA-256:</strong> {result.evidence_sha256}
                </p>
              )}
            </div>

            {result.annotated_image && (
              <div className="h-subcard p-5">
                <h3 className="text-sm font-bold text-[var(--c-ink)]">
                  Detected Faces & Landmarks Overview
                </h3>
                <img
                  src={result.annotated_image}
                  alt="Annotated faces overview"
                  className="mt-3 mx-auto max-h-80 rounded-2xl border border-[var(--c-border)] object-contain"
                />
              </div>
            )}

            {result.faces.map((face) => {
              const faceCal = face.calibration;
              const fvs = getVerdictStyle(faceCal?.verdict);
              return (
                <article key={face.face_id} className="h-subcard p-5">
                  <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
                    <h3 className="text-xl font-bold text-[var(--c-ink)]">
                      Face {face.face_id}
                    </h3>
                    {faceCal && (
                      <span
                        className={`rounded-full border px-3 py-1 text-xs font-bold ${fvs.badgeBg}`}
                      >
                        {faceCal.verdict} • {faceCal.model_agreement}
                      </span>
                    )}
                  </div>

                  <div className="grid gap-4 md:grid-cols-3">
                    <ScoreCard
                      name="XceptionNet"
                      value={face.xception_fake_percentage}
                      color="var(--c-accent)"
                    />
                    <ScoreCard
                      name="EfficientNet-B4"
                      value={face.efficientnet_fake_percentage}
                      color="var(--c-plum)"
                    />
                    <ScoreCard
                      name="Calibrated Ensemble"
                      value={face.ensemble_fake_percentage}
                      color="var(--c-secondary)"
                    />
                  </div>

                  <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                    <div className="face-image-box">
                      <CompareSlider
                        beforeSrc={face.aligned_face}
                        afterSrc={face.xception_gradcam_overlay}
                        beforeLabel="Aligned"
                        afterLabel="Xception CAM"
                        alt={`Comparison slider for face ${face.face_id}`}
                      />
                      <p>Interactive Blend Slider</p>
                    </div>

                    <div className="face-image-box">
                      <img
                        src={face.aligned_face}
                        alt={`Aligned face ${face.face_id}`}
                      />
                      <p>MTCNN Aligned Face</p>
                    </div>

                    <div className="face-image-box">
                      {face.xception_gradcam_overlay ? (
                        <img
                          src={face.xception_gradcam_overlay}
                          alt={`Xception Grad-CAM face ${face.face_id}`}
                        />
                      ) : (
                        <p className="py-10 text-xs text-[var(--c-muted)]">Heatmap unavailable</p>
                      )}
                      <p>XceptionNet Grad-CAM</p>
                    </div>

                    <div className="face-image-box">
                      {face.efficientnet_gradcam_overlay ? (
                        <img
                          src={face.efficientnet_gradcam_overlay}
                          alt={`EfficientNet Grad-CAM face ${face.face_id}`}
                        />
                      ) : (
                        <p className="py-10 text-xs text-[var(--c-muted)]">Heatmap unavailable</p>
                      )}
                      <p>EfficientNet-B4 Grad-CAM</p>
                    </div>
                  </div>
                </article>
              );
            })}

            <div className="disclaimer">
              <strong>Note:</strong> {result.note}
            </div>

            <LlmCopilot
              analysisResult={result}
              sourceFile={file}
              onNarrativeGenerated={(rev) =>
                setResult((prev) => (prev ? { ...prev, llm_narrative: rev } : prev))
              }
            />
          </div>
        )}
      </div>
    </section>
  );
}

function ScoreCard({ name, value, color }) {
  const number = Number(value);
  const valid = Number.isFinite(number);
  const percentage = valid ? Math.min(100, Math.max(0, number)) : 0;

  return (
    <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface)] p-5">
      <p className="font-semibold text-[var(--c-ink)]">{name}</p>
      <p className="mt-2 text-3xl font-extrabold" style={{ color }}>
        {valid ? `${number.toFixed(2)}%` : "N/A"}
      </p>
      <p className="mt-1 text-xs text-[var(--c-muted)]">Fake-class score</p>
      <div className="mt-4 h-2.5 overflow-hidden rounded-full bg-[var(--c-surface-soft)] border border-[var(--c-border)]">
        <div
          className="h-full rounded-full"
          style={{ width: `${percentage}%`, backgroundColor: color }}
        />
      </div>
    </div>
  );
}
