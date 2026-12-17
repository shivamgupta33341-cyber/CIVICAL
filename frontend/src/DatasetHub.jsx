import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  fetchDatasetImageAsFile,
  getApiBase,
  getVerdictStyle,
  isCloudHosting,
  prepareImageForUpload,
  readApiError,
} from "./api.js";
import { downloadLiveDatasetEvalReport } from "./civicalReports.js";

function recomputeMetricsAtThreshold(predictions, threshold) {
  const valid = (predictions || []).filter((p) => p.status === "ok");
  if (!valid.length) return null;

  const build = (scoreKey) => {
    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;
    for (const row of valid) {
      const y = Number(row.true_label);
      const pred = Number(row[scoreKey]) >= threshold ? 1 : 0;
      if (y === 1 && pred === 1) tp += 1;
      else if (y === 0 && pred === 0) tn += 1;
      else if (y === 0 && pred === 1) fp += 1;
      else fn += 1;
    }
    const total = valid.length;
    const accuracy = (tp + tn) / total;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1_score =
      precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return {
      samples: total,
      accuracy,
      precision,
      recall,
      f1_score,
      confusion_matrix: [
        [tn, fp],
        [fn, tp],
      ],
    };
  };

  const out = {
    XceptionNet: build("xception_score"),
    "EfficientNet-B4": build("efficientnet_score"),
    "Dual Ensemble": build("ensemble_score"),
  };
  if (valid.every((row) => row.ai_gen_score != null)) {
    out["AI-Gen Detector"] = build("ai_gen_score");
  }
  return out;
}

export default function DatasetHub({
  onTestSampleInAnalyzer,
  onTestSampleInCompare,
  onEvaluationSaved,
}) {
  const [datasets, setDatasets] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const [subTab, setSubTab] = useState("explorer");

  // Explorer state
  const [category, setCategory] = useState("all");
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const [samplesData, setSamplesData] = useState({ samples: [], total_filtered: 0 });
  const [loadingSamples, setLoadingSamples] = useState(false);
  const [busySampleId, setBusySampleId] = useState("");

  // Evaluation state
  const [sampleLimit, setSampleLimit] = useState(20);
  const [detector, setDetector] = useState("mtcnn");
  const [evalThreshold, setEvalThreshold] = useState(50);
  const [evaluating, setEvaluating] = useState(false);
  const [evalProgress, setEvalProgress] = useState(null);
  const [evalReport, setEvalReport] = useState(null);
  const [predFilter, setPredFilter] = useState("all");

  // Import state
  const [importMode, setImportMode] = useState("files");
  const [customName, setCustomName] = useState("");
  const [customDesc, setCustomDesc] = useState("");
  const [realFiles, setRealFiles] = useState([]);
  const [fakeFiles, setFakeFiles] = useState([]);
  const [zipFile, setZipFile] = useState(null);
  const [folderPath, setFolderPath] = useState("");
  const [importing, setImporting] = useState(false);

  const [error, setError] = useState("");
  const [statusMsg, setStatusMsg] = useState("");

  const loadDatasets = useCallback(async (preferredId = null) => {
    try {
      const res = await fetch(`${getApiBase()}/api/datasets`);
      if (!res.ok) throw new Error(await readApiError(res, "Failed to load datasets."));
      const data = await res.json();
      const list = data.datasets || [];
      setDatasets(list);
      setSelectedId((prev) => {
        if (preferredId && list.some((d) => d.id === preferredId)) return preferredId;
        if (prev && list.some((d) => d.id === prev)) return prev;
        return list[0]?.id || "";
      });
    } catch (err) {
      setError(err.message || "Failed to load datasets.");
    }
  }, []);

  useEffect(() => {
    Promise.resolve().then(() => loadDatasets());
  }, [loadDatasets]);

  const loadSamples = useCallback(async () => {
    if (!selectedId) return;
    setLoadingSamples(true);
    setError("");
    try {
      const params = new URLSearchParams({
        category,
        offset: String(offset),
        limit: "18",
        search,
      });
      const res = await fetch(
        `${getApiBase()}/api/datasets/${selectedId}/samples?${params.toString()}`
      );
      if (!res.ok) throw new Error(await readApiError(res, "Failed to load samples."));
      const data = await res.json();
      setSamplesData(data);
    } catch (err) {
      setError(err.message || "Failed to load dataset samples.");
    } finally {
      setLoadingSamples(false);
    }
  }, [selectedId, category, offset, search]);

  useEffect(() => {
    if (subTab === "explorer" && selectedId) {
      Promise.resolve().then(() => loadSamples());
    }
  }, [subTab, selectedId, loadSamples]);

  useEffect(() => {
    if (!selectedId) return;
    fetch(`${getApiBase()}/api/datasets/${selectedId}/last-evaluation`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        setEvalReport(data || null);
        if (typeof data?.threshold === "number") setEvalThreshold(data.threshold);
      })
      .catch(() => setEvalReport(null));
  }, [selectedId]);

  async function handleTestSample(sample, target) {
    setBusySampleId(sample.sample_id);
    setError("");
    try {
      const file = await fetchDatasetImageAsFile(
        sample.image_url,
        `${sample.sample_id}_${sample.category}.jpg`
      );
      if (target === "compare") {
        onTestSampleInCompare?.(file, sample);
      } else {
        onTestSampleInAnalyzer?.(file, sample);
      }
    } catch (err) {
      setError(err.message || "Could not load sample image.");
    } finally {
      setBusySampleId("");
    }
  }

  async function runEvaluation() {
    if (!selectedId || evaluating) return;
    setEvaluating(true);
    setError("");
    setStatusMsg("");
    setEvalProgress({ done: 0, total: sampleLimit || activeDataset?.total_count || 20 });

    try {
      const planFd = new FormData();
      planFd.append("sample_limit", String(sampleLimit));
      const planRes = await fetch(`${getApiBase()}/api/datasets/${selectedId}/evaluate-plan`, {
        method: "POST",
        body: planFd,
      });
      if (!planRes.ok) {
        throw new Error(await readApiError(planRes, "Could not plan evaluation"));
      }
      const plan = await planRes.json();
      const sampleIds = plan.sample_ids || [];
      if (!sampleIds.length) {
        throw new Error("No samples found in this dataset.");
      }

      setEvalProgress({ done: 0, total: sampleIds.length });
      const predictions = [];
      for (let i = 0; i < sampleIds.length; i += 1) {
        const sfd = new FormData();
        sfd.append("sample_id", sampleIds[i]);
        sfd.append("detector", detector);
        sfd.append("threshold", String(evalThreshold));
        const sres = await fetch(`${getApiBase()}/api/datasets/${selectedId}/evaluate-sample`, {
          method: "POST",
          body: sfd,
        });
        if (!sres.ok) {
          throw new Error(await readApiError(sres, "Sample evaluation failed"));
        }
        predictions.push(await sres.json());
        setEvalProgress({ done: i + 1, total: sampleIds.length });
      }

      const finRes = await fetch(`${getApiBase()}/api/datasets/${selectedId}/finalize-evaluation`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          detector,
          threshold: evalThreshold,
          samples_requested: sampleIds.length,
          save_history: true,
          predictions,
        }),
      });
      if (!finRes.ok) {
        throw new Error(await readApiError(finRes, "Could not finalize evaluation"));
      }
      const data = await finRes.json();
      setEvalReport(data);
      loadDatasets(selectedId);
      onEvaluationSaved?.();
    } catch (err) {
      setError(err.message || "Dataset evaluation failed.");
    } finally {
      setEvaluating(false);
      setEvalProgress(null);
    }
  }

  async function handleImport(e) {
    e.preventDefault();
    if (importing) return;
    setImporting(true);
    setError("");
    setStatusMsg("");
    const isCloud = isCloudHosting();

    try {
      let res;
      if (importMode === "files") {
        if (!realFiles.length && !fakeFiles.length) {
          throw new Error("Select at least one Real or Fake image file.");
        }
        const prepReal = await Promise.all(
          realFiles.map((f) => prepareImageForUpload(f, { maxBytes: 900_000, maxDim: 1280 }))
        );
        const prepFake = await Promise.all(
          fakeFiles.map((f) => prepareImageForUpload(f, { maxBytes: 900_000, maxDim: 1280 }))
        );
        const totalBytes = [...prepReal, ...prepFake].reduce((s, f) => s + f.size, 0);
        if (isCloud && totalBytes > 4_000_000) {
          throw new Error(
            "Combined files exceed the 4.5 MB cloud transfer limit. Select fewer images or upload a compressed ZIP under 4.2 MB."
          );
        }
        const fd = new FormData();
        fd.append("name", customName.trim() || "Custom Image Set");
        fd.append("description", customDesc.trim());
        prepReal.forEach((f) => fd.append("real_files", f));
        prepFake.forEach((f) => fd.append("fake_files", f));
        res = await fetch(`${getApiBase()}/api/datasets/upload-files`, { method: "POST", body: fd });
      } else if (importMode === "zip") {
        if (!zipFile) throw new Error("Choose a .zip archive containing real/ and fake/ folders.");
        if (isCloud && zipFile.size > 4_200_000) {
          throw new Error(
            "Cloud ZIP imports support up to 4.2 MB per archive (Vercel free limit)."
          );
        }
        const fd = new FormData();
        fd.append("name", customName.trim() || "Custom ZIP Dataset");
        fd.append("description", customDesc.trim());
        fd.append("file", zipFile);
        res = await fetch(`${getApiBase()}/api/datasets/upload-zip`, { method: "POST", body: fd });
      } else {
        if (isCloud) {
          throw new Error(
            "Linking a local disk folder only works when running CIVICAL backend locally on your PC. Use image upload or ZIP import on the cloud deployment."
          );
        }
        if (!folderPath.trim()) throw new Error("Enter a local folder path.");
        const fd = new FormData();
        fd.append("name", customName.trim() || "Local Linked Dataset");
        fd.append("description", customDesc.trim());
        fd.append("folder_path", folderPath.trim());
        res = await fetch(`${getApiBase()}/api/datasets/register-folder`, { method: "POST", body: fd });
      }

      if (!res.ok) throw new Error(await readApiError(res, "Dataset import failed"));
      const data = await res.json();

      const newId = data.dataset?.id;
      setStatusMsg(`Imported "${data.dataset?.name}" (${data.dataset?.total_count} images).`);
      setCustomName("");
      setCustomDesc("");
      setRealFiles([]);
      setFakeFiles([]);
      setZipFile(null);
      setFolderPath("");
      await loadDatasets(newId);
      setSubTab("explorer");
    } catch (err) {
      setError(err.message || "Import failed");
    } finally {
      setImporting(false);
    }
  }

  async function handleDeleteDataset(dsId) {
    if (!window.confirm("Remove this custom dataset?")) return;
    try {
      const res = await fetch(`${getApiBase()}/api/datasets/${dsId}`, { method: "DELETE" });
      if (!res.ok) {
        throw new Error(await readApiError(res, "Delete failed"));
      }
      await loadDatasets();
    } catch (err) {
      setError(err.message);
    }
  }

  const liveMetrics = useMemo(() => {
    if (!evalReport?.predictions) return null;
    return recomputeMetricsAtThreshold(evalReport.predictions, evalThreshold);
  }, [evalReport, evalThreshold]);

  const rocChartData = useMemo(() => {
    const models = evalReport?.models;
    if (!models) return [];
    const seriesMap = {
      "Dual Ensemble": models["Dual Ensemble"]?.roc_curve || [],
      "AI-Gen Detector": models["AI-Gen Detector"]?.roc_curve || [],
      XceptionNet: models.XceptionNet?.roc_curve || [],
      EfficientNet: models["EfficientNet-B4"]?.roc_curve || [],
    };
    const interpolateTpr = (curve, targetFpr) => {
      if (!curve.length) return null;
      const sorted = [...curve].sort((a, b) => a.fpr - b.fpr || a.tpr - b.tpr);
      if (targetFpr <= sorted[0].fpr) return sorted[0].tpr;
      for (let i = 1; i < sorted.length; i++) {
        if (targetFpr <= sorted[i].fpr) {
          const prev = sorted[i - 1];
          const curr = sorted[i];
          if (curr.fpr === prev.fpr) return curr.tpr;
          const ratio = (targetFpr - prev.fpr) / (curr.fpr - prev.fpr);
          return Number((prev.tpr + ratio * (curr.tpr - prev.tpr)).toFixed(4));
        }
      }
      return sorted[sorted.length - 1].tpr;
    };

    const grid = [];
    for (let step = 0; step <= 20; step += 1) {
      const fpr = Number((step * 0.05).toFixed(2));
      grid.push({
        fpr,
        "Dual Ensemble": interpolateTpr(seriesMap["Dual Ensemble"], fpr),
        "AI-Gen Detector": interpolateTpr(seriesMap["AI-Gen Detector"], fpr),
        XceptionNet: interpolateTpr(seriesMap.XceptionNet, fpr),
        EfficientNet: interpolateTpr(seriesMap.EfficientNet, fpr),
      });
    }
    return grid;
  }, [evalReport]);

  const filteredPredictions = (evalReport?.predictions || []).filter((p) => {
    if (p.status !== "ok") return predFilter === "all";
    const predLbl = Number(p.ensemble_score) >= evalThreshold ? 1 : 0;
    const correct = predLbl === Number(p.true_label);
    if (predFilter === "errors") return !correct;
    if (predFilter === "correct") return correct;
    return true;
  });

  function exportEvaluationCsv() {
    if (!evalReport?.predictions?.length) return;
    const headers = [
      "sample_id",
      "category",
      "true_label",
      "subtype",
      "xception_score",
      "efficientnet_score",
      "ensemble_score",
      "predicted_at_threshold",
      "status",
    ];
    const rows = evalReport.predictions.map((p) => {
      const predLbl =
        p.status === "ok"
          ? Number(p.ensemble_score) >= evalThreshold
            ? "fake"
            : "real"
          : p.status;
      return [
        p.sample_id,
        p.category,
        p.true_label,
        p.subtype,
        p.xception_score ?? "",
        p.efficientnet_score ?? "",
        p.ensemble_score ?? "",
        predLbl,
        p.status,
      ]
        .map((v) => `"${String(v).replace(/"/g, '""')}"`)
        .join(",");
    });
    const blob = new Blob([[headers.join(","), ...rows].join("\n")], {
      type: "text/csv;charset=utf-8;",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `CIVICAL_${evalReport.dataset_id}_eval.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const activeDataset = datasets.find((d) => d.id === selectedId);

  return (
    <section id="datasets-hub" className="mx-auto max-w-6xl px-5 py-10 text-[var(--c-ink)]">
      <div className="mb-8 text-center">
        <p className="section-kicker">REAL VS FAKE COLLECTIONS</p>
        <h2 className="mt-2 font-editorial text-3xl font-bold">
          Datasets Explorer & Live Model Evaluation
        </h2>
        <p className="mt-2 text-sm text-[var(--c-muted)]">
          Browse real and synthetic image collections, test any sample in one click, or run live accuracy benchmarks.
        </p>
      </div>

      {/* Dataset selector cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {datasets.map((ds) => {
          const active = ds.id === selectedId;
          return (
            <div
              key={ds.id}
              onClick={() => {
                setSelectedId(ds.id);
                setOffset(0);
              }}
              className={`cursor-pointer rounded-2xl border p-4 transition shadow-[var(--c-shadow-sm)] ${
                active
                  ? "border-[var(--c-accent)] bg-[var(--c-accent-soft)]"
                  : "border-[var(--c-border)] bg-[var(--c-surface)] hover:border-[var(--c-border-strong)]"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <span className="rounded-full bg-[var(--c-surface)] border border-[var(--c-border)] px-2.5 py-0.5 text-[10px] font-bold uppercase text-[var(--c-accent-text)]">
                  {ds.domain?.replace(/_/g, " ")}
                </span>
                {!ds.builtin && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDeleteDataset(ds.id);
                    }}
                    className="text-xs text-[var(--c-muted)] hover:text-[var(--c-secondary)]"
                    title="Delete custom dataset"
                  >
                    ✕
                  </button>
                )}
              </div>

              <h3 className="mt-3 text-sm font-bold text-[var(--c-ink)] line-clamp-2">
                {ds.name}
              </h3>
              <p className="mt-1.5 text-xs text-[var(--c-muted)] line-clamp-2">
                {ds.description}
              </p>

              <div className="mt-3 flex flex-wrap gap-2 text-[11px] font-semibold">
                <span className="v-badge-real rounded-full border px-2.5 py-0.5">
                  Real: {ds.real_count}
                </span>
                <span className="v-badge-fake rounded-full border px-2.5 py-0.5">
                  Fake: {ds.fake_count}
                </span>
              </div>

              {ds.last_eval?.ensemble_accuracy != null && (
                <p className="mt-2.5 text-[11px] font-medium text-[var(--c-accent-text)]">
                  Last Eval Acc: {(ds.last_eval.ensemble_accuracy * 100).toFixed(1)}%
                  {ds.last_eval.ensemble_auc != null
                    ? ` • AUC ${Number(ds.last_eval.ensemble_auc).toFixed(3)}`
                    : ""}
                </p>
              )}
            </div>
          );
        })}
      </div>

      {/* Sub-navigation */}
      <div className="mt-7 flex flex-wrap items-center justify-between gap-3 border-b border-[var(--c-border)] pb-4">
        <div className="flex flex-wrap gap-2">
          {[
            ["explorer", "1. Browse & Test Samples"],
            ["evaluate", "2. Live Dataset Evaluation"],
            ["import", "3. Add Custom Dataset"],
          ].map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setSubTab(key)}
              className={`rounded-full px-4 py-2 text-sm font-semibold transition ${
                subTab === key
                  ? "bg-[var(--c-accent)] text-[var(--c-accent-ink)] shadow-[var(--c-shadow-sm)]"
                  : "border border-[var(--c-border)] bg-[var(--c-surface)] text-[var(--c-muted)] hover:border-[var(--c-accent)]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {activeDataset && (
          <div className="text-xs text-[var(--c-muted)]">
            Selected: <strong className="text-[var(--c-ink)]">{activeDataset.name}</strong> (
            {activeDataset.total_count} images)
          </div>
        )}
      </div>

      {error && <div className="error-message">{error}</div>}

      {statusMsg && (
        <div className="v-card-real mt-5 rounded-2xl border p-4 text-sm font-medium">
          {statusMsg}
        </div>
      )}

      {/* TAB 1: EXPLORER */}
      {subTab === "explorer" && (
        <div className="h-card mt-6 p-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap gap-2">
              {[
                ["all", "All"],
                ["real", "Real Only"],
                ["fake", "Fake Only"],
              ].map(([val, lbl]) => (
                <button
                  key={val}
                  type="button"
                  onClick={() => {
                    setCategory(val);
                    setOffset(0);
                  }}
                  className={`rounded-full border px-3.5 py-1.5 text-xs font-semibold ${
                    category === val
                      ? "border-[var(--c-accent)] bg-[var(--c-accent-soft)] text-[var(--c-accent-text)]"
                      : "border-[var(--c-border)] bg-[var(--c-surface-soft)] text-[var(--c-muted)]"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setOffset(0);
              }}
              placeholder="Search sample ID or subtype..."
              className="h-input w-full max-w-xs px-3.5 py-2 text-sm placeholder:text-[var(--c-subtle)]"
            />
          </div>

          {loadingSamples ? (
            <p className="py-12 text-center text-sm text-[var(--c-muted)]">
              Loading dataset samples...
            </p>
          ) : (
            <>
              <div className="mt-6 grid gap-4 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-6">
                {samplesData.samples?.map((sample) => {
                  const isFake = sample.category === "fake";
                  const busy = busySampleId === sample.sample_id;
                  return (
                    <div
                      key={sample.sample_id}
                      className="flex flex-col rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-2.5"
                    >
                      <div className="relative aspect-square overflow-hidden rounded-xl bg-[var(--c-surface)]">
                        <img
                          src={`${getApiBase()}${sample.image_url}`}
                          alt={sample.sample_id}
                          loading="lazy"
                          className="h-full w-full object-cover"
                        />
                        <span
                          className={`absolute left-1.5 top-1.5 rounded-full border px-2 py-0.5 text-[10px] font-bold uppercase ${
                            isFake ? "v-badge-fake" : "v-badge-real"
                          }`}
                        >
                          {sample.category}
                        </span>
                      </div>

                      <p className="mt-2 truncate text-xs font-semibold text-[var(--c-ink)]">
                        {sample.subtype || sample.sample_id}
                      </p>
                      <p className="truncate text-[10px] text-[var(--c-subtle)]">
                        {sample.sample_id}
                      </p>

                      <div className="mt-2.5 grid grid-cols-2 gap-1.5">
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleTestSample(sample, "analyze")}
                          className="rounded-lg bg-[var(--c-accent)] px-2 py-1.5 text-[11px] font-semibold text-[var(--c-accent-ink)] hover:bg-[var(--c-accent-hover)]"
                        >
                          {busy ? "..." : "Check"}
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleTestSample(sample, "compare")}
                          className="rounded-lg border border-[var(--c-border-strong)] bg-[var(--c-surface)] px-2 py-1.5 text-[11px] font-semibold text-[var(--c-ink)] hover:border-[var(--c-accent)]"
                        >
                          Compare
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Pagination */}
              <div className="mt-6 flex items-center justify-between border-t border-[var(--c-border)] pt-4 text-xs text-[var(--c-muted)]">
                <span>
                  Showing {samplesData.samples?.length || 0} of {samplesData.total_filtered || 0}{" "}
                  images
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={offset === 0}
                    onClick={() => setOffset((o) => Math.max(0, o - 18))}
                    className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-surface)] px-3.5 py-1.5 text-[var(--c-ink)] disabled:opacity-40"
                  >
                    ← Prev
                  </button>
                  <button
                    type="button"
                    disabled={offset + 18 >= (samplesData.total_filtered || 0)}
                    onClick={() => setOffset((o) => o + 18)}
                    className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-surface)] px-3.5 py-1.5 text-[var(--c-ink)] disabled:opacity-40"
                  >
                    Next →
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* TAB 2: LIVE BENCHMARK EVALUATION */}
      {subTab === "evaluate" && (
        <div className="mt-6 space-y-6">
          <div className="h-card p-5">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="block text-xs font-medium text-[var(--c-muted)]">
                  Balanced Sample Size
                </label>
                <select
                  value={sampleLimit}
                  onChange={(e) => setSampleLimit(Number(e.target.value))}
                  className="h-input mt-1.5 w-full px-3 py-2 text-sm"
                >
                  <option value={20}>20 images (Quick Test)</option>
                  <option value={40}>40 images (Standard)</option>
                  <option value={80}>80 images (Thorough)</option>
                  <option value={120}>120 images (Deep)</option>
                  <option value={0}>All Images in Dataset</option>
                </select>
              </div>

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
                  Decision Threshold:{" "}
                  <strong className="text-[var(--c-accent-text)]">{evalThreshold}%</strong>
                </label>
                <input
                  type="range"
                  min="15"
                  max="85"
                  step="5"
                  value={evalThreshold}
                  onChange={(e) => setEvalThreshold(Number(e.target.value))}
                  className="mt-3 w-full accent-[var(--c-accent)]"
                />
              </div>

              <div className="flex items-end">
                <button
                  type="button"
                  onClick={runEvaluation}
                  disabled={!selectedId || evaluating}
                  className="w-full rounded-xl bg-[var(--c-accent)] px-4 py-2.5 text-sm font-bold text-[var(--c-accent-ink)] hover:bg-[var(--c-accent-hover)] disabled:opacity-40"
                >
                  {evaluating
                    ? evalProgress
                      ? `Evaluating ${evalProgress.done} / ${evalProgress.total}...`
                      : "Starting Evaluation..."
                    : "Run Live Evaluation"}
                </button>
              </div>
            </div>
          </div>

          {evalReport && liveMetrics && (
            <div className="space-y-6">
              <div className="v-card-real flex flex-wrap items-center justify-between gap-4 rounded-2xl border p-5">
                <div>
                  <h3 className="text-lg font-bold">
                    Evaluation Ready: {evalReport.dataset_name}
                  </h3>
                  <p className="mt-1 text-xs opacity-90">
                    Evaluated {evalReport.samples_evaluated} / {evalReport.samples_requested} images
                    • Detector: {evalReport.detector} • Move the threshold slider above to inspect live tradeoffs.
                  </p>
                </div>

                <div className="flex gap-3">
                  <button
                    type="button"
                    onClick={exportEvaluationCsv}
                    className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-surface)] px-4 py-2 text-xs font-semibold text-[var(--c-ink)]"
                  >
                    Export CSV
                  </button>
                  <button
                    type="button"
                    onClick={() => downloadLiveDatasetEvalReport(evalReport, evalThreshold)}
                    className="rounded-full bg-[var(--c-accent)] px-4 py-2 text-xs font-bold text-[var(--c-accent-ink)] hover:bg-[var(--c-accent-hover)]"
                  >
                    Download PDF Report
                  </button>
                </div>
              </div>

              <div className={`grid gap-4 md:grid-cols-2 ${liveMetrics["AI-Gen Detector"] ? "lg:grid-cols-4" : "lg:grid-cols-3"}`}>
                {[
                  ["XceptionNet", "var(--c-accent)"],
                  ["EfficientNet-B4", "var(--c-plum)"],
                  ...(liveMetrics["AI-Gen Detector"]
                    ? [["AI-Gen Detector", "var(--c-accent-text)"]]
                    : []),
                  ["Dual Ensemble", "var(--c-secondary)"],
                ].map(([mName, color]) => {
                  const m = liveMetrics[mName];
                  const auc = evalReport.models?.[mName]?.roc_auc;
                  return (
                    <div key={mName} className="h-card p-5">
                      <h4 className="font-bold text-[var(--c-ink)]">{mName}</h4>
                      <p className="mt-3 text-3xl font-extrabold" style={{ color }}>
                        {(m.accuracy * 100).toFixed(2)}%
                      </p>
                      <p className="text-xs text-[var(--c-muted)]">
                        Accuracy @ {evalThreshold}% threshold
                      </p>
                      <div className="mt-4 grid grid-cols-2 gap-2 text-xs text-[var(--c-muted)]">
                        <div>Precision: <strong className="text-[var(--c-ink)]">{(m.precision * 100).toFixed(1)}%</strong></div>
                        <div>Recall: <strong className="text-[var(--c-ink)]">{(m.recall * 100).toFixed(1)}%</strong></div>
                        <div>F1-Score: <strong className="text-[var(--c-ink)]">{(m.f1_score * 100).toFixed(1)}%</strong></div>
                        <div>ROC-AUC: <strong className="text-[var(--c-ink)]">{auc != null ? Number(auc).toFixed(3) : "N/A"}</strong></div>
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="grid gap-6 lg:grid-cols-2">
                <div className="h-card p-5">
                  <h4 className="font-bold text-[var(--c-ink)]">
                    Dual Ensemble Confusion Matrix (@ {evalThreshold}%)
                  </h4>
                  <div className="mt-4 grid grid-cols-2 gap-3 text-center">
                    {(() => {
                      const [[tn, fp], [fn, tp]] = liveMetrics["Dual Ensemble"].confusion_matrix;
                      return (
                        <>
                          <div className="v-card-real rounded-2xl border p-4">
                            <p className="text-xs font-semibold">True Real (TN)</p>
                            <p className="mt-1 text-3xl font-extrabold">{tn}</p>
                          </div>
                          <div className="v-card-warn rounded-2xl border p-4">
                            <p className="text-xs font-semibold">False Fake (FP)</p>
                            <p className="mt-1 text-3xl font-extrabold">{fp}</p>
                          </div>
                          <div className="v-card-fake rounded-2xl border p-4">
                            <p className="text-xs font-semibold">Missed Fake (FN)</p>
                            <p className="mt-1 text-3xl font-extrabold">{fn}</p>
                          </div>
                          <div className="rounded-2xl border border-[var(--c-border)] bg-[var(--c-accent-soft)] p-4 text-[var(--c-accent-text)]">
                            <p className="text-xs font-semibold">True Fake (TP)</p>
                            <p className="mt-1 text-3xl font-extrabold">{tp}</p>
                          </div>
                        </>
                      );
                    })()}
                  </div>
                </div>

                <div className="h-card p-5">
                  <h4 className="font-bold text-[var(--c-ink)]">ROC Curve Comparison</h4>
                  <div className="mt-4 h-60 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={rocChartData}>
                        <CartesianGrid stroke="var(--c-chart-grid)" strokeDasharray="3 3" />
                        <XAxis
                          dataKey="fpr"
                          type="number"
                          domain={[0, 1]}
                          stroke="var(--c-chart-axis)"
                          fontSize={11}
                        />
                        <YAxis domain={[0, 1]} stroke="var(--c-chart-axis)" fontSize={11} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "var(--c-tooltip-bg)",
                            borderColor: "var(--c-tooltip-border)",
                            color: "var(--c-tooltip-text)",
                            borderRadius: "12px",
                          }}
                        />
                        <Legend />
                        <Line
                          type="monotone"
                          dataKey="Dual Ensemble"
                          stroke="var(--c-secondary)"
                          strokeWidth={2.5}
                          dot={false}
                          connectNulls
                        />
                        {liveMetrics["AI-Gen Detector"] && (
                          <Line
                            type="monotone"
                            dataKey="AI-Gen Detector"
                            stroke="var(--c-accent-text)"
                            strokeWidth={2.2}
                            dot={false}
                            connectNulls
                          />
                        )}
                        <Line
                          type="monotone"
                          dataKey="XceptionNet"
                          stroke="var(--c-accent)"
                          strokeWidth={2}
                          dot={false}
                          connectNulls
                        />
                        <Line
                          type="monotone"
                          dataKey="EfficientNet"
                          stroke="var(--c-plum)"
                          strokeWidth={2}
                          dot={false}
                          connectNulls
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              {/* Per-Sample Prediction Inspector */}
              <div className="h-card p-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <h4 className="font-bold text-[var(--c-ink)]">Per-Image Prediction Inspector</h4>
                  <div className="flex gap-2">
                    {[
                      ["all", "All"],
                      ["errors", "Misclassified (FP/FN)"],
                      ["correct", "Correct"],
                    ].map(([val, lbl]) => (
                      <button
                        key={val}
                        type="button"
                        onClick={() => setPredFilter(val)}
                        className={`rounded-full border px-3 py-1.5 text-xs font-semibold ${
                          predFilter === val
                            ? "border-[var(--c-accent)] bg-[var(--c-accent-soft)] text-[var(--c-accent-text)]"
                            : "border-[var(--c-border)] bg-[var(--c-surface-soft)] text-[var(--c-muted)]"
                        }`}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  {filteredPredictions.slice(0, 24).map((p) => {
                    const predLbl =
                      p.status === "ok"
                        ? Number(p.ensemble_score) >= evalThreshold
                          ? "fake"
                          : "real"
                        : "skipped";
                    const correct = p.status === "ok" && predLbl === p.category;
                    const vs = getVerdictStyle(predLbl === "fake" ? "Likely Fake" : "Likely Real");
                    return (
                      <div
                        key={p.sample_id}
                        className={`flex items-center gap-3 rounded-2xl border p-3 ${
                          correct
                            ? "border-[var(--c-border)] bg-[var(--c-surface-soft)]"
                            : "v-card-fake"
                        }`}
                      >
                        <img
                          src={`${getApiBase()}${p.image_url}`}
                          alt={p.sample_id}
                          className="h-14 w-14 shrink-0 rounded-xl object-cover border border-[var(--c-border)]"
                        />
                        <div className="min-w-0 flex-1 text-xs">
                          <p className="truncate font-semibold">{p.sample_id}</p>
                          <p className="mt-0.5 opacity-80">
                            True: <strong className="uppercase">{p.category}</strong> • Pred:{" "}
                            <span className={`font-bold ${vs.text}`}>{predLbl.toUpperCase()}</span>
                          </p>
                          <p className="mt-0.5 text-[11px] font-medium text-[var(--c-accent-text)]">
                            Ens: {p.ensemble_score}% (X:{p.xception_score}% E:{p.efficientnet_score}%{p.ai_gen_score != null ? ` AI:${p.ai_gen_score}%` : ""})
                          </p>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: IMPORT CUSTOM DATASET */}
      {subTab === "import" && (
        <form onSubmit={handleImport} className="h-card mt-6 p-6 space-y-5">
          <div className="flex flex-wrap gap-2">
            {[
              ["files", "Upload Real & Fake Images"],
              ["zip", "Upload .ZIP Archive"],
              ["folder", "Link Local Folder Path"],
            ].map(([mode, lbl]) => (
              <button
                key={mode}
                type="button"
                onClick={() => setImportMode(mode)}
                className={`rounded-full border px-4 py-2 text-xs font-semibold ${
                  importMode === mode
                    ? "border-[var(--c-accent)] bg-[var(--c-accent-soft)] text-[var(--c-accent-text)]"
                    : "border-[var(--c-border)] bg-[var(--c-surface-soft)] text-[var(--c-muted)]"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-medium text-[var(--c-muted)]">
                Dataset Name
              </label>
              <input
                type="text"
                required
                value={customName}
                onChange={(e) => setCustomName(e.target.value)}
                placeholder="e.g. My Portrait Verification Set"
                className="h-input mt-1.5 w-full px-3.5 py-2.5 text-sm"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--c-muted)]">
                Description (Optional)
              </label>
              <input
                type="text"
                value={customDesc}
                onChange={(e) => setCustomDesc(e.target.value)}
                placeholder="Notes about camera, generator, or source..."
                className="h-input mt-1.5 w-full px-3.5 py-2.5 text-sm"
              />
            </div>
          </div>

          {importMode === "files" && (
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="v-card-real rounded-2xl border border-dashed p-5 text-center">
                <p className="text-sm font-bold">Real Images</p>
                <p className="mt-1 text-xs opacity-80">Select authentic photos</p>
                <input
                  type="file"
                  multiple
                  accept=".jpg,.jpeg,.png,.webp"
                  onChange={(e) => setRealFiles(Array.from(e.target.files || []))}
                  className="mt-4 block w-full text-xs file:mr-3 file:rounded-full file:border-0 file:bg-[var(--c-accent)] file:px-3.5 file:py-1.5 file:text-xs file:font-semibold file:text-[var(--c-accent-ink)]"
                />
                <p className="mt-2 text-xs font-semibold">{realFiles.length} selected</p>
              </div>

              <div className="v-card-fake rounded-2xl border border-dashed p-5 text-center">
                <p className="text-sm font-bold">Fake / AI Images</p>
                <p className="mt-1 text-xs opacity-80">Select deepfake or AI-generated images</p>
                <input
                  type="file"
                  multiple
                  accept=".jpg,.jpeg,.png,.webp"
                  onChange={(e) => setFakeFiles(Array.from(e.target.files || []))}
                  className="mt-4 block w-full text-xs file:mr-3 file:rounded-full file:border-0 file:bg-[var(--c-secondary)] file:px-3.5 file:py-1.5 file:text-xs file:font-semibold file:text-white"
                />
                <p className="mt-2 text-xs font-semibold">{fakeFiles.length} selected</p>
              </div>
            </div>
          )}

          {importMode === "zip" && (
            <div className="upload-zone">
              <p className="text-sm font-bold text-[var(--c-ink)]">Upload .ZIP Archive</p>
              <p className="mt-1 text-xs text-[var(--c-muted)]">
                Organize images under <code>real/</code> and <code>fake/</code> folders (
                {isCloudHosting() ? "max 4.2 MB on Cloud" : "max 80 MB local"}).
              </p>
              <input
                type="file"
                accept=".zip"
                onChange={(e) => setZipFile(e.target.files?.[0] || null)}
                className="mt-4 mx-auto block text-xs file:mr-3 file:rounded-full file:border-0 file:bg-[var(--c-accent)] file:px-4 file:py-2 file:text-xs file:font-semibold file:text-[var(--c-accent-ink)]"
              />
            </div>
          )}

          {importMode === "folder" && (
            <div>
              <label className="block text-xs font-medium text-[var(--c-muted)]">
                Local Folder Path (containing <code>real/</code> & <code>fake/</code> subfolders or{" "}
                <code>manifest.csv</code>)
              </label>
              <input
                type="text"
                value={folderPath}
                onChange={(e) => setFolderPath(e.target.value)}
                placeholder="e.g. C:\Users\arpan\Downloads\my_face_dataset"
                className="h-input mt-1.5 w-full px-3.5 py-2.5 text-sm"
              />
            </div>
          )}

          <button
            type="submit"
            disabled={importing}
            className="analyze-button"
          >
            {importing ? "Importing Dataset..." : "Import Dataset to CIVICAL"}
          </button>
        </form>
      )}
    </section>
  );
}
