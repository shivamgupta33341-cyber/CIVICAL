import { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatTimestamp, getApiBase, getVerdictStyle, readApiError } from "./api.js";

export default function HistoryDashboard({ refreshKey = 0 }) {
  const [items, setItems] = useState([]);
  const [summary, setSummary] = useState({
    total: 0,
    fake_count: 0,
    real_count: 0,
    uncertain_count: 0,
    avg_fake_score: null,
  });
  const [scanType, setScanType] = useState("all");
  const [verdictFilter, setVerdictFilter] = useState("all");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams({
        limit: "100",
        scan_type: scanType,
        verdict: verdictFilter,
      });
      const res = await fetch(`${getApiBase()}/api/history?${params.toString()}`);
      if (!res.ok) throw new Error(await readApiError(res, "Failed to load scan history."));
      const data = await res.json();
      setItems(data.items || []);
      setSummary(data.summary || {});
    } catch (err) {
      setError(err.message || "Could not connect to history endpoint.");
    } finally {
      setLoading(false);
    }
  }, [scanType, verdictFilter]);

  useEffect(() => {
    Promise.resolve().then(() => loadHistory());
  }, [loadHistory, refreshKey]);

  async function deleteItem(id) {
    try {
      const res = await fetch(`${getApiBase()}/api/history/${id}`, { method: "DELETE" });
      if (!res.ok) throw new Error(await readApiError(res, "Delete failed"));
      loadHistory();
    } catch (err) {
      setError(err.message);
    }
  }

  async function clearAll() {
    if (!window.confirm("Clear all recorded CIVICAL scan history?")) return;
    try {
      const res = await fetch(`${getApiBase()}/api/history`, { method: "DELETE" });
      if (!res.ok) throw new Error(await readApiError(res, "Clear failed"));
      loadHistory();
    } catch (err) {
      setError(err.message);
    }
  }

  const chartData = [
    { name: "Likely Real", count: summary.real_count || 0 },
    { name: "Uncertain", count: summary.uncertain_count || 0 },
    { name: "Likely Fake", count: summary.fake_count || 0 },
  ];

  return (
    <section id="scan-history" className="mx-auto max-w-6xl px-5 py-10 text-[var(--c-ink)]">
      <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="section-kicker">RECENT ACTIVITY</p>
          <h2 className="mt-2 font-editorial text-3xl font-bold">
            Scan History Dashboard
          </h2>
          <p className="mt-2 text-sm text-[var(--c-muted)]">
            Review past image, video, batch, forensic, and dataset checks saved locally on your machine.
          </p>
        </div>

        <div className="flex gap-3">
          <button
            type="button"
            onClick={loadHistory}
            className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-surface)] px-4 py-2 text-sm font-medium text-[var(--c-ink)] hover:border-[var(--c-accent)]"
          >
            Refresh
          </button>
          <button
            type="button"
            onClick={clearAll}
            disabled={!summary.total}
            className="v-badge-fake rounded-full border px-4 py-2 text-sm font-semibold hover:opacity-90 disabled:opacity-40"
          >
            Clear History
          </button>
        </div>
      </div>

      {/* Summary Stats */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard label="Total Scans" value={summary.total ?? 0} colorClass="text-[var(--c-accent-text)]" />
        <StatCard label="Likely Fake" value={summary.fake_count ?? 0} colorClass="v-text-fake" />
        <StatCard label="Likely Real" value={summary.real_count ?? 0} colorClass="v-text-real" />
        <StatCard
          label="Avg Score"
          value={
            summary.avg_fake_score != null ? `${Number(summary.avg_fake_score).toFixed(1)}%` : "N/A"
          }
          colorClass="text-[var(--c-plum)]"
        />
      </div>

      {/* Distribution Chart + Filters */}
      <div className="mt-6 grid gap-6 lg:grid-cols-3">
        <div className="h-card p-5">
          <h3 className="text-sm font-bold text-[var(--c-ink)]">Verdict Breakdown</h3>
          <div className="mt-4 h-44 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid stroke="var(--c-chart-grid)" strokeDasharray="3 3" />
                <XAxis dataKey="name" stroke="var(--c-chart-axis)" fontSize={12} />
                <YAxis stroke="var(--c-chart-axis)" allowDecimals={false} fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--c-tooltip-bg)",
                    borderColor: "var(--c-tooltip-border)",
                    color: "var(--c-tooltip-text)",
                    borderRadius: "12px",
                  }}
                />
                <Bar dataKey="count" fill="var(--c-accent)" radius={[8, 8, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="h-card p-5 lg:col-span-2">
          <h3 className="text-sm font-bold text-[var(--c-ink)]">Filter Scans</h3>
          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-medium text-[var(--c-muted)]">
                Scan Type
              </label>
              <select
                value={scanType}
                onChange={(e) => setScanType(e.target.value)}
                className="h-input mt-1.5 w-full px-3 py-2.5 text-sm"
              >
                <option value="all">All Types</option>
                <option value="image">Single Image</option>
                <option value="compare">Dual-Model Compare</option>
                <option value="video">Video Analysis</option>
                <option value="batch">Batch Analysis</option>
                <option value="forensics">Forensics Only</option>
                <option value="dataset_eval">Dataset Benchmark</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--c-muted)]">
                Calibrated Verdict
              </label>
              <select
                value={verdictFilter}
                onChange={(e) => setVerdictFilter(e.target.value)}
                className="h-input mt-1.5 w-full px-3 py-2.5 text-sm"
              >
                <option value="all">All Verdicts</option>
                <option value="Likely Fake">Likely Fake</option>
                <option value="Uncertain">Uncertain</option>
                <option value="Likely Real">Likely Real</option>
              </select>
            </div>
          </div>

          <p className="mt-4 text-xs leading-5 text-[var(--c-muted)]">
            Privacy-first storage: CIVICAL saves scores, timestamps, and lightweight 160px
            thumbnails in local SQLite (<code>civical_history.db</code>) without keeping full uploads.
          </p>
        </div>
      </div>

      {error && <div className="error-message">{error}</div>}

      {/* History List */}
      <div className="h-card mt-6 p-5">
        {loading ? (
          <p className="py-8 text-center text-sm text-[var(--c-muted)]">Loading history...</p>
        ) : items.length === 0 ? (
          <p className="py-10 text-center text-sm text-[var(--c-muted)]">
            No scans recorded yet. Analyze an image, video, batch, or dataset to see history here.
          </p>
        ) : (
          <div className="space-y-3">
            {items.map((item) => {
              const vstyle = getVerdictStyle(item.verdict);
              return (
                <div
                  key={item.id}
                  className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4"
                >
                  <div className="flex items-center gap-4 min-w-0">
                    {item.thumbnail ? (
                      <img
                        src={item.thumbnail}
                        alt={item.filename}
                        className="h-14 w-14 shrink-0 rounded-xl border border-[var(--c-border)] object-cover"
                      />
                    ) : (
                      <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-xl border border-[var(--c-border)] bg-[var(--c-surface)] text-xs font-bold text-[var(--c-accent-text)]">
                        {item.scan_type?.toUpperCase().slice(0, 4)}
                      </div>
                    )}

                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="truncate font-semibold text-[var(--c-ink)] max-w-xs">
                          {item.filename}
                        </span>
                        <span className="rounded-full bg-[var(--c-accent-soft)] px-2.5 py-0.5 text-[11px] font-semibold uppercase text-[var(--c-accent-text)]">
                          {item.scan_type}
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-[var(--c-muted)]">
                        {formatTimestamp(item.created_at)} • {item.model_mode || "Model"} •{" "}
                        {item.detector || "N/A"}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-4">
                    <div className="text-right">
                      <p className="text-lg font-bold text-[var(--c-accent-text)]">
                        {item.fake_score != null ? `${Number(item.fake_score).toFixed(2)}%` : "N/A"}
                      </p>
                      {(item.xception_score != null || item.efficientnet_score != null) && (
                        <p className="text-[11px] text-[var(--c-muted)]">
                          {item.xception_score != null ? `X:${item.xception_score}%` : ""}{" "}
                          {item.efficientnet_score != null ? `E:${item.efficientnet_score}%` : ""}
                        </p>
                      )}
                    </div>

                    <span
                      className={`rounded-full border px-3 py-1 text-xs font-semibold ${vstyle.badgeBg}`}
                    >
                      {item.verdict || "N/A"}
                    </span>

                    <button
                      type="button"
                      onClick={() => deleteItem(item.id)}
                      className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-surface)] px-2.5 py-1 text-xs text-[var(--c-muted)] hover:text-[var(--c-secondary)]"
                      title="Delete entry"
                    >
                      ✕
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}

function StatCard({ label, value, colorClass }) {
  return (
    <div className="h-card p-5">
      <p className="text-xs text-[var(--c-muted)]">{label}</p>
      <p className={`mt-2 text-3xl font-extrabold ${colorClass}`}>{value}</p>
    </div>
  );
}
