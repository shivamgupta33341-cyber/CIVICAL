import { useCallback, useEffect, useState } from "react";
import { getApiBase, isCloudHosting, prepareImageForUpload, readApiError } from "./api.js";

const QUICK_PROMPTS = [
  "Explain why the models agree or disagree on this scan.",
  "What visual artifacts should I look for in this image?",
  "What do the ELA and 2D FFT numbers indicate?",
  "How reliable is this verdict and what should I check next?",
];

function compactAnalysisContext(value) {
  if (Array.isArray(value)) {
    return value.map(compactAnalysisContext);
  }
  if (value && typeof value === "object") {
    const out = {};
    for (const [k, v] of Object.entries(value)) {
      if (typeof v === "string" && v.startsWith("data:image/")) continue;
      if (k === "llm_narrative") continue;
      out[k] = compactAnalysisContext(v);
    }
    return out;
  }
  return value;
}

async function fileToCompactDataUrl(file) {
  if (!file) return null;
  return new Promise((resolve) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      const maxDim = 768;
      const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(img.width * scale));
      canvas.height = Math.max(1, Math.round(img.height * scale));
      canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(url);
      resolve(canvas.toDataURL("image/jpeg", 0.85));
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve(null);
    };
    img.src = url;
  });
}

export default function LlmCopilot({
  analysisResult = null,
  sourceFile = null,
  onNarrativeGenerated,
  standalone = false,
}) {
  const [apiKey, setApiKey] = useState(() => {
    try {
      return sessionStorage.getItem("civical_gemini_key") || "";
    } catch {
      return "";
    }
  });
  const [showKeySetup, setShowKeySetup] = useState(false);
  const [persistEnv, setPersistEnv] = useState(true);
  const [llmStatus, setLlmStatus] = useState({
    configured: false,
    supported_models: ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-3-flash-preview"],
    default_model: "gemini-2.5-flash",
  });
  const [selectedModel, setSelectedModel] = useState("gemini-2.5-flash");

  const [localFile, setLocalFile] = useState(null);
  const effectiveFile = localFile || sourceFile;

  const [review, setReview] = useState(null);
  const [reviewLoading, setReviewLoading] = useState(false);
  const [messages, setMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [error, setError] = useState("");
  const [setupMsg, setSetupMsg] = useState("");

  const refreshStatus = useCallback(async (keyOverride = null) => {
    try {
      const activeKey = keyOverride !== null ? keyOverride : apiKey;
      const headers = activeKey ? { "X-Gemini-Key": activeKey } : {};
      const res = await fetch(`${getApiBase()}/api/llm/status`, { headers });
      if (!res.ok) return;
      const data = await res.json();
      setLlmStatus(data);
      if (data.default_model) {
        setSelectedModel((prev) => prev || data.default_model);
      }
    } catch {
      // Ignore network hiccup
    }
  }, [apiKey]);

  useEffect(() => {
    Promise.resolve().then(() => refreshStatus());
  }, [refreshStatus]);

  // Reset review/chat when a new scan result arrives
  const scanSignature =
    analysisResult?.evidence_sha256 ||
    analysisResult?.clip_fake_class_percentage ||
    analysisResult?.fake_class_percentage ||
    "none";

  useEffect(() => {
    Promise.resolve().then(() => {
      setReview(null);
      setMessages([]);
      setError("");
    });
  }, [scanSignature]);

  async function saveKeyConfig(e) {
    e.preventDefault();
    setSetupMsg("");
    setError("");
    const trimmed = apiKey.trim();
    if (!trimmed) {
      setError("Please enter a valid Google Gemini API key.");
      return;
    }
    try {
      sessionStorage.setItem("civical_gemini_key", trimmed);
    } catch {
      // Ignore storage error
    }

    try {
      const fd = new FormData();
      fd.append("api_key", trimmed);
      fd.append("persist_env", String(persistEnv));
      const res = await fetch(`${getApiBase()}/api/llm/configure`, {
        method: "POST",
        body: fd,
      });
      if (!res.ok) throw new Error(await readApiError(res, "Could not configure Gemini key."));
      const data = await res.json();
      setLlmStatus(data);
      setSetupMsg(
        isCloudHosting()
          ? "Gemini API key activated for this browser session (forwarded securely via request header)."
          : persistEnv
          ? "Gemini API key saved to backend/.env and activated."
          : "Gemini API key activated for this browser session."
      );
      setShowKeySetup(false);
    } catch (err) {
      setError(err.message || "Key configuration failed.");
    }
  }

  async function generateReview() {
    if (reviewLoading) return;
    setReviewLoading(true);
    setError("");

    const headers = apiKey.trim() ? { "X-Gemini-Key": apiKey.trim() } : {};

    try {
      const fd = new FormData();
      if (effectiveFile) {
        const uploadFile = await prepareImageForUpload(effectiveFile, { maxBytes: 2_500_000, maxDim: 1600 });
        fd.append("file", uploadFile);
      }
      fd.append("context_json", JSON.stringify(compactAnalysisContext(analysisResult || {})));
      fd.append("model_name", selectedModel);

      const res = await fetch(`${getApiBase()}/api/llm/analyze-case`, {
        method: "POST",
        headers,
        body: fd,
      });
      if (!res.ok) throw new Error(await readApiError(res, "Copilot briefing failed."));
      const data = await res.json();
      setReview(data);
      onNarrativeGenerated?.(data);
    } catch (err) {
      setError(err.message || "Failed to generate Gemini briefing.");
    } finally {
      setReviewLoading(false);
    }
  }

  async function sendChat(promptText = null) {
    const text = (promptText ?? chatInput).trim();
    if (!text || chatLoading) return;

    const nextMessages = [...messages, { role: "user", content: text }];
    setMessages(nextMessages);
    if (!promptText) setChatInput("");
    setChatLoading(true);
    setError("");

    try {
      const imgDataUrl =
        (await fileToCompactDataUrl(effectiveFile)) ||
        analysisResult?.annotated_image ||
        analysisResult?.faces?.[0]?.original_face ||
        null;

      const headers = {
        "Content-Type": "application/json",
        ...(apiKey.trim() ? { "X-Gemini-Key": apiKey.trim() } : {}),
      };
      const res = await fetch(`${getApiBase()}/api/llm/chat`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          messages: nextMessages,
          context: compactAnalysisContext(analysisResult || {}),
          image_data_url: imgDataUrl,
          model_name: selectedModel,
        }),
      });
      if (!res.ok) throw new Error(await readApiError(res, "Chat request failed."));
      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.reply,
          model_used: data.model_used,
          mode: data.mode,
        },
      ]);
    } catch (err) {
      setError(err.message || "Failed to contact Gemini Copilot.");
    } finally {
      setChatLoading(false);
    }
  }

  const wrapperClass = standalone
    ? "mx-auto max-w-6xl px-5 py-8 text-[var(--c-ink)]"
    : "mt-8";

  return (
    <section className={wrapperClass}>
      {standalone && (
        <div className="section-header-box">
          <div>
            <p className="section-kicker">GOOGLE GEMINI MULTIMODAL COPILOT</p>
            <h2>AI Forensic Copilot & Q&A</h2>
            <p>
              Ask plain-language questions about your active scan or attach any image directly for
              Gemini Vision artifact inspection.
            </p>
          </div>

          <div className="flex items-center gap-2.5">
            <input
              id="copilot-direct-upload"
              type="file"
              accept=".jpg,.jpeg,.png,.webp"
              className="hidden"
              onChange={(e) => {
                const picked = e.target.files?.[0];
                e.target.value = "";
                if (!picked) return;
                const allowed =
                  ["image/jpeg", "image/png", "image/webp"].includes(picked.type) ||
                  /\.(jpe?g|png|webp)$/i.test(picked.name || "");
                if (!allowed) {
                  setError("Copilot supports JPG, PNG, and WEBP images.");
                  return;
                }
                if (picked.size > 10 * 1024 * 1024) {
                  setError("Attached image must be smaller than 10 MB.");
                  return;
                }
                setError("");
                setLocalFile(picked);
              }}
            />
            <label
              htmlFor="copilot-direct-upload"
              className="outline-button cursor-pointer"
            >
              {effectiveFile ? `Image: ${effectiveFile.name.slice(0, 18)}` : "Attach Image"}
            </label>
            {localFile && (
              <button
                type="button"
                onClick={() => setLocalFile(null)}
                className="text-xs font-semibold text-[var(--c-secondary)]"
              >
                Clear
              </button>
            )}
          </div>
        </div>
      )}

      <div className="rounded-3xl border border-[var(--c-border)] bg-[var(--c-surface)] p-5 md:p-7 shadow-[var(--c-shadow-sm)]">
        {/* Header & Model Status */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--c-border)] pb-4">
          <div>
            <p className="text-xs font-bold tracking-widest text-[var(--c-accent-text)]">
              AI FORENSIC COPILOT • GOOGLE GEMINI
            </p>
            <h3 className="mt-1 font-editorial text-xl font-bold text-[var(--c-ink)]">
              Visual Artifact Review & Plain-Language Explanation
            </h3>
            <p className="mt-1 text-xs text-[var(--c-muted)]">
              {analysisResult
                ? "Grounded in your active scan telemetry, Grad-CAM context, and forensic signals."
                : "Ask general media-authenticity questions or analyze an image/video first for scan-grounded guidance."}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <span
              className={`rounded-full border px-3 py-1 text-xs font-semibold ${
                llmStatus.configured ? "v-badge-real" : "v-badge-warn"
              }`}
            >
              {llmStatus.configured ? "● Gemini Live Ready" : "○ Offline Fallback"}
            </span>

            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="h-input px-3 py-1.5 text-xs font-semibold"
              aria-label="Select Gemini model"
            >
              {(llmStatus.supported_models || ["gemini-2.5-flash"]).map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={() => setShowKeySetup((s) => !s)}
              className="rounded-full border border-[var(--c-border-strong)] bg-[var(--c-surface-soft)] px-3.5 py-1.5 text-xs font-semibold text-[var(--c-ink)] hover:border-[var(--c-accent)]"
            >
              {showKeySetup ? "Close Key Setup" : "⚙ Gemini API Key"}
            </button>
          </div>
        </div>

        {/* Key Configuration Drawer */}
        {showKeySetup && (
          <form
            onSubmit={saveKeyConfig}
            className="mt-4 rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4 space-y-3"
          >
            <p className="text-xs text-[var(--c-muted)]">
              Enter your Google AI Studio <code>GEMINI_API_KEY</code> to enable multimodal Gemini Vision inspection and live Q&A.
            </p>
            <div className="flex flex-wrap gap-2.5">
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="AIza..."
                className="h-input flex-1 min-w-[220px] px-3.5 py-2 text-sm"
              />
              <button
                type="submit"
                className="rounded-full bg-[var(--c-accent)] px-5 py-2 text-xs font-bold text-[var(--c-accent-ink)] hover:bg-[var(--c-accent-hover)]"
              >
                Save & Activate Key
              </button>
            </div>
            <label className="flex items-center gap-2 text-xs text-[var(--c-muted)] cursor-pointer">
              <input
                type="checkbox"
                checked={persistEnv}
                onChange={(e) => setPersistEnv(e.target.checked)}
                className="accent-[var(--c-accent)]"
              />
              Persist key locally in <code>backend/.env</code> (gitignored)
            </label>
          </form>
        )}

        {setupMsg && (
          <div className="v-card-real mt-4 rounded-2xl border p-3 text-xs font-medium">
            {setupMsg}
          </div>
        )}

        {error && <div className="error-message">{error}</div>}

        {/* Generate Briefing CTA */}
        {(analysisResult || effectiveFile) && (
          <div className="mt-5">
            <button
              type="button"
              onClick={generateReview}
              disabled={reviewLoading}
              className="w-full rounded-2xl border border-[var(--c-accent)] bg-[var(--c-accent-soft)] px-5 py-3.5 text-sm font-bold text-[var(--c-accent-text)] hover:opacity-90 disabled:opacity-50"
            >
              {reviewLoading
                ? "✦ Asking Gemini Forensic Copilot..."
                : review
                ? "↻ Regenerate Gemini Forensic Briefing"
                : "✦ Generate Gemini Vision & Forensic Briefing"}
            </button>
          </div>
        )}

        {/* Structured Briefing Output */}
        {review && (
          <div className="mt-5 space-y-4 rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-5">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--c-border)] pb-3">
              <span className="text-xs font-bold uppercase tracking-wider text-[var(--c-accent-text)]">
                Copilot Briefing • {review.model_used}
              </span>
              <span className="rounded-full border border-[var(--c-border)] bg-[var(--c-surface)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--c-muted)]">
                {review.mode === "gemini_live" ? "Live Gemini Vision + Telemetry" : "Offline Synthesis"}
              </span>
            </div>

            <div>
              <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--c-muted)]">
                Plain-English Summary
              </h4>
              <p className="mt-1.5 text-sm leading-relaxed text-[var(--c-ink)]">
                {review.executive_summary}
              </p>
            </div>

            {Array.isArray(review.visual_observations) && review.visual_observations.length > 0 && (
              <div>
                <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--c-muted)]">
                  Visual & Artifact Observations
                </h4>
                <ul className="mt-1.5 list-disc space-y-1 pl-5 text-sm text-[var(--c-ink)]">
                  {review.visual_observations.map((obs, idx) => (
                    <li key={idx}>
                      {typeof obs === "string" ? obs : obs?.detail || JSON.stringify(obs)}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {review.technical_interpretation && (
              <div>
                <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--c-muted)]">
                  Technical & Forensic Interpretation
                </h4>
                <p className="mt-1.5 text-sm leading-relaxed text-[var(--c-ink)]">
                  {review.technical_interpretation}
                </p>
              </div>
            )}

            {Array.isArray(review.recommended_next_steps) &&
              review.recommended_next_steps.length > 0 && (
                <div>
                  <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--c-muted)]">
                    Recommended Next Steps
                  </h4>
                  <ul className="mt-1.5 list-disc space-y-1 pl-5 text-sm text-[var(--c-ink)]">
                    {review.recommended_next_steps.map((step, idx) => (
                      <li key={idx}>
                        {typeof step === "string" ? step : step?.detail || JSON.stringify(step)}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

            {review.confidence_caveat && (
              <p className="rounded-xl border border-[var(--c-border)] bg-[var(--c-surface)] p-3 text-xs text-[var(--c-muted)]">
                <strong>Caveat:</strong> {review.confidence_caveat}
              </p>
            )}
          </div>
        )}

        {/* Interactive Follow-Up Q&A Chat */}
        <div className="mt-6 border-t border-[var(--c-border)] pt-5">
          <h4 className="text-sm font-bold text-[var(--c-ink)]">
            Ask the Forensic Copilot
          </h4>
          <div className="mt-2.5 flex flex-wrap gap-2">
            {QUICK_PROMPTS.map((q) => (
              <button
                key={q}
                type="button"
                disabled={chatLoading}
                onClick={() => sendChat(q)}
                className="rounded-full border border-[var(--c-border)] bg-[var(--c-surface-soft)] px-3 py-1.5 text-xs text-[var(--c-muted)] hover:border-[var(--c-accent)] hover:text-[var(--c-ink)]"
              >
                {q}
              </button>
            ))}
          </div>

          {messages.length > 0 && (
            <div className="mt-4 max-h-80 space-y-3 overflow-y-auto rounded-2xl border border-[var(--c-border)] bg-[var(--c-surface-soft)] p-4">
              {messages.map((m, idx) => (
                <div
                  key={idx}
                  className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
                >
                  <div
                    className={`max-w-[85%] rounded-2xl px-4 py-2.5 text-sm leading-relaxed whitespace-pre-wrap ${
                      m.role === "user"
                        ? "bg-[var(--c-accent)] text-[var(--c-accent-ink)]"
                        : "border border-[var(--c-border)] bg-[var(--c-surface)] text-[var(--c-ink)]"
                    }`}
                  >
                    {m.role === "assistant" && m.model_used && (
                      <p className="mb-1 text-[10px] font-bold uppercase tracking-wider text-[var(--c-accent-text)]">
                        {m.model_used}
                      </p>
                    )}
                    {m.content}
                  </div>
                </div>
              ))}
            </div>
          )}

          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendChat();
            }}
            className="mt-4 flex flex-wrap gap-2.5"
          >
            <input
              type="text"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Ask about visual artifacts, model disagreement, ELA, FFT, or next steps..."
              className="h-input flex-1 min-w-[220px] px-4 py-2.5 text-sm"
            />
            <button
              type="submit"
              disabled={!chatInput.trim() || chatLoading}
              className="rounded-full bg-[var(--c-accent)] px-6 py-2.5 text-sm font-bold text-[var(--c-accent-ink)] hover:bg-[var(--c-accent-hover)] disabled:opacity-40"
            >
              {chatLoading ? "Thinking..." : "Ask Gemini"}
            </button>
          </form>
        </div>
      </div>
    </section>
  );
}
