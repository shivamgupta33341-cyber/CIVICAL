const ENV_PRIMARY = (import.meta.env.VITE_API_BASE || "")
  .trim()
  .replace(/\/+$/, "");

const RAW_PRIMARY =
  ENV_PRIMARY === "same-origin" || ENV_PRIMARY === "/"
    ? ""
    : ENV_PRIMARY || (import.meta.env.PROD ? "" : "http://127.0.0.1:8001");

function buildApiCandidates() {
  const candidates = [RAW_PRIMARY];
  const extra = (import.meta.env.VITE_API_FALLBACKS || "")
    .split(",")
    .map((item) => item.trim().replace(/\/+$/, ""))
    .filter(Boolean);
  for (const url of extra) {
    if (!candidates.includes(url)) candidates.push(url);
  }
  if (/^https:\/\/civical-arpan\.serveousercontent\.com$/i.test(RAW_PRIMARY)) {
    for (const url of [
      "https://civical-arpan-b.serveousercontent.com",
      "https://civical-arpan-c.serveousercontent.com",
      "https://civical-arpan-d.serveousercontent.com",
    ]) {
      if (!candidates.includes(url)) candidates.push(url);
    }
  }
  return candidates;
}

export const API_CANDIDATES = buildApiCandidates();
export let API_BASE = RAW_PRIMARY;

export function getApiBase() {
  return API_BASE;
}

export function setApiBase(nextBase) {
  if (nextBase !== undefined && nextBase !== null) {
    API_BASE = String(nextBase).replace(/\/+$/, "");
  }
  return API_BASE;
}

async function probeHealth(baseUrl, timeoutMs = 18000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${baseUrl}/api/health`, {
      signal: controller.signal,
    });
    if (!response.ok) return null;
    const data = await response.json();
    if (!data?.ready) return null;
    return { base: baseUrl, data };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Probe the current backend first, then all fallback Serveo subdomains in parallel.
 */
export async function checkHealthWithFailover() {
  const current = await probeHealth(API_BASE, 18000);
  if (current) return current;

  const others = API_CANDIDATES.filter((url) => url !== API_BASE);
  if (!others.length) return null;

  const results = await Promise.all(others.map((url) => probeHealth(url, 4500)));
  const winner = results.find(Boolean);
  if (winner) {
    setApiBase(winner.base);
    return winner;
  }
  return null;
}

export function getVerdictStyle(verdict) {
  const v = String(verdict || "").toLowerCase();
  if (v.includes("fake")) {
    return {
      bg: "v-card-fake",
      border: "v-card-fake",
      text: "v-text-fake",
      badgeBg: "v-badge-fake",
      accent: "#b85d3b",
    };
  }
  if (v.includes("real")) {
    return {
      bg: "v-card-real",
      border: "v-card-real",
      text: "v-text-real",
      badgeBg: "v-badge-real",
      accent: "#1f6e5d",
    };
  }
  if (v.includes("uncertain")) {
    return {
      bg: "v-card-warn",
      border: "v-card-warn",
      text: "v-text-warn",
      badgeBg: "v-badge-warn",
      accent: "#b7791f",
    };
  }
  return {
    bg: "v-card-neutral",
    border: "v-card-neutral",
    text: "text-[var(--c-muted)]",
    badgeBg: "v-badge-neutral",
    accent: "#6b7169",
  };
}

export async function fetchDatasetImageAsFile(imageUrl, filename) {
  const fullUrl = imageUrl.startsWith("http") ? imageUrl : `${getApiBase()}${imageUrl}`;
  const response = await fetch(fullUrl);
  if (!response.ok) {
    throw new Error("Could not load dataset sample image.");
  }
  const blob = await response.blob();
  const mime = blob.type || "image/jpeg";
  const ext = mime.includes("png") ? "png" : "jpg";
  const safeName = filename.endsWith(`.${ext}`) ? filename : `${filename}.${ext}`;
  return new File([blob], safeName, { type: mime });
}

export function formatTimestamp(isoString) {
  if (!isoString) return "N/A";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString();
}
