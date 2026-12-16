export const API_BASE = (
  import.meta.env.VITE_API_BASE || "http://127.0.0.1:8001"
).replace(/\/+$/, "");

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
  const fullUrl = imageUrl.startsWith("http") ? imageUrl : `${API_BASE}${imageUrl}`;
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
