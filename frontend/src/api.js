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

export function isCloudHosting() {
  const base = getApiBase();
  return !base || /vercel\.app/i.test(base);
}

async function probeHealth(baseUrl, timeoutMs) {
  const effectiveTimeout = timeoutMs ?? (isCloudHosting() ? 45000 : 12000);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), effectiveTimeout);
  try {
    const response = await fetch(`${baseUrl}/api/health`, {
      signal: controller.signal,
    });
    if (!response.ok) return null;
    const data = await response.json();
    if (!data?.ready && data?.status !== "running") return null;
    return { base: baseUrl, data };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Probe the current backend first (retrying once on transient cold-start
 * slowness), then any configured fallback hosts in parallel.
 */
export async function checkHealthWithFailover() {
  const timeoutMs = isCloudHosting() ? 45000 : 12000;
  let current = await probeHealth(API_BASE, timeoutMs);
  if (current) return current;

  await new Promise((resolve) => setTimeout(resolve, 1200));
  current = await probeHealth(API_BASE, timeoutMs);
  if (current) return current;

  const others = API_CANDIDATES.filter((url) => url !== API_BASE);
  if (!others.length) return null;

  const results = await Promise.all(others.map((url) => probeHealth(url, 6000)));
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

export async function readApiError(response, fallback = "Request failed.") {
  if (response.status === 413) {
    return "Upload exceeds the 4.5 MB cloud transfer limit (HTTP 413).";
  }
  const data = await response.json().catch(() => ({}));
  if (typeof data?.detail === "string" && data.detail.trim()) {
    return data.detail;
  }
  return `${fallback} (HTTP ${response.status})`;
}

async function loadImageSource(file) {
  if (typeof createImageBitmap === "function") {
    try {
      return await createImageBitmap(file);
    } catch {
      // Fallback to HTMLImageElement below
    }
  }
  const url = URL.createObjectURL(file);
  try {
    return await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = url;
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}

function canvasToBlob(canvas, type, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error("Canvas encoding failed"))),
      type,
      quality
    );
  });
}

async function extractJpegApp1Segments(file) {
  const isJpeg = file.type === "image/jpeg" || /\.jpe?g$/i.test(file.name || "");
  if (!isJpeg) return [];
  try {
    const headSize = Math.min(file.size, 262_144);
    const buf = await file.slice(0, headSize).arrayBuffer();
    const view = new DataView(buf);
    if (view.byteLength < 4 || view.getUint16(0) !== 0xffd8) return [];
    const segments = [];
    let pos = 2;
    while (pos + 4 <= view.byteLength) {
      if (view.getUint8(pos) !== 0xff) break;
      const marker = view.getUint8(pos + 1);
      if (marker === 0xda || marker === 0xd9) break; // SOS / EOI
      if (marker === 0x00 || (marker >= 0xd0 && marker <= 0xd8)) {
        pos += 2;
        continue;
      }
      const segLen = view.getUint16(pos + 2);
      if (segLen < 2 || pos + 2 + segLen > view.byteLength) break;
      if (marker === 0xe1 && segLen <= 65533) {
        segments.push(new Uint8Array(buf.slice(pos, pos + 2 + segLen)));
      }
      pos += 2 + segLen;
    }
    return segments;
  } catch {
    return [];
  }
}

async function attachJpegApp1Segments(jpegBlob, app1Segments) {
  if (!app1Segments.length) return jpegBlob;
  try {
    const buf = await jpegBlob.arrayBuffer();
    const bytes = new Uint8Array(buf);
    if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) {
      return jpegBlob;
    }
    return new Blob([bytes.slice(0, 2), ...app1Segments, bytes.slice(2)], {
      type: "image/jpeg",
    });
  } catch {
    return jpegBlob;
  }
}

/**
 * Downscale/re-encode oversized images (> maxBytes) in the browser so uploads
 * stay safely below the 4.5 MB serverless body cap without touching normal files,
 * while preserving original JPEG EXIF/XMP segments when shrinking large photos.
 */
export async function prepareImageForUpload(
  file,
  { maxBytes = 3_800_000, maxDim = 1920, preserveMetadata = true } = {}
) {
  if (!file || (preserveMetadata && file.size <= maxBytes)) return file;
  if (!preserveMetadata && file.size <= maxBytes * 0.7) return file;

  const rawApp1 = preserveMetadata ? await extractJpegApp1Segments(file) : [];
  const maxMetadataBytes = Math.min(450_000, Math.floor(maxBytes * 0.3));
  const app1Segments = [];
  let app1Bytes = 0;
  for (const seg of rawApp1) {
    if (app1Bytes + seg.byteLength <= maxMetadataBytes) {
      app1Segments.push(seg);
      app1Bytes += seg.byteLength;
    }
  }
  const pixelBudget = Math.max(600_000, maxBytes - app1Bytes);

  let source;
  try {
    source = await loadImageSource(file);
  } catch {
    return file;
  }

  const origW = source.width || source.naturalWidth || 1280;
  const origH = source.height || source.naturalHeight || 1280;
  const baseName = (file.name || "upload").replace(/\.[^.]+$/, "");

  const attempts = [
    { dim: maxDim, q: 0.92 },
    { dim: Math.min(maxDim, 1600), q: 0.86 },
    { dim: Math.min(maxDim, 1280), q: 0.8 },
    { dim: Math.min(maxDim, 1024), q: 0.72 },
    { dim: Math.min(maxDim, 800), q: 0.6 },
  ];

  let lastBlob = null;
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return file;

  try {
    for (const { dim, q } of attempts) {
      const scale = Math.min(1, dim / Math.max(origW, origH));
      canvas.width = Math.max(1, Math.round(origW * scale));
      canvas.height = Math.max(1, Math.round(origH * scale));
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
      const blob = await canvasToBlob(canvas, "image/jpeg", q);
      lastBlob = blob;
      if (blob.size <= pixelBudget) {
        const finalBlob =
          app1Segments.length > 0 && blob.size + app1Bytes <= maxBytes
            ? await attachJpegApp1Segments(blob, app1Segments)
            : blob;
        return new File([finalBlob], `${baseName}.jpg`, { type: "image/jpeg" });
      }
    }
  } finally {
    if (typeof source?.close === "function") {
      source.close();
    }
  }

  if (lastBlob) {
    const finalBlob =
      app1Segments.length > 0 && lastBlob.size + app1Bytes <= maxBytes
        ? await attachJpegApp1Segments(lastBlob, app1Segments)
        : lastBlob;
    return new File([finalBlob], `${baseName}.jpg`, { type: "image/jpeg" });
  }
  return file;
}
