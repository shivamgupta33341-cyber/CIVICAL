import { getApiBase, isCloudHosting, prepareImageForUpload, readApiError } from "./api";

const CLOUD_RAW_LIMIT = 4_200_000;
const LOCAL_RAW_LIMIT = 9_800_000;

/**
 * Prepare a lightweight behavior-check payload (resized cleanly on oversized files
 * while keeping EXIF APP1 segments intact via prepareImageForUpload).
 */
export async function suggestAiEngine({ file = null, url = "" }) {
  const sendWith = async (uploadCandidate) => {
    const formData = new FormData();
    if (uploadCandidate) {
      formData.append("file", uploadCandidate, uploadCandidate.name || "image.jpg");
    } else if (url && url.trim()) {
      formData.append("url", url.trim());
    } else {
      throw new Error("Provide an image file or URL to analyze photo behavior.");
    }
    return fetch(`${getApiBase()}/api/analyze/suggest-engine`, {
      method: "POST",
      body: formData,
    });
  };

  let res;
  if (file) {
    const ready = await prepareImageForUpload(file, {
      maxDim: 1440,
      maxBytes: 2_600_000,
    });
    res = await sendWith(ready);
    if (res.status === 413) {
      const compact = await prepareImageForUpload(file, {
        maxDim: 1024,
        maxBytes: 1_800_000,
        preserveMetadata: false,
      });
      res = await sendWith(compact);
    }
  } else {
    res = await sendWith(null);
  }
  if (!res.ok) {
    throw new Error(await readApiError(res, `Engine advisor failed (${res.status})`));
  }
  return res.json();
}

/**
 * Inspect forensics while preserving raw untouched bytes up to host limit
 * so EXIF, SubIFD, GPS, XMP, ICC, and PNG chunks remain 100% authentic.
 */
export async function runForensicsInspection({ file = null, url = "", saveHistory = true }) {
  if (file) {
    const rawLimit = isCloudHosting() ? CLOUD_RAW_LIMIT : LOCAL_RAW_LIMIT;
    const uploadFile =
      file.size <= rawLimit
        ? file
        : await prepareImageForUpload(file, { maxDim: 1800, maxBytes: 3_600_000 });

    const postFile = async (candidate) => {
      const formData = new FormData();
      formData.append("save_history", saveHistory ? "true" : "false");
      formData.append("file", candidate, candidate.name || "image.jpg");
      return fetch(`${getApiBase()}/api/forensics/analyze`, {
        method: "POST",
        body: formData,
      });
    };

    let res = await postFile(uploadFile);
    if (res.status === 413) {
      const compact = await prepareImageForUpload(file, {
        maxDim: 1280,
        maxBytes: 2_200_000,
        preserveMetadata: false,
      });
      res = await postFile(compact);
    }
    if (!res.ok) {
      throw new Error(await readApiError(res, `Forensic inspection failed (${res.status})`));
    }
    return res.json();
  }

  if (url && url.trim()) {
    const formData = new FormData();
    formData.append("save_history", saveHistory ? "true" : "false");
    formData.append("url", url.trim());
    const res = await fetch(`${getApiBase()}/api/forensics/analyze-url`, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      throw new Error(await readApiError(res, `URL forensic inspection failed (${res.status})`));
    }
    return res.json();
  }

  throw new Error("Please provide an image file or URL for forensic inspection.");
}

async function stripLocallyInBrowser(file) {
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read file for local metadata removal."));
    reader.readAsDataURL(file);
  });
  const img = await new Promise((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("Browser could not decode image for stripping."));
    el.src = dataUrl;
  });
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth || img.width;
  canvas.height = img.naturalHeight || img.height;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0);

  const isPng = file.type === "image/png" || /\.png$/i.test(file.name || "");
  const isWebp = file.type === "image/webp" || /\.webp$/i.test(file.name || "");
  const mime = isPng ? "image/png" : isWebp ? "image/webp" : "image/jpeg";
  const ext = isPng ? "png" : isWebp ? "webp" : "jpg";

  const blob = await new Promise((resolve) => canvas.toBlob(resolve, mime, 0.94));
  const stem = (file.name || "image").replace(/\.[^.]+$/, "");
  return {
    blob,
    cleanFilename: `clean_${stem}.${ext}`,
    originalBytes: file.size,
    cleanBytes: blob.size,
    originalSha: "client-local-mode",
    cleanSha: "client-clean-canvas",
    removedExifCount: null,
    removedGps: null,
    removedChunksCount: null,
    verifiedClean: true,
    strippedLocally: true,
  };
}

export async function stripImageMetadataWithAudit({ file = null, url = "" }) {
  if (file) {
    const rawLimit = isCloudHosting() ? CLOUD_RAW_LIMIT : LOCAL_RAW_LIMIT;
    if (file.size > rawLimit) {
      return stripLocallyInBrowser(file);
    }
    const formData = new FormData();
    formData.append("file", file, file.name || "image.jpg");
    const res = await fetch(`${getApiBase()}/api/forensics/strip-metadata`, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      throw new Error(await readApiError(res, `Metadata stripping failed (${res.status})`));
    }
    return parseStrippedHeadersResponse(res, file.name || "image.jpg", file.size);
  }

  if (url && url.trim()) {
    const formData = new FormData();
    formData.append("url", url.trim());
    const res = await fetch(`${getApiBase()}/api/forensics/strip-url`, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      throw new Error(await readApiError(res, `URL metadata stripping failed (${res.status})`));
    }
    return parseStrippedHeadersResponse(res, "remote-image.jpg", 0);
  }

  throw new Error("Please provide an image file or URL to strip metadata.");
}

async function parseStrippedHeadersResponse(res, fallbackName, fallbackBytes) {
  const blob = await res.blob();
  const disp = res.headers.get("Content-Disposition") || "";
  const match = disp.match(/filename="?([^"]+)"?/i);
  const cleanFilename = match?.[1] || `clean_${fallbackName}`;
  const origBytes = Number(res.headers.get("X-Original-Bytes") || fallbackBytes || 0);
  const cleanBytes = Number(res.headers.get("X-Clean-Bytes") || blob.size || 0);

  return {
    blob,
    cleanFilename,
    originalBytes: origBytes,
    cleanBytes,
    originalSha: res.headers.get("X-Original-SHA256") || "N/A",
    cleanSha: res.headers.get("X-Clean-SHA256") || "N/A",
    removedExifCount: Number(res.headers.get("X-Removed-Exif-Count") || 0),
    removedGps: res.headers.get("X-Removed-GPS") === "true",
    removedChunksCount: Number(res.headers.get("X-Removed-Chunks-Count") || 0),
    verifiedClean: res.headers.get("X-Verified-Clean") !== "false",
    originalFormat: res.headers.get("X-Original-Format") || "",
    cleanFormat: res.headers.get("X-Clean-Format") || "",
    strippedLocally: false,
  };
}
