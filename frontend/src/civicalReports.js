import { jsPDF } from "jspdf";

const safe = (value) => String(value ?? "N/A").replace(/[^\x20-\x7E]/g, "?");

const scoreText = (value) => {
  if (value == null || !Number.isFinite(Number(value))) return "N/A";
  return `${Number(value).toFixed(2)}%`;
};

function drawPdfHeader(pdf, subtitle) {
  pdf.setFillColor(8, 22, 42);
  pdf.rect(0, 0, 210, 36, "F");

  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(23);
  pdf.setTextColor(255, 255, 255);
  pdf.text("CIVICAL", 18, 18);

  pdf.setFontSize(10);
  pdf.setTextColor(75, 215, 240);
  pdf.text(safe(subtitle), 18, 28);
}

function appendCopilotNarrativePage(pdf, narrative) {
  if (!narrative || !narrative.executive_summary) return;
  pdf.addPage();
  drawPdfHeader(pdf, "AI FORENSIC COPILOT BRIEFING");

  pdf.setTextColor(20, 36, 55);
  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(15);
  pdf.text(`Copilot Assessment (${safe(narrative.model_used || "Gemini")})`, 18, 50);

  let y = 62;
  const addSection = (title, bodyText) => {
    if (!bodyText) return;
    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(11);
    pdf.setTextColor(20, 36, 55);
    pdf.text(title, 18, y);
    y += 6;
    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(10);
    pdf.setTextColor(45, 60, 78);
    const wrapped = pdf.splitTextToSize(safe(bodyText), 174);
    pdf.text(wrapped, 18, y);
    y += wrapped.length * 5.2 + 6;
  };

  addSection("Executive Summary", narrative.executive_summary);
  if (Array.isArray(narrative.visual_observations) && narrative.visual_observations.length) {
    addSection(
      "Visual & Artifact Observations",
      narrative.visual_observations.map((v) => `- ${v}`).join("\n")
    );
  }
  addSection("Technical Interpretation", narrative.technical_interpretation);
  if (Array.isArray(narrative.recommended_next_steps) && narrative.recommended_next_steps.length) {
    addSection(
      "Recommended Next Steps",
      narrative.recommended_next_steps.map((v) => `- ${v}`).join("\n")
    );
  }
  addSection("Confidence Caveat", narrative.confidence_caveat);
}

function addPdfFooters(pdf, footerLabel = "CIVICAL - Deepfake Detection & Forensics") {
  const totalPages = pdf.internal.getNumberOfPages();
  for (let page = 1; page <= totalPages; page++) {
    pdf.setPage(page);
    pdf.setDrawColor(220, 230, 240);
    pdf.line(18, 276, 192, 276);
    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(8.5);
    pdf.setTextColor(110, 120, 130);
    pdf.text(safe(footerLabel), 18, 283);
    pdf.text(`Page ${page} of ${totalPages}`, 192, 283, { align: "right" });
  }
}

function addEmbeddedImage(pdf, data, x, y, maxSize = 78) {
  if (typeof data !== "string" || !data) {
    pdf.setTextColor(100, 110, 120);
    pdf.setFontSize(9);
    pdf.text("Image unavailable", x, y + maxSize / 2);
    return;
  }
  try {
    const imageData = data.startsWith("data:image/")
      ? data
      : `data:image/${data.startsWith("/9j/") ? "jpeg" : "png"};base64,${data}`;
    const props = pdf.getImageProperties(imageData);
    const scale = Math.min(maxSize / props.width, maxSize / props.height);
    const width = props.width * scale;
    const height = props.height * scale;
    const format = imageData.startsWith("data:image/png") ? "PNG" : "JPEG";
    pdf.addImage(
      imageData,
      format,
      x + (maxSize - width) / 2,
      y + (maxSize - height) / 2,
      width,
      height
    );
  } catch {
    pdf.setTextColor(100, 110, 120);
    pdf.setFontSize(9);
    pdf.text("Image could not be embedded", x, y + maxSize / 2);
  }
}

export function downloadComparisonReport(result, fileName = "image") {
  if (!result || !Array.isArray(result.faces) || result.faces.length === 0) {
    throw new Error("No analysis result available");
  }

  const pdf = new jsPDF({ unit: "mm", format: "a4", compress: true });
  drawPdfHeader(pdf, "AI MODEL COMPARISON REPORT");

  pdf.setTextColor(20, 36, 55);
  pdf.setFontSize(17);
  pdf.text("Analysis Summary", 18, 52);

  pdf.setFont("helvetica", "normal");
  pdf.setFontSize(11);
  const cal = result.calibration || result.faces[0]?.calibration || {};

  const details = [
    `Image: ${safe(fileName)}`,
    `Date: ${new Date().toLocaleString()}`,
    `Face Detector: ${safe(result.face_detector)}`,
    `Faces Detected / Analyzed: ${result.faces_detected} / ${result.faces_analyzed}`,
    `Device: ${safe(result.device)}`,
    `AI Models: XceptionNet and EfficientNet-B4`,
    `Calibrated Verdict: ${safe(cal.verdict || result.classification)} (${safe(cal.confidence)} confidence)`,
    `Model Agreement: ${safe(cal.model_agreement)}`,
    `Evidence SHA-256: ${safe(result.evidence_sha256 || "N/A")}`,
    `Verified (UTC): ${safe(result.analyzed_at_utc || new Date().toISOString())}`,
  ];

  let y = 68;
  for (const line of details) {
    const wrapped = pdf.splitTextToSize(line, 175);
    pdf.text(wrapped, 18, y);
    y += wrapped.length * 6 + 3.5;
  }

  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(13);
  pdf.text("Important Limitations", 18, Math.max(y + 8, 162));

  pdf.setFont("helvetica", "normal");
  pdf.setFontSize(10);
  const xPctWeight = Math.round(Number(cal.weights?.XceptionNet ?? 0.65) * 100);
  const ePctWeight = Math.round(Number(cal.weights?.["EfficientNet-B4"] ?? 0.35) * 100);
  const warning = pdf.splitTextToSize(
    `Ensemble scores combine XceptionNet (${xPctWeight}%) and EfficientNet-B4 (${ePctWeight}%) with a calibrated ` +
      "uncertainty band around the decision threshold. They provide decision-support evidence, " +
      "not guaranteed forensic proof.",
    174
  );
  pdf.text(warning, 18, Math.max(y + 18, 172));

  for (const face of result.faces) {
    pdf.addPage();
    drawPdfHeader(pdf, `FACE ${face.face_id} - DUAL MODEL ANALYSIS`);

    pdf.setTextColor(20, 36, 55);
    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(16);
    pdf.text(`Face ${face.face_id} Results`, 18, 50);

    pdf.setFontSize(11);
    pdf.text("XceptionNet", 18, 65);
    pdf.text("EfficientNet-B4", 82, 65);
    pdf.text("Ensemble Verdict", 145, 65);

    pdf.setFontSize(19);
    pdf.setTextColor(0, 160, 190);
    pdf.text(scoreText(face.xception_fake_percentage), 18, 78);

    pdf.setTextColor(130, 80, 210);
    pdf.text(scoreText(face.efficientnet_fake_percentage), 82, 78);

    pdf.setTextColor(20, 36, 55);
    pdf.text(
      `${scoreText(face.ensemble_fake_percentage)} (${safe(face.calibration?.verdict)})`,
      145,
      78
    );

    pdf.setFontSize(11);
    pdf.text("Aligned Face", 18, 102);
    pdf.text("XceptionNet Grad-CAM", 110, 102);

    addEmbeddedImage(pdf, face.aligned_face, 18, 108, 78);
    addEmbeddedImage(pdf, face.xception_gradcam_overlay, 110, 108, 78);
  }

  appendCopilotNarrativePage(pdf, result.llm_narrative);
  addPdfFooters(pdf);
  const date = new Date().toISOString().slice(0, 10);
  pdf.save(`CIVICAL_Comparison_${date}.pdf`);
}

export function downloadImageReport(result, fileName = "Uploaded Image") {
  const faces = Array.isArray(result?.faces) ? result.faces : [];
  if (!result || (faces.length === 0 && !result.forensics)) {
    throw new Error("No analyzed image or forensic results available for PDF.");
  }

  const pdf = new jsPDF({ unit: "mm", format: "a4", compress: true });
  drawPdfHeader(pdf, "IMAGE DEEPFAKE & FORENSIC REPORT");

  pdf.setTextColor(20, 36, 55);
  pdf.setFontSize(17);
  pdf.text("Analysis Summary", 18, 52);

  pdf.setFont("helvetica", "normal");
  pdf.setFontSize(11);
  const cal = result.calibration || {};

  const details = [
    `Source: ${safe(fileName)}`,
    `Generated: ${new Date().toLocaleString()}`,
    `Model Mode: ${safe(result.model)}`,
    `Face Detector: ${safe(result.face_detector || "Selected detector")}`,
    `Faces Detected / Analyzed: ${result.faces_detected ?? 0} / ${result.faces_analyzed ?? faces.length}`,
    `Overall Score: ${scoreText(result.fake_class_percentage)}`,
    `Calibrated Verdict: ${safe(cal.verdict || result.classification)} (${safe(cal.confidence || "N/A")})`,
    `Model Agreement: ${safe(cal.model_agreement || "N/A")}`,
    `Evidence SHA-256: ${safe(result.evidence_sha256 || "N/A")}`,
    `Verified (UTC): ${safe(result.analyzed_at_utc || new Date().toISOString())}`,
  ];

  let y = 66;
  for (const line of details) {
    const lines = pdf.splitTextToSize(line, 175);
    pdf.text(lines, 18, y);
    y += lines.length * 5.8 + 3;
  }

  if (result.forensics) {
    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(12);
    pdf.text("Forensic Toolkit Summary", 18, y + 6);
    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(10);
    const f = result.forensics;
    const fLines = [
      `Forensic Anomaly Index: ${scoreText(f.forensic_anomaly_score)}`,
      `ELA Mean / Spatial CV: ${f.ela?.ela_mean ?? "N/A"} / ${f.ela?.ela_spatial_cv ?? "N/A"}`,
      `FFT High-Freq Ratio / Peak: ${f.fft?.high_freq_ratio ?? "N/A"} / ${f.fft?.high_freq_peak_ratio ?? "N/A"}`,
      `Software Markers: ${
        f.metadata?.detected_software_markers?.length
          ? safe(f.metadata.detected_software_markers.join(", "))
          : "None detected"
      }`,
    ];
    let fy = y + 14;
    for (const fl of fLines) {
      pdf.text(fl, 18, fy);
      fy += 6;
    }
    y = fy;
  }

  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(12);
  pdf.text("Important Limitations", 18, Math.min(242, y + 8));
  pdf.setFont("helvetica", "normal");
  pdf.setFontSize(9.5);
  const warning = pdf.splitTextToSize(
    safe(
      result.note ||
        "Calibrated verdicts rely on threshold-centered uncertainty bands. Grad-CAM visualizes model attention and does not prove manipulation."
    ),
    175
  );
  pdf.text(warning, 18, Math.min(250, y + 15));

  faces.forEach((face, index) => {
    pdf.addPage();
    drawPdfHeader(pdf, `FACE ${index + 1} - IMAGE ANALYSIS`);
    pdf.setTextColor(20, 36, 55);
    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(16);
    pdf.text(`Face ${index + 1} Results`, 18, 52);

    pdf.setFontSize(11);
    pdf.text(`Fake-Class Score: ${scoreText(face.fake_class_percentage)}`, 18, 66);
    if (face.calibration?.verdict) {
      pdf.text(
        `Verdict: ${safe(face.calibration.verdict)} (${safe(face.calibration.confidence)})`,
        18,
        74
      );
    }

    pdf.text("Analyzed Face", 18, 92);
    pdf.text("Grad-CAM Overlay", 110, 92);
    addEmbeddedImage(pdf, face.aligned_face || face.original_face, 18, 98, 78);
    addEmbeddedImage(pdf, face.gradcam_overlay, 110, 98, 78);
  });

  if (result.forensics?.ela?.ela_heatmap || result.forensics?.fft?.fft_spectrum) {
    pdf.addPage();
    drawPdfHeader(pdf, "FORENSIC SPECTRUM & ELA MAPS");
    pdf.setTextColor(20, 36, 55);
    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(12);
    pdf.text("Error Level Analysis Heatmap", 18, 54);
    pdf.text("2D FFT Frequency Spectrum", 110, 54);
    addEmbeddedImage(pdf, result.forensics.ela?.ela_heatmap, 18, 62, 78);
    addEmbeddedImage(pdf, result.forensics.fft?.fft_spectrum, 110, 62, 78);
  }

  appendCopilotNarrativePage(pdf, result.llm_narrative);
  addPdfFooters(pdf);
  const date = new Date().toISOString().slice(0, 10);
  pdf.save(`CIVICAL_Image_Analysis_${date}.pdf`);
}

export function downloadVideoReport(result, fileName = "Uploaded Video") {
  if (!result || !Array.isArray(result.frame_results)) {
    throw new Error("No video results available.");
  }

  const pdf = new jsPDF({ unit: "mm", format: "a4", compress: true });
  const frames = result.frame_results;

  drawPdfHeader(pdf, "VIDEO DEEPFAKE ANALYSIS REPORT");

  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(17);
  pdf.setTextColor(20, 36, 55);
  pdf.text("Video Analysis Summary", 18, 51);

  pdf.setFontSize(10);
  pdf.text("Clip Fake-Class Score & Calibrated Verdict", 18, 63);

  pdf.setFontSize(22);
  pdf.setTextColor(0, 160, 190);
  pdf.text(
    `${scoreText(result.clip_fake_class_percentage)} (${safe(
      result.calibration?.verdict || result.classification
    )})`,
    18,
    78
  );

  pdf.setFont("helvetica", "normal");
  pdf.setFontSize(10);
  pdf.setTextColor(35, 49, 68);

  const coverage =
    Number(result.frames_sampled) > 0
      ? (Number(result.frames_analyzed) / Number(result.frames_sampled)) * 100
      : 0;

  const lines = [
    `Video: ${safe(fileName)}`,
    `Model: ${safe(result.model)} | Detector: ${safe(result.face_detector || "Haar")}`,
    `Duration: ${result.duration_seconds}s | Frames Sampled/Analyzed: ${result.frames_sampled}/${result.frames_analyzed} (${coverage.toFixed(1)}%)`,
    `Xception Clip Mean: ${scoreText(result.xception_clip_percentage)} | EfficientNet Clip Mean: ${scoreText(result.efficientnet_clip_percentage)}`,
    `Agreement: ${safe(result.calibration?.model_agreement || "N/A")}`,
    `Evidence SHA-256: ${safe(result.evidence_sha256 || "N/A")}`,
    `Verified (UTC): ${safe(result.analyzed_at_utc || new Date().toISOString())}`,
  ];
  let y = 90;
  for (const line of lines) {
    const wrapped = pdf.splitTextToSize(line, 174);
    pdf.text(wrapped, 18, y);
    y += wrapped.length * 5 + 2.5;
  }

  // Timeline chart
  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(12);
  pdf.setTextColor(20, 36, 55);
  pdf.text("Frame-by-Frame Timeline", 18, 145);

  const plot = { x: 28, y: 154, w: 158, h: 53 };
  for (let value = 0; value <= 100; value += 25) {
    const py = plot.y + plot.h - (value / 100) * plot.h;
    pdf.setDrawColor(225, 234, 243);
    pdf.line(plot.x, py, plot.x + plot.w, py);
    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(8);
    pdf.setTextColor(90, 105, 125);
    pdf.text(String(value), plot.x - 6, py + 2, { align: "right" });
  }

  const timestamps = frames.map((f) => Number(f.time_seconds)).filter(Number.isFinite);
  const duration = Math.max(1, Number(result.duration_seconds) || 0, ...timestamps);
  pdf.text("0s", plot.x, plot.y + plot.h + 7);
  pdf.text(`${duration.toFixed(1)}s`, plot.x + plot.w, plot.y + plot.h + 7, { align: "right" });

  pdf.setDrawColor(0, 170, 205);
  pdf.setFillColor(0, 170, 205);
  pdf.setLineWidth(0.7);
  let previous = null;
  const orderedFrames = [...frames].sort(
    (a, b) => Number(a.time_seconds) - Number(b.time_seconds)
  );
  for (const frame of orderedFrames) {
    const score = frame.fake_class_percentage;
    const time = Number(frame.time_seconds);
    if (typeof score !== "number" || !Number.isFinite(score) || !Number.isFinite(time)) {
      previous = null;
      continue;
    }
    const px = plot.x + Math.max(0, Math.min(1, time / duration)) * plot.w;
    const py = plot.y + plot.h - (Math.max(0, Math.min(100, score)) / 100) * plot.h;
    if (previous) pdf.line(previous.x, previous.y, px, py);
    pdf.circle(px, py, 1.2, "F");
    previous = { x: px, y: py };
  }

  for (let start = 0; start < frames.length; start += 4) {
    pdf.addPage();
    drawPdfHeader(pdf, "ANALYZED VIDEO FRAMES");
    const batch = frames.slice(start, start + 4);
    batch.forEach((frame, index) => {
      const column = index % 2;
      const row = Math.floor(index / 2);
      const x = column === 0 ? 18 : 110;
      const top = row === 0 ? 49 : 157;

      pdf.setFont("helvetica", "bold");
      pdf.setFontSize(10);
      pdf.setTextColor(20, 36, 55);
      pdf.text(`Frame ${safe(frame.frame_index)} | ${safe(frame.time_seconds)}s`, x, top);
      addEmbeddedImage(pdf, frame.preview, x, top + 6, 76);

      pdf.setFontSize(10);
      pdf.setTextColor(0, 150, 185);
      pdf.text(`Score: ${scoreText(frame.fake_class_percentage)}`, x, top + 89);
    });
  }

  appendCopilotNarrativePage(pdf, result.llm_narrative);
  addPdfFooters(pdf);
  const date = new Date().toISOString().slice(0, 10);
  pdf.save(`CIVICAL_Video_Analysis_${date}.pdf`);
}

export function downloadBatchReport(batchResult) {
  if (!batchResult || !Array.isArray(batchResult.items) || batchResult.items.length === 0) {
    throw new Error("No batch analysis items to export.");
  }

  const pdf = new jsPDF({ unit: "mm", format: "a4", compress: true });
  drawPdfHeader(pdf, "BATCH IMAGE DETECTION REPORT");

  pdf.setTextColor(20, 36, 55);
  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(16);
  pdf.text("Batch Summary", 18, 50);

  pdf.setFont("helvetica", "normal");
  pdf.setFontSize(10.5);
  const vc = batchResult.verdict_counts || {};
  const summaryLines = [
    `Generated: ${new Date().toLocaleString()}`,
    `Detector: ${safe(batchResult.detector)} | Model Mode: ${safe(batchResult.model_mode)} | Threshold: ${batchResult.threshold}%`,
    `Total Files: ${batchResult.total_files} | Analyzed: ${batchResult.analyzed_count} | Mean Fake Score: ${scoreText(batchResult.mean_fake_percentage)}`,
    `Verdicts: Likely Fake=${vc["Likely Fake"] || 0}, Uncertain=${vc["Uncertain"] || 0}, Likely Real=${vc["Likely Real"] || 0}, No Face=${vc["No Face"] || 0}`,
  ];
  let y = 60;
  for (const line of summaryLines) {
    pdf.text(pdf.splitTextToSize(line, 174), 18, y);
    y += 7;
  }

  // Table header
  y += 6;
  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(9.5);
  pdf.text("#", 18, y);
  pdf.text("File", 26, y);
  pdf.text("Xception", 102, y);
  pdf.text("EffNet-B4", 125, y);
  pdf.text("Ensemble", 148, y);
  pdf.text("Verdict", 170, y);
  pdf.line(18, y + 2, 192, y + 2);
  y += 8;

  pdf.setFont("helvetica", "normal");
  pdf.setFontSize(8.5);
  for (const item of batchResult.items) {
    if (y > 265) {
      pdf.addPage();
      drawPdfHeader(pdf, "BATCH IMAGE DETECTION REPORT (CONT.)");
      y = 50;
    }
    pdf.text(String(item.index), 18, y);
    pdf.text(safe(item.filename).slice(0, 36), 26, y);
    pdf.text(scoreText(item.xception_fake_percentage), 102, y);
    pdf.text(scoreText(item.efficientnet_fake_percentage), 125, y);
    pdf.text(scoreText(item.ensemble_fake_percentage), 148, y);
    pdf.text(safe(item.verdict).slice(0, 18), 170, y);
    y += 7;
  }

  addPdfFooters(pdf);
  const date = new Date().toISOString().slice(0, 10);
  pdf.save(`CIVICAL_Batch_Report_${date}.pdf`);
}

export function downloadLiveDatasetEvalReport(evalReport, activeThreshold) {
  if (!evalReport || !evalReport.models) {
    throw new Error("No evaluation report available.");
  }

  const pdf = new jsPDF({ unit: "mm", format: "a4", compress: true });
  drawPdfHeader(pdf, "LIVE DATASET BENCHMARK EVALUATION REPORT");

  pdf.setTextColor(20, 36, 55);
  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(16);
  pdf.text(`Dataset: ${safe(evalReport.dataset_name)}`, 18, 50);

  pdf.setFont("helvetica", "normal");
  pdf.setFontSize(10.5);
  const lines = [
    `Evaluated At: ${safe(evalReport.evaluated_at)}`,
    `Face Detector: ${safe(evalReport.detector)} | Decision Threshold: ${activeThreshold ?? evalReport.threshold}%`,
    `Samples Evaluated: ${evalReport.samples_evaluated} / ${evalReport.samples_requested} (Skipped: ${evalReport.samples_skipped})`,
  ];
  let y = 60;
  for (const line of lines) {
    pdf.text(line, 18, y);
    y += 7;
  }

  y += 6;
  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(12);
  pdf.text("Model Performance Comparison", 18, y);
  y += 9;

  pdf.setFontSize(9.5);
  pdf.text("Model", 18, y);
  pdf.text("Accuracy", 76, y);
  pdf.text("Precision", 104, y);
  pdf.text("Recall", 130, y);
  pdf.text("F1-Score", 154, y);
  pdf.text("ROC-AUC", 176, y);
  pdf.line(18, y + 2, 192, y + 2);
  y += 8;

  pdf.setFont("helvetica", "normal");
  const pct = (v) => (typeof v === "number" ? `${(v * 100).toFixed(2)}%` : "N/A");
  for (const [modelName, m] of Object.entries(evalReport.models)) {
    pdf.text(safe(modelName), 18, y);
    pdf.text(pct(m.accuracy), 76, y);
    pdf.text(pct(m.precision), 104, y);
    pdf.text(pct(m.recall), 130, y);
    pdf.text(pct(m.f1_score), 154, y);
    pdf.text(m.roc_auc != null ? Number(m.roc_auc).toFixed(4) : "N/A", 176, y);
    y += 8;
  }

  addPdfFooters(pdf, "CIVICAL - Dataset Benchmark Evaluation");
  const date = new Date().toISOString().slice(0, 10);
  pdf.save(`CIVICAL_Dataset_Eval_${safe(evalReport.dataset_id)}_${date}.pdf`);
}
