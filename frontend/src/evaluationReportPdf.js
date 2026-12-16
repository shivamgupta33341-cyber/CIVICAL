
import { jsPDF } from "jspdf";

// CIVICAL - Dataset Evaluation PDF Report

export async function downloadEvaluationReport(data) {
  const video = data?.metrics?.video;

  if (!video?.XceptionNet || !video?.["EfficientNet-B4"]) {
    throw new Error("Video-level evaluation metrics are missing.");
  }

  const pdf = new jsPDF({
    orientation: "portrait",
    unit: "mm",
    format: "a4",
    compress: true,
  });

  const xception = video.XceptionNet;
  const efficientnet = video["EfficientNet-B4"];

  const safe = (value) =>
    String(value ?? "N/A").replace(/[^\x20-\x7E]/g, " ");

  const percent = (value) =>
    typeof value === "number" && Number.isFinite(value)
      ? `${(value * 100).toFixed(2)}%`
      : "N/A";

  const aucText = (value) =>
    typeof value === "number" && Number.isFinite(value)
      ? value.toFixed(4)
      : "N/A";

  function header(subtitle) {
    pdf.setFillColor(9, 24, 43);
    pdf.rect(0, 0, 210, 36, "F");

    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(23);
    pdf.setTextColor(255, 255, 255);
    pdf.text("CIVICAL", 18, 17);

    pdf.setFontSize(10);
    pdf.setTextColor(100, 220, 240);
    pdf.text(safe(subtitle), 18, 28);
  }

  function heading(text, y) {
    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(14);
    pdf.setTextColor(20, 36, 55);
    pdf.text(text, 18, y);
  }

  function paragraph(text, y, size = 9) {
    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(size);
    pdf.setTextColor(70, 85, 103);

    const lines = pdf.splitTextToSize(safe(text), 174);
    pdf.text(lines, 18, y);

    return y + lines.length * size * 0.45 + 5;
  }

  async function addGraph(path, x, y, maxWidth, maxHeight) {
    const image = await new Promise((resolve, reject) => {
      const img = new Image();

      img.onload = () => resolve(img);

      img.onerror = () =>
        reject(new Error(`Cannot load graph: ${path}`));

      img.src = path;
    });

    const scale = Math.min(
      maxWidth / image.naturalWidth,
      maxHeight / image.naturalHeight
    );

    const width = image.naturalWidth * scale;
    const height = image.naturalHeight * scale;

    pdf.addImage(
      image,
      "PNG",
      x + (maxWidth - width) / 2,
      y + (maxHeight - height) / 2,
      width,
      height
    );
  }

  function tableRow(label, xValue, eValue, y) {
    pdf.setDrawColor(220, 230, 239);
    pdf.line(18, y + 4, 192, y + 4);

    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(10);
    pdf.setTextColor(30, 48, 68);

    pdf.text(label, 18, y);
    pdf.text(xValue, 97, y);
    pdf.text(eValue, 154, y);
  }

  // =====================================
  // PAGE 1 - DATASET & MODEL METRICS
  // =====================================

  header("MODEL ACCURACY EVALUATION REPORT");

  heading("Dataset Overview", 50);

  let y = 61;

  y = paragraph(
    `Dataset: ${safe(data.dataset || "UADFV")}`,
    y, 10
  );

  y = paragraph(
    `Videos evaluated: ${data.evaluated_videos}`,
    y, 10
  );

  y = paragraph(
    `Frames evaluated: ${data.valid_frames}`,
    y, 10
  );

  y = paragraph(
    `Excluded frames: ${data.excluded_frames ?? "N/A"}`,
    y, 10
  );

  y = paragraph(
    `Classification threshold: ${data.threshold}%`,
    y, 10
  );

  heading("Video-Level Model Comparison", 113);

  pdf.setFont("helvetica", "bold");
  pdf.setFontSize(10);
  pdf.setTextColor(25, 50, 75);

  pdf.text("Metric", 18, 127);
  pdf.text("XceptionNet", 97, 127);
  pdf.text("EfficientNet-B4", 154, 127);

  const metrics = [
    ["Accuracy", "accuracy"],
    ["Precision", "precision"],
    ["Recall", "recall"],
    ["F1-Score", "f1_score"],
    ["ROC-AUC", "roc_auc"],
  ];

  metrics.forEach(([label, key], index) => {
    const format = key === "roc_auc" ? aucText : percent;

    tableRow(
      label,
      format(xception[key]),
      format(efficientnet[key]),
      139 + index * 12
    );
  });

  heading("Evaluation Methodology", 213);

  let noteY = 222;

  noteY = paragraph(
    "Three frames per video were sampled at approximately 25%, 50% and 75% of the video. Face detection and alignment used MTCNN.",
    noteY
  );

  noteY = paragraph(
    "XceptionNet and EfficientNet-B4 analyzed the same aligned face. Available frame scores were averaged per video, then classified using the stated threshold.",
    noteY
  );

  paragraph(
    "Results are exploratory. Model scores are uncalibrated. Checkpoint training-set independence has not been verified, and results may not generalize to other datasets.",
    noteY
  );

  // =====================================
  // PAGE 2 - CONFUSION MATRICES
  // =====================================

  pdf.addPage();
  header("VIDEO-LEVEL CONFUSION MATRICES");

  heading("XceptionNet vs EfficientNet-B4", 51);

  await addGraph(
    "/evaluation/cm_xceptionnet.png",
    17, 63, 85, 91
  );

  await addGraph(
    "/evaluation/cm_efficientnet_b4.png",
    108, 63, 85, 91
  );

  heading("Confusion Matrix Interpretation", 173);

  const xcm = xception.confusion_matrix;
  const ecm = efficientnet.confusion_matrix;

  if (
    !Array.isArray(xcm) ||
    !Array.isArray(ecm) ||
    xcm.length !== 2 ||
    ecm.length !== 2
  ) {
    throw new Error("Invalid confusion matrix data.");
  }

  let cmY = 186;

  cmY = paragraph(
    `XceptionNet: True Negative=${xcm[0][0]}, False Positive=${xcm[0][1]}, False Negative=${xcm[1][0]}, True Positive=${xcm[1][1]}.`,
    cmY, 10
  );

  cmY = paragraph(
    `EfficientNet-B4: True Negative=${ecm[0][0]}, False Positive=${ecm[0][1]}, False Negative=${ecm[1][0]}, True Positive=${ecm[1][1]}.`,
    cmY, 10
  );

  paragraph(
    "Rows indicate actual Real/Fake labels. Columns indicate predicted Real/Fake labels. A false positive means a genuine video was incorrectly classified as fake.",
    cmY
  );

  // =====================================
  // PAGE 3 - ROC CURVE
  // =====================================

  pdf.addPage();
  header("ROC CURVE COMPARISON");

  heading("Receiver Operating Characteristic", 52);

  await addGraph(
    "/evaluation/roc_curve.png",
    18, 65, 174, 160
  );

  paragraph(
    `XceptionNet ROC-AUC: ${aucText(xception.roc_auc)}. EfficientNet-B4 ROC-AUC: ${aucText(efficientnet.roc_auc)}.`,
    236, 10
  );

  paragraph(
    "ROC-AUC summarizes ranking performance across classification thresholds. It does not indicate calibrated probability or guarantee performance on unseen datasets.",
    247, 9
  );

  // =====================================
  // PAGE FOOTERS
  // =====================================

  const totalPages = pdf.internal.getNumberOfPages();

  for (let page = 1; page <= totalPages; page++) {
    pdf.setPage(page);

    pdf.setDrawColor(220, 230, 240);
    pdf.line(18, 275, 192, 275);

    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(8);
    pdf.setTextColor(100, 110, 120);

    pdf.text(
      "CIVICAL | UADFV Exploratory Evaluation",
      18, 282
    );

    pdf.text(
      `Page ${page} of ${totalPages}`,
      192, 282,
      { align: "right" }
    );
  }

  const date = new Date().toISOString().slice(0, 10);

  pdf.save(`CIVICAL_Model_Evaluation_${date}.pdf`);
}

