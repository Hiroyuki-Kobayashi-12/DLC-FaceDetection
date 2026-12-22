// 実験比較ビューアのロジック
// ============================================================
// data.js（tools/build_viewer_data.pyの生成物）を読み込み、
// 実験一覧表、AP推移、PR曲線、画像単位差分、苦手画像を表示します。
// 外部ライブラリは使わず、オフラインでも開ける形にしています。
// 実験データがない場合は、sample_data.jsのサンプルで表示します。
// ============================================================

"use strict";

const DIFFICULTIES = ["easy", "medium", "hard"];
const DIFFICULTY_LABELS = { easy: "Easy", medium: "Medium", hard: "Hard" };
const DIFFICULTY_COLORS = {
  easy: "#1c9b62",
  medium: "#1f6eaa",
  hard: "#d94b4b",
};
// 実験ごとの線の色（PR曲線の重ね描き用）
const EXPERIMENT_COLORS = [
  "#1f6eaa", "#d94b4b", "#1c9b62", "#e3a008",
  "#7b5ea7", "#0e7c86", "#c2185b", "#5d6d7e",
];

// ------------------------------------------------------------
// データ取得
// ------------------------------------------------------------

function loadData() {
  const real = window.EXPERIMENT_DATA;
  if (real && Array.isArray(real.experiments) && real.experiments.length > 0) {
    return { data: real, isSample: false };
  }
  return { data: window.SAMPLE_EXPERIMENT_DATA, isSample: true };
}

const { data, isSample } = loadData();
const experiments = (data && data.experiments) || [];

// ------------------------------------------------------------
// 共通部品
// ------------------------------------------------------------

function formatNumber(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "-";
  }
  return Number(value).toFixed(digits);
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function apOf(experiment, difficulty) {
  const summary = experiment.summary && experiment.summary[difficulty];
  return summary ? summary.ap_50 : null;
}

// 折れ線グラフを描きます。
// series: [{label, color, points: [{x, y}]}]
// xRange / yRange: [最小, 最大]。省略時はデータから決めます。
function drawLineChart(canvas, series, options = {}) {
  const context = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const padding = {
    left: 64,
    right: 24,
    top: 24,
    bottom: options.xTicks ? 110 : 48,
  };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;

  context.clearRect(0, 0, width, height);
  context.font = "14px sans-serif";

  const allPoints = series.flatMap((item) => item.points);
  if (allPoints.length === 0) {
    context.fillStyle = "#7a8b9c";
    context.fillText("表示できるデータがありません。", padding.left, height / 2);
    return;
  }

  const xRange = options.xRange || [
    Math.min(...allPoints.map((point) => point.x)),
    Math.max(...allPoints.map((point) => point.x)),
  ];
  const yRange = options.yRange || [0, 1];
  const xSpan = xRange[1] - xRange[0] || 1;
  const ySpan = yRange[1] - yRange[0] || 1;

  const toCanvasX = (x) =>
    padding.left + ((x - xRange[0]) / xSpan) * plotWidth;
  const toCanvasY = (y) =>
    padding.top + (1 - (y - yRange[0]) / ySpan) * plotHeight;

  // グリッドと軸ラベル
  context.strokeStyle = "#d7e2ec";
  context.fillStyle = "#44586c";
  context.lineWidth = 1;

  for (let step = 0; step <= 5; step += 1) {
    const yValue = yRange[0] + (ySpan * step) / 5;
    const y = toCanvasY(yValue);
    context.beginPath();
    context.moveTo(padding.left, y);
    context.lineTo(width - padding.right, y);
    context.stroke();
    context.textAlign = "right";
    context.fillText(yValue.toFixed(2), padding.left - 8, y + 5);
  }

  if (options.xTicks) {
    // 実験名のような離散ラベルは、目盛り位置を明示して重複を防ぎます。
    // 長いラベルは斜めに描いて、隣同士が重ならないようにします。
    const rotate = options.xTicks.some((tick) => tick.label.length > 12);
    for (const tick of options.xTicks) {
      const x = toCanvasX(tick.value);
      if (rotate) {
        context.save();
        context.translate(x, height - padding.bottom + 14);
        context.rotate(-Math.PI / 6);
        context.textAlign = "right";
        context.fillText(tick.label, 0, 0);
        context.restore();
      } else {
        context.textAlign = "center";
        context.fillText(tick.label, x, height - padding.bottom + 22);
      }
    }
  } else {
    for (let step = 0; step <= 5; step += 1) {
      const xValue = xRange[0] + (xSpan * step) / 5;
      const x = toCanvasX(xValue);
      context.textAlign = "center";
      const label = options.xTickFormat
        ? options.xTickFormat(xValue)
        : xValue.toFixed(2);
      context.fillText(label, x, height - padding.bottom + 22);
    }
  }

  // 軸の枠
  context.strokeStyle = "#8aa5bb";
  context.strokeRect(padding.left, padding.top, plotWidth, plotHeight);

  if (options.xLabel) {
    context.textAlign = "center";
    context.fillText(options.xLabel, padding.left + plotWidth / 2, height - 8);
  }
  if (options.yLabel) {
    context.save();
    context.translate(18, padding.top + plotHeight / 2);
    context.rotate(-Math.PI / 2);
    context.textAlign = "center";
    context.fillText(options.yLabel, 0, 0);
    context.restore();
  }

  // 各系列の線と点
  for (const item of series) {
    if (item.points.length === 0) {
      continue;
    }
    context.strokeStyle = item.color;
    context.fillStyle = item.color;
    context.lineWidth = 2.5;
    context.setLineDash(item.dash || []);
    context.beginPath();
    item.points.forEach((point, index) => {
      const x = toCanvasX(point.x);
      const y = toCanvasY(point.y);
      if (index === 0) {
        context.moveTo(x, y);
      } else {
        context.lineTo(x, y);
      }
    });
    context.stroke();
    context.setLineDash([]);

    if (options.showPoints) {
      for (const point of item.points) {
        context.beginPath();
        context.arc(toCanvasX(point.x), toCanvasY(point.y), 4, 0, Math.PI * 2);
        context.fill();
      }
    }
  }
}

function renderLegend(elementId, series) {
  const element = document.getElementById(elementId);
  element.innerHTML = series
    .map(
      (item) =>
        `<span class="legend-item">` +
        `<span class="legend-swatch" style="background:${item.color}"></span>` +
        `${escapeHtml(item.label)}</span>`
    )
    .join("");
}

// ------------------------------------------------------------
// 実験一覧表
// ------------------------------------------------------------

function diffCell(current, previous) {
  if (current === null) {
    return '<td class="number">-</td>';
  }
  let diffHtml = "";
  if (previous !== null && previous !== undefined) {
    const diff = current - previous;
    const sign = diff > 0 ? "+" : "";
    const className =
      diff > 0.0005 ? "diff-up" : diff < -0.0005 ? "diff-down" : "diff-flat";
    diffHtml = `<br><span class="${className}">(${sign}${diff.toFixed(3)})</span>`;
  }
  return `<td class="number">${formatNumber(current)}${diffHtml}</td>`;
}

function renderExperimentTable() {
  const tbody = document.querySelector("#experiment-table tbody");
  tbody.innerHTML = experiments
    .map((experiment, index) => {
      const previous = index > 0 ? experiments[index - 1] : null;
      const changes = (experiment.changes || [])
        .map((change) => `・${escapeHtml(change)}`)
        .join("<br>");
      return (
        "<tr>" +
        `<td><strong>${escapeHtml(experiment.name)}</strong></td>` +
        `<td>${escapeHtml(experiment.date || "-")}</td>` +
        `<td>${changes || "-"}</td>` +
        DIFFICULTIES.map((difficulty) =>
          diffCell(
            apOf(experiment, difficulty),
            previous ? apOf(previous, difficulty) : null
          )
        ).join("") +
        `<td>${escapeHtml(experiment.notes || "-")}</td>` +
        "</tr>"
      );
    })
    .join("");
}

// ------------------------------------------------------------
// AP推移グラフ
// ------------------------------------------------------------

function renderApChart() {
  const series = DIFFICULTIES.map((difficulty) => ({
    label: DIFFICULTY_LABELS[difficulty],
    color: DIFFICULTY_COLORS[difficulty],
    points: experiments
      .map((experiment, index) => ({
        x: index,
        y: apOf(experiment, difficulty),
      }))
      .filter((point) => point.y !== null),
  }));

  // APの範囲に合わせて縦軸を切り取り、変化を見やすくします。
  const values = series.flatMap((item) => item.points.map((point) => point.y));
  let yRange = [0, 1];
  if (values.length > 0) {
    const min = Math.max(0, Math.min(...values) - 0.05);
    const max = Math.min(1, Math.max(...values) + 0.05);
    yRange = [min, max];
  }

  drawLineChart(document.getElementById("ap-chart"), series, {
    xRange: [0, Math.max(experiments.length - 1, 1)],
    yRange,
    showPoints: true,
    xLabel: "実験（古い順）",
    yLabel: "AP@0.5",
    // 日付部分を除いた実験名を、実験ごとに1つだけ表示します。
    xTicks: experiments.map((experiment, index) => ({
      value: index,
      label: experiment.name.replace(/^\d{4}-\d{2}-\d{2}_/, ""),
    })),
  });
  renderLegend("ap-chart-legend", series);
}

// ------------------------------------------------------------
// PR曲線の比較
// ------------------------------------------------------------

function renderPrChecks() {
  const container = document.getElementById("pr-experiment-checks");
  container.innerHTML = experiments
    .map(
      (experiment, index) =>
        `<label><input type="checkbox" value="${index}" checked> ` +
        `${escapeHtml(experiment.name)}</label>`
    )
    .join("");
  container
    .querySelectorAll("input")
    .forEach((input) => input.addEventListener("change", renderPrChart));
}

const EXPERIMENT_DASHES = [[], [8, 5], [2, 4], [12, 4, 2, 4]];

function renderPrChart() {
  const difficulties = [
    ...document.querySelectorAll("#pr-difficulty-checks input:checked"),
  ].map((input) => input.value);
  const checked = [
    ...document.querySelectorAll("#pr-experiment-checks input:checked"),
  ].map((input) => Number(input.value));

  const series = [];
  checked.forEach((index, order) => {
    const experiment = experiments[index];
    for (const difficulty of difficulties) {
      const curve =
        (experiment.pr_curves && experiment.pr_curves[difficulty]) || {
          recall: [],
          precision: [],
        };
      series.push({
        label: `${experiment.name} / ${DIFFICULTY_LABELS[difficulty]}`,
        color: DIFFICULTY_COLORS[difficulty],
        dash: EXPERIMENT_DASHES[order % EXPERIMENT_DASHES.length],
        points: curve.recall.map((recall, pointIndex) => ({
          x: recall,
          y: curve.precision[pointIndex],
        })),
      });
    }
  });

  drawLineChart(document.getElementById("pr-chart"), series, {
    xRange: [0, 1],
    yRange: [0, 1],
    xLabel: "Recall",
    yLabel: "Precision",
  });
  renderLegend("pr-chart-legend", series);
}

// ------------------------------------------------------------
// 画像単位の差分
// ------------------------------------------------------------

function fillExperimentSelect(elementId, defaultIndex) {
  const select = document.getElementById(elementId);
  select.innerHTML = experiments
    .map(
      (experiment, index) =>
        `<option value="${index}">${escapeHtml(experiment.name)}</option>`
    )
    .join("");
  if (experiments.length > 0) {
    select.value = String(
      Math.min(defaultIndex, experiments.length - 1)
    );
  }
}

function renderDiff() {
  const baseIndex = Number(document.getElementById("diff-base").value);
  const targetIndex = Number(document.getElementById("diff-target").value);
  const difficulty = document.getElementById("diff-difficulty").value;
  const improvedBody = document.querySelector("#diff-improved tbody");
  const worsenedBody = document.querySelector("#diff-worsened tbody");

  const baseImages =
    (experiments[baseIndex] &&
      experiments[baseIndex].per_image &&
      experiments[baseIndex].per_image[difficulty]) ||
    [];
  const targetImages =
    (experiments[targetIndex] &&
      experiments[targetIndex].per_image &&
      experiments[targetIndex].per_image[difficulty]) ||
    [];

  if (baseImages.length === 0 || targetImages.length === 0) {
    const message =
      '<tr><td colspan="3" class="empty-message">' +
      "per_image.csvがある実験同士を選んでください。</td></tr>";
    improvedBody.innerHTML = message;
    worsenedBody.innerHTML = message;
    return;
  }

  const baseByPath = new Map(baseImages.map((image) => [image.path, image]));
  const diffs = [];

  for (const target of targetImages) {
    const base = baseByPath.get(target.path);
    if (!base) {
      continue;
    }
    const fnDiff = target.fn - base.fn;
    const fpDiff = target.fp - base.fp;
    // 見逃しと誤検出の合計変化で良し悪しを判定します。
    const score = fnDiff + fpDiff;
    if (score !== 0) {
      diffs.push({ path: target.path, fnDiff, fpDiff, score });
    }
  }

  const toRows = (items) =>
    items
      .map(
        (item) =>
          "<tr>" +
          `<td>${escapeHtml(item.path)}</td>` +
          `<td class="number">${item.fnDiff > 0 ? "+" : ""}${item.fnDiff}</td>` +
          `<td class="number">${item.fpDiff > 0 ? "+" : ""}${item.fpDiff}</td>` +
          "</tr>"
      )
      .join("") ||
    '<tr><td colspan="3" class="empty-message">該当なし</td></tr>';

  const improved = diffs
    .filter((item) => item.score < 0)
    .sort((a, b) => a.score - b.score)
    .slice(0, 15);
  const worsened = diffs
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 15);

  improvedBody.innerHTML = toRows(improved);
  worsenedBody.innerHTML = toRows(worsened);
}

// ------------------------------------------------------------
// 固定プロット・苦手画像
// ------------------------------------------------------------

function renderGallery() {
  const experimentIndex = Number(
    document.getElementById("gallery-experiment").value
  );
  const difficulty = document.getElementById("gallery-difficulty").value;
  const ranking = document.getElementById("gallery-ranking").value;
  const experiment = experiments[experimentIndex];
  const fixedPlots = document.getElementById("fixed-plots");
  const gallery = document.getElementById("gallery");

  if (!experiment || !experiment.images) {
    fixedPlots.innerHTML = "";
    gallery.innerHTML =
      '<p class="empty-message">表示できる画像がありません。</p>';
    return;
  }

  const plotItems = [
    ["dashboard", "評価ダッシュボード"],
    ["pr_curve", "PR曲線"],
  ]
    .filter(([key]) => experiment.images[key])
    .map(
      ([key, label]) =>
        `<figure><a href="${experiment.images[key]}" target="_blank">` +
        `<img src="${experiment.images[key]}" alt="${label}" ` +
        `onerror="this.closest('figure').style.display='none'"></a>` +
        `<figcaption>${label}</figcaption></figure>`
    );
  fixedPlots.innerHTML = plotItems.join("");

  const rankedPaths =
    (experiment.images.ranked &&
      experiment.images.ranked[difficulty] &&
      experiment.images.ranked[difficulty][ranking]) ||
    [];

  if (rankedPaths.length === 0) {
    gallery.innerHTML =
      '<p class="empty-message">この条件の苦手画像はありません。' +
      "（画像はローカルにだけ存在する場合があります）</p>";
    return;
  }

  gallery.innerHTML = rankedPaths
    .map((path, index) => {
      const fileName = path.split("/").pop();
      return (
        `<figure><a href="${path}" target="_blank">` +
        `<img src="${path}" alt="苦手画像 ${index + 1}位" loading="lazy" ` +
        `onerror="this.closest('figure').style.display='none'"></a>` +
        `<figcaption>${index + 1}位 ${escapeHtml(fileName)}</figcaption></figure>`
      );
    })
    .join("");
}


// ------------------------------------------------------------
// 行列ビュー（実験 × 指標）
// ------------------------------------------------------------

function summaryValue(experiment, difficulty, key) {
  const summary = experiment.summary && experiment.summary[difficulty];
  return summary ? summary[key] : null;
}

function meanOf(values) {
  const valid = values.filter((value) => value !== null && value !== undefined);
  if (valid.length === 0) {
    return null;
  }
  return valid.reduce((sum, value) => sum + value, 0) / valid.length;
}

function allCategories() {
  const names = new Set();
  for (const experiment of experiments) {
    const categorySummary = experiment.category_summary || {};
    for (const difficulty of DIFFICULTIES) {
      Object.keys(categorySummary[difficulty] || {}).forEach((name) =>
        names.add(name)
      );
    }
    const perImage = experiment.per_image || {};
    for (const difficulty of DIFFICULTIES) {
      (perImage[difficulty] || []).forEach((image) => {
        if (image.cat) {
          names.add(image.cat);
        }
      });
    }
  }
  // 番号順（0--Parade, 1--Handshaking, ...）に並べます。
  return [...names].sort((a, b) =>
    a.localeCompare(b, undefined, { numeric: true })
  );
}

function matrixColumns(group, difficulty, metric) {
  if (group === "overall") {
    return [
      {
        label: "AP平均",
        value: (experiment) =>
          meanOf(DIFFICULTIES.map((d) => apOf(experiment, d))),
      },
      {
        label: "F1平均",
        value: (experiment) =>
          meanOf(DIFFICULTIES.map((d) => summaryValue(experiment, d, "f1"))),
      },
      ...DIFFICULTIES.map((d) => ({
        label: `AP ${DIFFICULTY_LABELS[d]}`,
        value: (experiment) => apOf(experiment, d),
      })),
      ...DIFFICULTIES.map((d) => ({
        label: `Recall ${DIFFICULTY_LABELS[d]}`,
        value: (experiment) => summaryValue(experiment, d, "recall"),
      })),
    ];
  }
  if (group === "difficulty") {
    const metrics = [
      ["ap_50", "AP"],
      ["precision", "Precision"],
      ["recall", "Recall"],
      ["f1", "F1"],
    ];
    const columns = [];
    for (const d of DIFFICULTIES) {
      for (const [key, label] of metrics) {
        columns.push({
          label: `${DIFFICULTY_LABELS[d]} ${label}`,
          value: (experiment) => summaryValue(experiment, d, key),
        });
      }
    }
    return columns;
  }
  // カテゴリ別: 列がカテゴリ、値は選択した難易度・指標です。
  return allCategories().map((category) => ({
    label: category,
    value: (experiment) => {
      const entry =
        experiment.category_summary &&
        experiment.category_summary[difficulty] &&
        experiment.category_summary[difficulty][category];
      return entry ? entry[metric] : null;
    },
  }));
}

function renderMatrix() {
  const group = document.getElementById("matrix-group").value;
  const difficulty = document.getElementById("matrix-difficulty").value;
  const metric = document.getElementById("matrix-metric").value;
  const isCategory = group === "category";
  document.getElementById("matrix-difficulty-label").hidden = !isCategory;
  document.getElementById("matrix-metric-label").hidden = !isCategory;

  const columns = matrixColumns(group, difficulty, metric);
  const thead = document.querySelector("#matrix-table thead");
  const tbody = document.querySelector("#matrix-table tbody");

  thead.innerHTML =
    "<tr><th>実験</th>" +
    columns.map((column) => `<th>${escapeHtml(column.label)}</th>`).join("") +
    "</tr>";

  const baseline = experiments[0];
  tbody.innerHTML = experiments
    .map((experiment, index) => {
      const cells = columns
        .map((column) => {
          const value = column.value(experiment);
          const baseValue =
            index > 0 && baseline ? column.value(baseline) : null;
          return diffCell(value, baseValue);
        })
        .join("");
      return (
        `<tr><td><strong>${escapeHtml(experiment.name)}</strong></td>` +
        cells +
        "</tr>"
      );
    })
    .join("");
}

// ------------------------------------------------------------
// カテゴリ別（場面ごと）
// ------------------------------------------------------------

function renderCategoryNames() {
  const select = document.getElementById("category-name");
  const categories = allCategories();
  select.innerHTML = categories
    .map(
      (category) =>
        `<option value="${escapeHtml(category)}">${escapeHtml(category)}</option>`
    )
    .join("");
}

function renderCategory() {
  const experimentIndex = Number(
    document.getElementById("category-experiment").value
  );
  const difficulty = document.getElementById("category-difficulty").value;
  const category = document.getElementById("category-name").value;
  const sortKey = document.getElementById("category-sort").value;
  const experiment = experiments[experimentIndex];
  const summaryLine = document.getElementById("category-summary-line");
  const gallery = document.getElementById("category-gallery");
  const tbody = document.querySelector("#category-table tbody");

  if (!experiment || !category) {
    summaryLine.textContent = "表示できるカテゴリがありません。";
    gallery.innerHTML = "";
    tbody.innerHTML = "";
    return;
  }

  const entry =
    experiment.category_summary &&
    experiment.category_summary[difficulty] &&
    experiment.category_summary[difficulty][category];
  summaryLine.textContent = entry
    ? `${category}（${DIFFICULTY_LABELS[difficulty]}）: ` +
      `AP ${formatNumber(entry.ap)} / Precision ${formatNumber(entry.p)} / ` +
      `Recall ${formatNumber(entry.r)} / F1 ${formatNumber(entry.f1)} / ` +
      `TP ${entry.tp} / FP ${entry.fp} / FN ${entry.fn} / ` +
      `GT ${entry.gt}件・${entry.images}枚`
    : `${category}（${DIFFICULTY_LABELS[difficulty]}）: ` +
      "カテゴリ別要約がありません（旧形式の実験です）。";

  const focusPaths =
    (experiment.images &&
      experiment.images.focus &&
      experiment.images.focus[category] &&
      experiment.images.focus[category][difficulty]) ||
    [];
  gallery.innerHTML = focusPaths
    .map((path) => {
      const fileName = path.split("/").pop();
      return (
        `<figure><a href="${path}" target="_blank">` +
        `<img src="${path}" alt="${escapeHtml(fileName)}" loading="lazy" ` +
        `onerror="this.closest('figure').style.display='none'"></a>` +
        `<figcaption>${escapeHtml(fileName)}</figcaption></figure>`
      );
    })
    .join("");

  const images = (
    (experiment.per_image && experiment.per_image[difficulty]) ||
    []
  ).filter((image) => image.cat === category);

  if (images.length === 0) {
    tbody.innerHTML =
      '<tr><td colspan="8" class="empty-message">' +
      "per_image.csvがある実験を選んでください。</td></tr>";
    return;
  }

  const sorted = [...images].sort((a, b) => {
    if (sortKey === "f1") {
      return a.f1 - b.f1;
    }
    return b[sortKey] - a[sortKey];
  });

  tbody.innerHTML = sorted
    .map(
      (image) =>
        "<tr>" +
        `<td>${escapeHtml(image.path)}</td>` +
        `<td class="number">${image.gt}</td>` +
        `<td class="number">${image.tp}</td>` +
        `<td class="number">${image.fp}</td>` +
        `<td class="number">${image.fn}</td>` +
        `<td class="number">${formatNumber(image.p)}</td>` +
        `<td class="number">${formatNumber(image.r)}</td>` +
        `<td class="number">${formatNumber(image.f1)}</td>` +
        "</tr>"
    )
    .join("");
}

// ------------------------------------------------------------
// 初期化
// ------------------------------------------------------------

function initialize() {
  const status = document.getElementById("data-status");
  if (isSample) {
    status.textContent =
      "サンプルデータを表示しています。実験を記録して " +
      "python tools/build_viewer_data.py を実行すると実データに切り替わります。";
  } else {
    status.textContent =
      `実験 ${experiments.length} 件を表示しています` +
      `（生成: ${data.generated_at || "-"}）`;
  }

  renderExperimentTable();
  renderMatrix();
  renderApChart();
  renderPrChecks();
  renderPrChart();

  fillExperimentSelect("diff-base", 0);
  fillExperimentSelect("diff-target", experiments.length - 1);
  fillExperimentSelect("gallery-experiment", experiments.length - 1);
  fillExperimentSelect("category-experiment", experiments.length - 1);
  renderCategoryNames();
  renderDiff();
  renderGallery();
  renderCategory();

  document
    .querySelectorAll("#pr-difficulty-checks input")
    .forEach((input) => input.addEventListener("change", renderPrChart));
  for (const id of ["matrix-group", "matrix-difficulty", "matrix-metric"]) {
    document.getElementById(id).addEventListener("change", renderMatrix);
  }
  for (const id of [
    "category-experiment",
    "category-difficulty",
    "category-name",
    "category-sort",
  ]) {
    document.getElementById(id).addEventListener("change", renderCategory);
  }
  for (const id of ["diff-base", "diff-target", "diff-difficulty"]) {
    document.getElementById(id).addEventListener("change", renderDiff);
  }
  for (const id of [
    "gallery-experiment",
    "gallery-difficulty",
    "gallery-ranking",
  ]) {
    document.getElementById(id).addEventListener("change", renderGallery);
  }
}

initialize();
