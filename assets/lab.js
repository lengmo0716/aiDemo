(() => {
  "use strict";

  const catalog = window.ModelCatalog;
  const model = catalog.find(entry => entry.id === document.body.dataset.model);
  const classification = model.category === "classification";
  const learning = window.ModelLearning;
  const byId = id => document.getElementById(id);
  const setText = (id, text) => { byId(id).textContent = text; };
  const canvas = byId("plot");
  const context = canvas.getContext("2d");
  const background = document.createElement("canvas");
  const backgroundContext = background.getContext("2d");
  const dataset = byId("dataset");
  const seedStart = 15371;
  const initialQuery = { x: 0.55, y: 0.25 };
  const color = { purple: "#7356d5", teal: "#118d7e", ink: "#231e3d", muted: "#595470", grid: "#dedbea" };
  const params = {};
  const inputs = new Map();
  let seed = seedStart;
  let query = { ...initialQuery };
  let points;
  let fit;
  let plotArea;
  let drawSize;
  let pending = 0;

  function writeList(id, items) {
    for (const text of items) {
      const item = document.createElement("li");
      item.textContent = text;
      byId(id).append(item);
    }
  }

  setText("english-name", model.english);
  setText("model-intro", model.intro);
  setText("lab-instruction", model.instruction);
  setText("principle", model.principle);
  setText("formula", model.formula);
  setText("formula-note", model.formulaNote);
  setText("code-description", classification
    ? "用雙月形資料訓練分類器，並使用保留的測試集計算準確率。範例使用 NumPy 和 scikit-learn。"
    : "用合成資料訓練迴歸模型，並使用保留的測試集計算均方根誤差（RMSE）。範例使用 NumPy 和 scikit-learn。");
  setText("python-code", model.code);
  setText("plot-help", classification
    ? "點擊圖表或在圖表上按方向鍵，移動待測樣本。背景顏色代表模型判定的類別。"
    : "點擊圖表或在圖表上按左右方向鍵，更換待測 x。訓練 RMSE 以原目標值的單位表示。");
  canvas.setAttribute("aria-describedby", "plot-help");
  writeList("steps", model.steps);
  writeList("advantages", model.advantages);
  writeList("limitations", model.limitations);

  const navigation = byId("model-navigation");
  const modelIndex = catalog.indexOf(model);
  for (const [other, prefix] of [[catalog[modelIndex - 1], "← "], [catalog[modelIndex + 1], "→ "]]) {
    if (!other) continue;
    const link = document.createElement("a");
    link.className = "button small";
    link.href = other.id + ".html";
    link.textContent = prefix + other.name;
    navigation.append(link);
  }
  const overview = document.createElement("a");
  overview.className = "button small";
  overview.href = "index.html#" + model.category;
  overview.textContent = "回模型列表";
  navigation.append(overview);

  function addLegend(label, style) {
    const item = document.createElement("span");
    item.className = "legend-item";
    const marker = document.createElement("span");
    marker.className = "plot-dot " + style;
    marker.setAttribute("aria-hidden", "true");
    item.append(marker, label);
    byId("plot-legend").append(item);
  }

  if (classification) {
    addLegend("類別 A", "purple");
    addLegend("類別 B", "teal");
    addLegend("決策邊界", "fit");
    if (model.id === "svm") {
      addLegend("支援向量", "support");
      addLegend("間隔等高線", "margin");
    }
  } else {
    addLegend("訓練資料", "teal");
    addLegend("擬合曲線", "fit");
  }
  addLegend("待測樣本", "query");

  function addOptions(select, options) {
    for (const [key, label] of options) select.add(new Option(label, key));
  }

  addOptions(dataset, model.datasets);
  dataset.addEventListener("change", queueFit);

  function inputDisplay(control, value) {
    if (control.step >= 1) return String(value);
    if (control.step === 0.1 || control.step === 0.5) return Number(value).toFixed(1);
    return Number(value).toFixed(2);
  }

  for (const control of model.controls) {
    const label = document.createElement("label");
    label.className = "control";
    const title = document.createElement("span");
    title.className = "control-heading";
    const name = document.createElement("span");
    name.textContent = control.label;
    title.append(name);
    label.append(title);

    let input;
    let output;
    if (control.options) {
      input = document.createElement("select");
      addOptions(input, control.options);
    } else {
      input = document.createElement("input");
      input.type = "range";
      input.min = control.min;
      input.max = control.max;
      input.step = control.step;
      output = document.createElement("span");
      output.className = "control-output";
      output.setAttribute("aria-hidden", "true");
      title.append(output);
    }
    label.append(input);
    input.setAttribute("aria-label", control.label);
    if (control.note) {
      const note = document.createElement("span");
      note.id = "note-" + control.key;
      note.className = "control-note";
      note.textContent = control.note;
      input.setAttribute("aria-describedby", note.id);
      label.append(note);
    }
    input.addEventListener(control.options ? "change" : "input", () => {
      params[control.key] = control.options ? input.value : Number(input.value);
      if (output) output.textContent = inputDisplay(control, input.value);
      queueFit();
    });
    inputs.set(control.key, { input, output });
    byId("parameters").append(label);
  }

  function reset() {
    dataset.value = model.dataset;
    query = { ...initialQuery };
    seed = seedStart;
    for (const control of model.controls) {
      params[control.key] = control.value;
      const { input, output } = inputs.get(control.key);
      input.value = control.value;
      if (output) output.textContent = inputDisplay(control, control.value);
    }
    queueFit();
  }

  byId("reset").addEventListener("click", reset);
  byId("resample").addEventListener("click", () => {
    seed += 811;
    queueFit();
  });

  function queueFit() {
    if (pending) return;
    pending = requestAnimationFrame(() => {
      pending = 0;
      points = classification
        ? learning.classificationSamples(dataset.value, seed)
        : learning.regressionSamples(dataset.value, seed, params.noise ?? 0.65);
      fit = learning.fit(model.id, points, params, seed);
      buildPlot();
      renderResults();
    });
  }

  function resizePlot() {
    if (!fit) return;
    const width = Math.round(canvas.clientWidth);
    const height = Math.round(canvas.clientHeight);
    if (drawSize && width === drawSize.width && height === drawSize.height && devicePixelRatio === drawSize.pixelRatio) return;
    buildPlot();
  }

  new ResizeObserver(resizePlot).observe(canvas);
  window.addEventListener("resize", resizePlot);

  function buildPlot() {
    const width = Math.round(canvas.clientWidth);
    const height = Math.round(canvas.clientHeight);
    if (width === 0 || height === 0) return;
    const pixelRatio = devicePixelRatio || 1;
    drawSize = { width, height, pixelRatio };
    canvas.width = background.width = Math.round(width * pixelRatio);
    canvas.height = background.height = Math.round(height * pixelRatio);
    const ctx = backgroundContext;
    ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);

    const minX = -3.2;
    const maxX = 3.2;
    let minY = -3.2;
    let maxY = 3.2;
    if (!classification) {
      const sampled = Array.from({ length: 65 }, (_, i) => fit.predict(minX + i * (maxX - minX) / 64));
      const allY = [...sampled, ...points.map(point => point.y)];
      minY = Math.min(-4, Math.min(...allY) - 0.55);
      maxY = Math.max(5, Math.max(...allY) + 0.55);
    }

    const left = 48;
    const right = width - 14;
    const top = 12;
    const bottom = height - 45;
    const px = x => left + (x - minX) * (right - left) / (maxX - minX);
    const py = y => bottom - (y - minY) * (bottom - top) / (maxY - minY);
    const dx = pixel => minX + (pixel - left) * (maxX - minX) / (right - left);
    const dy = pixel => minY + (bottom - pixel) * (maxY - minY) / (bottom - top);
    plotArea = { left, right, top, bottom, minX, maxX, minY, maxY, px, py, dx, dy };

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#fbfaff";
    ctx.fillRect(left, top, right - left, bottom - top);

    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, right - left, bottom - top);
    ctx.clip();
    const field = classification ? prepareField(ctx) : null;
    drawGrid(ctx);
    if (field) {
      if (model.id === "svm") {
        drawContour(ctx, field, -1, "#776c97", [4, 4]);
        drawContour(ctx, field, 1, "#776c97", [4, 4]);
      }
      drawContour(ctx, field, 0, "#5944ac");
    } else {
      drawRegression(ctx);
    }
    for (const point of points) {
      const fill = classification && point.label === 0 ? color.purple : color.teal;
      circle(ctx, px(point.x), py(point.y), 3.7, fill, "#fff", 0.85);
    }
    if (fit.support) {
      for (const point of fit.support) circle(ctx, px(point.x), py(point.y), 6.2, null, color.ink, 1);
    }
    ctx.restore();
    drawAxes(ctx);
    drawForeground();
  }

  function prepareField(ctx) {
    const { left, right, top, bottom, dx, dy } = plotArea;
    const columns = 60;
    const rows = 42;
    const xStep = (right - left) / columns;
    const yStep = (bottom - top) / rows;
    const field = Array.from({ length: rows + 1 }, (_, row) =>
      Array.from({ length: columns + 1 }, (_, column) =>
        fit.score(dx(left + column * xStep), dy(top + row * yStep))));
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const sum = field[row][column] + field[row][column + 1] + field[row + 1][column] + field[row + 1][column + 1];
        ctx.fillStyle = sum >= 0 ? "#e3f5f0" : "#eee9fc";
        ctx.fillRect(left + column * xStep, top + row * yStep, xStep + 0.6, yStep + 0.6);
      }
    }
    return { field, columns, rows, xStep, yStep };
  }

  function drawContour(ctx, grid, level, stroke, dash = []) {
    const { left, top } = plotArea;
    const { field, columns, rows, xStep, yStep } = grid;
    const corners = [[0, 0], [1, 0], [1, 1], [0, 1]];
    ctx.save();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = level === 0 ? 1.65 : 1.1;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const values = corners.map(([x, y]) => field[row + y][column + x] - level);
        const crossings = [];
        for (let i = 0; i < 4; i++) {
          const next = (i + 1) % 4;
          if ((values[i] >= 0) === (values[next] >= 0)) continue;
          const fraction = values[i] / (values[i] - values[next]);
          const [ax, ay] = corners[i];
          const [bx, by] = corners[next];
          crossings.push([
            left + xStep * (column + ax + (bx - ax) * fraction),
            top + yStep * (row + ay + (by - ay) * fraction)
          ]);
        }
        for (let i = 0; i + 1 < crossings.length; i += 2) {
          ctx.moveTo(...crossings[i]);
          ctx.lineTo(...crossings[i + 1]);
        }
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  function ticksY() {
    if (classification) return [-3, -2, -1, 0, 1, 2, 3];
    const { minY, maxY } = plotArea;
    const range = maxY - minY;
    const step = range > 14 ? 4 : 2;
    const ticks = [];
    for (let value = Math.ceil(minY / step) * step; value <= maxY; value += step) ticks.push(value);
    return ticks;
  }

  function drawGrid(ctx) {
    const { left, right, top, bottom, px, py } = plotArea;
    ctx.beginPath();
    ctx.strokeStyle = color.grid;
    ctx.lineWidth = 0.75;
    for (let x = -3; x <= 3; x++) {
      ctx.moveTo(px(x), top);
      ctx.lineTo(px(x), bottom);
    }
    for (const y of ticksY()) {
      ctx.moveTo(left, py(y));
      ctx.lineTo(right, py(y));
    }
    ctx.stroke();
  }

  function drawAxes(ctx) {
    const { left, right, top, bottom, px, py } = plotArea;
    ctx.strokeStyle = "#aaa3bd";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, top);
    ctx.lineTo(left, bottom);
    ctx.lineTo(right, bottom);
    ctx.stroke();

    ctx.fillStyle = color.muted;
    ctx.font = '11px "Segoe UI", "Microsoft JhengHei", sans-serif';
    ctx.textAlign = "center";
    for (let x = -3; x <= 3; x++) ctx.fillText(x, px(x), bottom + 15);
    ctx.fillText(classification ? "特徵 1" : "特徵 x", (left + right) / 2, bottom + 33);
    ctx.textAlign = "right";
    for (const y of ticksY()) ctx.fillText(y, left - 7, py(y) + 4);
    ctx.save();
    ctx.translate(12, (top + bottom) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText(classification ? "特徵 2" : "目標值 y", 0, 0);
    ctx.restore();
  }

  function drawRegression(ctx) {
    const { minX, maxX, px, py } = plotArea;
    ctx.beginPath();
    ctx.strokeStyle = color.purple;
    ctx.lineWidth = 2.5;
    for (let i = 0; i <= 120; i++) {
      const x = minX + (maxX - minX) * i / 120;
      if (i === 0) ctx.moveTo(px(x), py(fit.predict(x)));
      else ctx.lineTo(px(x), py(fit.predict(x)));
    }
    ctx.stroke();
  }

  function circle(ctx, x, y, radius, fill, stroke, width = 1) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      ctx.stroke();
    }
  }

  function drawForeground() {
    if (!plotArea) return;
    const { px, py, left, right, top, bottom } = plotArea;
    const { width, height } = drawSize;
    context.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
    context.drawImage(background, 0, 0, width, height);
    context.save();
    context.beginPath();
    context.rect(left, top, right - left, bottom - top);
    context.clip();
    const qx = px(query.x);
    const qy = py(classification ? query.y : fit.predict(query.x));
    context.beginPath();
    context.strokeStyle = "#514975";
    context.lineWidth = 1;
    context.setLineDash([4, 4]);
    if (model.id === "knn") {
      for (const point of fit.neighbors(query.x, query.y)) {
        context.moveTo(qx, qy);
        context.lineTo(px(point.x), py(point.y));
      }
    } else if (!classification) {
      context.moveTo(qx, top);
      context.lineTo(qx, bottom);
    }
    context.stroke();
    context.setLineDash([]);
    circle(context, qx, qy, 6.1, "#fff", color.ink, 2);
    context.restore();
  }

  function addMetric(label, value) {
    const box = document.createElement("div");
    box.className = "metric";
    const name = document.createElement("span");
    name.textContent = label;
    const number = document.createElement("strong");
    number.textContent = value;
    box.append(name, number);
    byId("results").append(box);
  }

  function percent(value) {
    return (value * 100).toFixed(1) + "%";
  }

  function renderResults() {
    byId("results").replaceChildren();
    if (classification) {
      const classify = (x, y) => Number(fit.score(x, y) >= 0);
      const correct = points.filter(point => classify(point.x, point.y) === point.label).length;
      addMetric("訓練準確率", percent(correct / points.length));
      addMetric("待測類別", classify(query.x, query.y) ? "B" : "A");
      if (model.id === "logistic") addMetric("待測 B 類機率", percent(fit.probability(query.x, query.y)));
      if (model.id === "decision-tree") addMetric("葉內 B 類占比", percent(fit.probability(query.x, query.y)));
      if (model.id === "knn" || model.id === "random-forest") {
        addMetric("B 類得票", fit.votes(query.x, query.y) + " / " + (params.neighbors ?? params.trees));
      }
      if (model.id === "svm") addMetric("支援向量數", String(fit.support.length));
      addMetric("待測座標 (x, y)", query.x.toFixed(2) + ", " + query.y.toFixed(2));
      return;
    }

    const rmse = Math.sqrt(points.reduce((total, point) => total + (point.y - fit.predict(point.x)) ** 2, 0) / points.length);
    addMetric("訓練 RMSE", rmse.toFixed(2));
    addMetric("待測預測值", fit.predict(query.x).toFixed(2));
    addMetric("待測 x", query.x.toFixed(2));
    if (model.id === "linear") addMetric("斜率", fit.coefficients[0].toFixed(2));
    if (model.id === "lasso") addMetric("非零係數", fit.coefficients.filter(value => value !== 0).length + " / " + fit.coefficients.length);

    const coefficients = byId("coefficients");
    coefficients.hidden = model.id === "linear";
    if (coefficients.hidden) return;
    const heading = document.createElement("p");
    heading.textContent = "標準化特徵係數";
    coefficients.replaceChildren(heading);
    fit.coefficients.forEach((value, index) => {
      const badge = document.createElement("span");
      badge.className = "coefficient";
      badge.textContent = "x" + "¹²³⁴⁵⁶"[index] + " " + (Math.abs(value) < 0.0005 ? "0" : value.toFixed(3));
      coefficients.append(badge);
    });
  }

  function moveQuery(x, y) {
    const { minX, maxX, minY, maxY } = plotArea;
    query.x = Math.min(maxX - 0.08, Math.max(minX + 0.08, x));
    if (classification) query.y = Math.min(maxY - 0.08, Math.max(minY + 0.08, y));
    drawForeground();
    renderResults();
  }

  canvas.addEventListener("click", event => {
    if (!plotArea) return;
    const bounds = canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    const { left, right, top, bottom, dx, dy } = plotArea;
    if (x >= left && x <= right && y >= top && y <= bottom) moveQuery(dx(x), dy(y));
  });
  canvas.addEventListener("keydown", event => {
    if (!plotArea) return;
    const keyMoves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
    const direction = keyMoves[event.key];
    if (!direction || (!classification && direction[1])) return;
    event.preventDefault();
    const step = event.shiftKey ? 0.5 : 0.1;
    moveQuery(query.x + direction[0] * step, query.y + direction[1] * step);
  });

  byId("copy-code").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(model.code);
      setText("copy-status", "已複製程式碼。");
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(byId("python-code"));
      selection.removeAllRanges();
      selection.addRange(range);
      const copied = document.execCommand("copy");
      setText("copy-status", copied ? "已複製程式碼。" : "已選取程式碼，請使用 Ctrl+C 或 ⌘C 複製。");
    }
  });

  reset();
})();
