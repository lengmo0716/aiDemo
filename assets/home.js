(() => {
  "use strict";

  for (const model of window.ModelCatalog) {
    const card = document.createElement("a");
    card.className = "model-card";
    card.href = model.id + ".html";

    const heading = document.createElement("div");
    heading.className = "model-card-heading";
    const name = document.createElement("h3");
    name.textContent = model.name;
    const arrow = document.createElement("span");
    arrow.className = "model-card-arrow";
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = "↗";
    heading.append(name, arrow);

    const english = document.createElement("p");
    english.className = "card-english";
    english.textContent = model.english;
    const summary = document.createElement("p");
    summary.textContent = model.summary;

    card.append(heading, english, summary);
    document.getElementById(model.category + "-models").append(card);
  }

  function plot(id, regression) {
    const canvas = document.getElementById(id);
    const ctx = canvas.getContext("2d");
    const width = canvas.width;
    const height = canvas.height;
    const left = 25;
    const bottom = height - 17;
    const top = 10;
    const right = width - 14;

    function path(points, color, lineWidth, dash = []) {
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.setLineDash(dash);
      ctx.beginPath();
      points.forEach(([x, y], i) => i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = regression ? "#f5fbfa" : "#f9f7ff";
    ctx.fillRect(0, 0, width, height);
    if (!regression) {
      ctx.fillStyle = "#eaf7f3";
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(105, 0);
      ctx.lineTo(389, height);
      ctx.lineTo(0, height);
      ctx.fill();
    }
    for (let x = left + 27; x < right; x += 31) path([[x, top], [x, bottom]], "#dcd8eb", 0.6);
    for (let y = top + 18; y < bottom; y += 21) path([[left, y], [right, y]], "#dcd8eb", 0.6);
    path([[left, top], [left, bottom], [right, bottom]], "#b5aecb", 1);

    const a = [[180, 36], [216, 45], [236, 22], [258, 60], [274, 37], [284, 80], [303, 52], [316, 31], [331, 65], [345, 88], [358, 52], [369, 76], [391, 59], [414, 92], [394, 30], [321, 104]];
    const b = [[56, 42], [68, 75], [82, 53], [94, 93], [106, 69], [124, 115], [132, 84], [151, 57], [153, 95], [171, 124], [189, 91], [198, 114], [222, 126], [247, 110], [262, 124], [89, 116]];
    const regressionPoints = [[49, 123], [68, 104], [85, 116], [100, 93], [118, 104], [139, 77], [160, 97], [183, 83], [208, 91], [221, 62], [242, 74], [259, 48], [282, 60], [306, 67], [328, 46], [346, 26], [369, 45], [389, 25], [412, 32]];
    if (regression) path([[43, 120], [422, 24]], "#0d8d80", 2.5);
    else path([[123, top], [357, bottom]], "#7457d3", 1.75, [6, 4]);

    function dots(points, fill) {
      for (const [x, y] of points) {
        ctx.beginPath();
        ctx.arc(x, y, 3.7, 0, 2 * Math.PI);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = "#fff";
        ctx.stroke();
      }
    }

    if (regression) dots(regressionPoints, "#279c91");
    else {
      dots(a, "#785bdf");
      dots(b, "#119487");
    }
  }

  plot("overview-classification", false);
  plot("overview-regression", true);
})();
