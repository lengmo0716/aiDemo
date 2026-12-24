(() => {
  "use strict";

  function randomGenerator(initialSeed) {
    let seed = initialSeed >>> 0;
    return () => {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
  }

  function normal(random) {
    return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  }

  function classificationSamples(preset, seed) {
    const random = randomGenerator(seed);
    return Array.from({ length: 76 }, (_, index) => {
      const label = index % 2;
      const side = label === 1 ? 1 : -1;
      let x;
      let y;
      if (preset === "moons") {
        const angle = random() * Math.PI;
        x = (label ? -Math.cos(angle) : Math.cos(angle)) * 1.55 + side * 0.58 + 0.24 * normal(random);
        y = side * (0.44 - Math.sin(angle) * 1.48) + 0.24 * normal(random);
      } else if (preset === "xor") {
        const horizontal = Math.floor(index / 2) % 2 ? 1 : -1;
        x = horizontal * 1.18 + 0.48 * normal(random);
        y = horizontal * side * 1.05 + 0.47 * normal(random);
      } else {
        x = side * 1.1 + 0.77 * normal(random);
        y = side * 0.85 + 0.72 * normal(random);
      }
      return { x: Math.max(-2.9, Math.min(2.9, x)), y: Math.max(-2.9, Math.min(2.9, y)), label };
    });
  }

  function regressionSamples(preset, seed, noise) {
    const random = randomGenerator(seed);
    return Array.from({ length: 56 }, (_, index) => {
      const x = -2.9 + (index + random()) * 5.8 / 56;
      let trend = 1.23 * x + 0.65;
      if (preset === "curve") trend = 0.44 * x * x + 0.68 * x - 0.55;
      if (preset === "wave") trend = 1.7 * Math.sin(1.5 * x) + 0.5 * x;
      return { x, y: trend + noise * normal(random) };
    });
  }

  function logistic(points, threshold) {
    const sigmoid = z => 1 / (1 + Math.exp(-z));
    let wx = 0;
    let wy = 0;
    let bias = 0;
    for (let iteration = 0; iteration < 450; iteration++) {
      let dx = 0;
      let dy = 0;
      let db = 0;
      for (const point of points) {
        const error = sigmoid(wx * point.x + wy * point.y + bias) - point.label;
        dx += error * point.x;
        dy += error * point.y;
        db += error;
      }
      wx -= 0.3 * (dx / points.length + 0.02 * wx);
      wy -= 0.3 * (dy / points.length + 0.02 * wy);
      bias -= 0.3 * db / points.length;
    }
    const probability = (x, y) => sigmoid(wx * x + wy * y + bias);
    return { score: (x, y) => probability(x, y) - threshold, probability };
  }

  function tree(points, maxDepth, random = null, depth = 0) {
    const positive = points.reduce((sum, point) => sum + point.label, 0);
    const probability = positive / points.length;
    const leaf = { probability };
    const minLeaf = 3;
    if (depth >= maxDepth || points.length < minLeaf * 2 || probability === 0 || probability === 1) return leaf;

    let best = null;
    let bestImpurity = points.length * probability * (1 - probability);
    const axes = random ? [random() < 0.5 ? "x" : "y"] : ["x", "y"];
    for (const axis of axes) {
      const sorted = [...points].sort((a, b) => a[axis] - b[axis]);
      let leftPositive = 0;
      for (let count = 1; count < sorted.length; count++) {
        leftPositive += sorted[count - 1].label;
        const rightCount = sorted.length - count;
        if (count < minLeaf || rightCount < minLeaf || sorted[count - 1][axis] === sorted[count][axis]) continue;
        const rightPositive = positive - leftPositive;
        const impurity = leftPositive * (1 - leftPositive / count) + rightPositive * (1 - rightPositive / rightCount);
        if (impurity >= bestImpurity - 1e-9) continue;
        bestImpurity = impurity;
        best = { axis, cutoff: (sorted[count - 1][axis] + sorted[count][axis]) / 2 };
      }
    }
    if (!best) return leaf;

    const left = [];
    const right = [];
    for (const point of points) {
      (point[best.axis] <= best.cutoff ? left : right).push(point);
    }
    return {
      ...best,
      left: tree(left, maxDepth, random, depth + 1),
      right: tree(right, maxDepth, random, depth + 1)
    };
  }

  function treeProbability(node, x, y) {
    while (node.axis) {
      const value = node.axis === "x" ? x : y;
      node = value <= node.cutoff ? node.left : node.right;
    }
    return node.probability;
  }

  function decisionTree(points, depth) {
    const root = tree(points, depth);
    const probability = (x, y) => treeProbability(root, x, y);
    return { score: (x, y) => probability(x, y) - 0.5, probability };
  }

  function randomForest(points, count, seed) {
    const random = randomGenerator(seed + 319);
    const trees = Array.from({ length: count }, () => {
      const bootstrap = Array.from({ length: points.length }, () => points[Math.floor(random() * points.length)]);
      return tree(bootstrap, 5, random);
    });
    const votes = (x, y) => trees.reduce((total, root) => total + Number(treeProbability(root, x, y) >= 0.5), 0);
    return { score: (x, y) => votes(x, y) / count - 0.5, votes };
  }

  function knn(points, count) {
    const neighbors = (x, y) => points.map(point => ({
      point,
      distance: (point.x - x) ** 2 + (point.y - y) ** 2
    })).sort((a, b) => a.distance - b.distance).slice(0, count).map(entry => entry.point);
    const votes = (x, y) => neighbors(x, y).reduce((total, point) => total + point.label, 0);
    return { score: (x, y) => votes(x, y) / count - 0.5, neighbors, votes };
  }

  function svm(points, cost, kernelName) {
    const kernel = kernelName === "linear"
      ? (x, y, px, py) => x * px + y * py
      : (x, y, px, py) => Math.exp(-0.65 * ((x - px) ** 2 + (y - py) ** 2));
    const n = points.length;
    const labels = points.map(point => point.label * 2 - 1);
    const kernels = points.map(a => points.map(b => kernel(a.x, a.y, b.x, b.y)));
    const weights = new Float64Array(n);
    const scores = new Float64Array(n);
    let bias = 0;

    // 改動一對雙對偶係數，讓 Σ αᵢyᵢ = 0 的限制保持成立。
    function step(i, j, errorI) {
      if (i === j) return false;
      const yi = labels[i];
      const yj = labels[j];
      const ai = weights[i];
      const aj = weights[j];
      const low = yi === yj ? Math.max(0, ai + aj - cost) : Math.max(0, aj - ai);
      const high = yi === yj ? Math.min(cost, ai + aj) : Math.min(cost, cost + aj - ai);
      const eta = kernels[i][i] + kernels[j][j] - 2 * kernels[i][j];
      if (high - low < 1e-8 || eta < 1e-10) return false;

      const errorJ = scores[j] - yj;
      const nextJ = Math.min(high, Math.max(low, aj + yj * (errorI - errorJ) / eta));
      if (Math.abs(nextJ - aj) < 1e-6) return false;

      const nextI = ai + yi * yj * (aj - nextJ);
      const changeI = yi * (nextI - ai);
      const changeJ = yj * (nextJ - aj);
      const biasI = bias - errorI - changeI * kernels[i][i] - changeJ * kernels[i][j];
      const biasJ = bias - errorJ - changeI * kernels[i][j] - changeJ * kernels[j][j];
      let nextBias = (biasI + biasJ) / 2;
      if (nextI > 1e-7 && nextI < cost - 1e-7) nextBias = biasI;
      else if (nextJ > 1e-7 && nextJ < cost - 1e-7) nextBias = biasJ;

      for (let p = 0; p < n; p++) {
        scores[p] += changeI * kernels[i][p] + changeJ * kernels[j][p] + nextBias - bias;
      }
      weights[i] = nextI;
      weights[j] = nextJ;
      bias = nextBias;
      return true;
    }

    for (let pass = 0; pass < 110; pass++) {
      let changes = 0;
      for (let i = 0; i < n; i++) {
        const error = scores[i] - labels[i];
        const violation = labels[i] * error;
        if (!((violation < -0.001 && weights[i] < cost - 1e-7) || (violation > 0.001 && weights[i] > 1e-7))) continue;

        let farthest = i;
        let largest = -1;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const gap = Math.abs(error - (scores[j] - labels[j]));
          if (gap > largest) {
            farthest = j;
            largest = gap;
          }
        }
        if (step(i, farthest, error)) {
          changes++;
          continue;
        }
        for (let offset = 1; offset < n; offset++) {
          if (step(i, (i + offset) % n, error)) {
            changes++;
            break;
          }
        }
      }
      if (changes === 0) break;
    }

    const support = points.flatMap((point, index) => weights[index] > 1e-6
      ? [{ point, weight: weights[index] * labels[index] }] : []);
    const score = (x, y) => support.reduce((sum, entry) =>
      sum + entry.weight * kernel(x, y, entry.point.x, entry.point.y), bias);
    return { score, support: support.map(entry => entry.point) };
  }

  function leastSquares(points) {
    const mx = points.reduce((sum, point) => sum + point.x, 0) / points.length;
    const my = points.reduce((sum, point) => sum + point.y, 0) / points.length;
    let variance = 0;
    let covariance = 0;
    for (const point of points) {
      variance += (point.x - mx) ** 2;
      covariance += (point.x - mx) * (point.y - my);
    }
    const slope = covariance / variance;
    const intercept = my - slope * mx;
    return { predict: x => intercept + slope * x, coefficients: [slope], intercept };
  }

  function ridgeCoefficients(columns, target, alpha) {
    const dot = (left, right) => left.reduce((sum, value, index) => sum + value * right[index], 0);
    const matrix = columns.map((column, i) => [
      ...columns.map((other, j) => dot(column, other) + (i === j ? alpha : 0)),
      dot(column, target)
    ]);
    const n = matrix.length;
    // α 大於零，Gram 矩陣加上 αI 後是正定的。
    for (let i = 0; i < n; i++) {
      for (let row = i + 1; row < n; row++) {
        const ratio = matrix[row][i] / matrix[i][i];
        for (let col = i; col <= n; col++) matrix[row][col] -= ratio * matrix[i][col];
      }
    }
    const coefficients = Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
      let residual = matrix[i][n];
      for (let col = i + 1; col < n; col++) residual -= matrix[i][col] * coefficients[col];
      coefficients[i] = residual / matrix[i][i];
    }
    return coefficients;
  }

  function lassoCoefficients(columns, target, alpha) {
    const residuals = [...target];
    const coefficients = columns.map(() => 0);
    for (let iteration = 0; iteration < 1800; iteration++) {
      let largestChange = 0;
      columns.forEach((column, index) => {
        const partial = column.reduce((sum, value, i) => sum + residuals[i] * value, 0) / column.length + coefficients[index];
        const next = Math.sign(partial) * Math.max(0, Math.abs(partial) - alpha);
        const change = next - coefficients[index];
        if (change === 0) return;
        coefficients[index] = next;
        largestChange = Math.max(largestChange, Math.abs(change));
        for (let i = 0; i < column.length; i++) residuals[i] -= change * column[i];
      });
      if (largestChange < 1e-7) break;
    }
    return coefficients;
  }

  function polynomial(points, degree, alpha, solver) {
    const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
    const columns = Array.from({ length: degree }, (_, i) => {
      const power = i + 1;
      const values = points.map(point => point.x ** power);
      const mean = values.reduce((total, value) => total + value, 0) / values.length;
      const scale = Math.sqrt(values.reduce((total, value) => total + (value - mean) ** 2, 0) / values.length);
      return { power, mean, scale, values: values.map(value => (value - mean) / scale) };
    });
    const coefficients = solver(columns.map(column => column.values), points.map(point => point.y - meanY), alpha);
    const predict = x => columns.reduce((sum, column, i) =>
      sum + coefficients[i] * (x ** column.power - column.mean) / column.scale, meanY);
    return { predict, coefficients, intercept: meanY };
  }

  const fitters = {
    logistic: (points, values) => logistic(points, values.threshold),
    "decision-tree": (points, values) => decisionTree(points, values.depth),
    "random-forest": (points, values, seed) => randomForest(points, values.trees, seed),
    knn: (points, values) => knn(points, values.neighbors),
    svm: (points, values) => svm(points, values.cost, values.kernel),
    linear: points => leastSquares(points),
    lasso: (points, values) => polynomial(points, values.degree, values.alpha, lassoCoefficients),
    ridge: (points, values) => polynomial(points, values.degree, values.alpha, ridgeCoefficients)
  };

  window.ModelLearning = {
    classificationSamples,
    regressionSamples,
    fit: (id, points, values, seed) => fitters[id](points, values, seed)
  };
})();
