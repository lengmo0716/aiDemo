(() => {
  "use strict";

  const classificationData = [
    ["separable", "斜向雙群"],
    ["moons", "雙月形"],
    ["xor", "四象限交錯"]
  ];
  const regressionData = [
    ["linear", "近似線性"],
    ["curve", "平滑彎曲"],
    ["wave", "非線性波形"]
  ];
  const range = (key, label, value, min, max, step, note) => ({ key, label, value, min, max, step, note });
  const noise = range("noise", "資料雜訊", 0.65, 0, 1.8, 0.05, "數值越高，樣本在真實趨勢周圍散布得越開。");
  const degree = range("degree", "多項式次數", 5, 1, 6, 1, "加入 x²、x³ 等特徵，讓擬合曲線能彎曲。");

  function classifierCode(importLine, estimator, scaled = false) {
    const extraImports = scaled ? "\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler" : "";
    const model = scaled ? "make_pipeline(StandardScaler(), " + estimator + ")" : estimator;
    return `from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
${importLine}${extraImports}

X, y = make_moons(n_samples=220, noise=0.25, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = ${model}
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("測試集準確率", accuracy_score(y_test, predictions))
print("新樣本預測", model.predict([[0.2, 0.4]])[0])`;
  }

  function regressionCode(importName, estimator, polynomial = false) {
    const extraImports = polynomial ? "\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import PolynomialFeatures, StandardScaler" : "";
    const model = polynomial ? `make_pipeline(
    PolynomialFeatures(degree=5, include_bias=False),
    StandardScaler(),
    ${estimator},
)` : estimator;
    const trend = polynomial ? "0.44 * x**2 + 0.68 * x - 0.55" : "1.23 * x + 0.65";
    const printCoefficients = polynomial ? `\nprint("標準化特徵係數", model.named_steps["${importName.toLowerCase()}"].coef_)` : "\nprint(\"斜率、截距\", model.coef_[0], model.intercept_)";
    return `import numpy as np
from sklearn.linear_model import ${importName}
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split${extraImports}

rng = np.random.default_rng(42)
x = rng.uniform(-3, 3, 120)
X = x.reshape(-1, 1)
y = ${trend} + rng.normal(0, 0.65, x.size)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = ${model}
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("測試集 RMSE", np.sqrt(mean_squared_error(y_test, predictions)))
print("x = 1.5 預測值", model.predict([[1.5]])[0])${printCoefficients}`;
  }

  const models = [
    {
      id: "logistic", name: "羅吉斯迴歸", english: "Logistic Regression",
      category: "classification", dataset: "separable",
      summary: "用機率估計類別，透過閾值做出分類。",
      intro: "羅吉斯迴歸（也稱邏輯迴歸）將特徵的線性組合轉成類別機率。調整機率閾值，就能觀察哪些樣本從一個類別改判為另一個。",
      instruction: "拖曳機率閾值，觀察直線如何平移，並比較同一個待測樣本的機率與分類結果。",
      controls: [range("threshold", "機率閾值", 0.5, 0.15, 0.85, 0.01, "B 類估計機率達到閾值時，判為 B 類。")],
      principle: "模型先用權重與截距計算線性分數，再用 sigmoid 函數將分數映射到 0 到 1。以對數損失學習參數後，可以依應用成本選擇分類閾值。",
      formula: "p(B | x) = σ(w·x + b) = 1 / (1 + e⁻ᶻ)，z = w·x + b",
      formulaNote: "w 是特徵權重，b 是截距。固定一個機率閾值時，原特徵空間的決策邊界是直線或超平面。",
      steps: ["計算每筆訓練資料的線性分數。", "套用 sigmoid 並最小化對數損失，估計權重與截距。", "將新資料的估計機率與所選閾值比較，得到類別。"],
      advantages: ["訓練與預測通常快速，係數方向容易解讀。", "可用連續的機率估計調整分類閾值。"],
      limitations: ["原始特徵只能形成線性邊界，複雜分布需要特徵轉換。", "極端值、特徵尺度和類別不平衡會影響擬合或閾值表現。"],
      code: classifierCode("from sklearn.linear_model import LogisticRegression", "LogisticRegression(max_iter=1000)", true)
    },
    {
      id: "decision-tree", name: "決策樹", english: "Decision Tree",
      category: "classification", dataset: "xor",
      summary: "用一連串條件拆分資料，由葉節點給出預測。",
      intro: "決策樹反覆用「某個特徵是否小於門檻」分割資料。沿著分支走到底，就能讀出預測依據與結果。",
      instruction: "改變最大深度，觀察矩形分類區域如何分裂。把深度設為 1，比較只有一條分割線時的效果。",
      controls: [range("depth", "最大深度", 4, 1, 7, 1, "深度越高，樹有機會把訓練資料切得更細。")],
      principle: "分類樹挑選能降低子節點不純度的特徵與門檻。分割時考量子節點的樣本數，葉節點以其中的多數類別作為預測。",
      formula: "Gini = 1 − Σ pₖ²",
      formulaNote: "pₖ 是節點內第 k 類的比例。當所有樣本都屬於同一類時，Gini 不純度為 0。",
      steps: ["試算各特徵與候選門檻的加權 Gini 不純度。", "選取最佳分割，對左右子節點遞迴執行，直到達到停止條件。", "讓待測樣本沿條件分支前進，以葉節點內的類別比例判定結果。"],
      advantages: ["分支條件可讀，容易追蹤單筆預測。", "可學習非線性邊界，通常不需要標準化。"],
      limitations: ["深樹容易擬合雜訊，需要限制深度或剪枝。", "資料稍有變動就可能產生不同的分割規則。"],
      code: classifierCode("from sklearn.tree import DecisionTreeClassifier", "DecisionTreeClassifier(max_depth=4, random_state=42)")
    },
    {
      id: "random-forest", name: "隨機森林", english: "Random Forest",
      category: "classification", dataset: "moons",
      summary: "整合不同決策樹的預測，降低單棵樹的波動。",
      intro: "隨機森林用多棵彼此有差異的決策樹共同預測。每棵樹看到不同的抽樣資料，分割時也只考慮部分特徵。",
      instruction: "從一棵樹慢慢提高到多棵，觀察資料相同時森林的決策區域與待測樣本票數如何改變。",
      controls: [range("trees", "樹的數量", 15, 1, 31, 2, "從固定的隨機序列逐棵加入，方便比較整合效果。")],
      principle: "透過有放回抽樣及隨機選取候選特徵，森林讓各棵樹的錯誤不會完全重疊。這裡用各樹的預測類別投票，常見實作也可平均各樹的類別機率。",
      formula: "投票比例(B) = 預測 B 的樹數 / 全部樹數",
      formulaNote: "瀏覽器實驗以類別票數決定預測。下方 scikit-learn 範例採用各樹的平均類別機率。",
      steps: ["對訓練資料做有放回抽樣，為每棵樹建立資料集。", "在每個分割節點隨機抽取候選特徵，以其中最好的切點分割。", "彙整所有樹的預測，輸出整體預測類別。"],
      advantages: ["通常比單棵深樹穩定，善於捕捉特徵間的交互作用。", "通常不需要標準化，能處理彎曲的決策邊界。"],
      limitations: ["樹越多，訓練、記憶體與預測成本通常越高。", "很難用一條簡潔規則說明整體預測。"],
      code: classifierCode("from sklearn.ensemble import RandomForestClassifier", "RandomForestClassifier(n_estimators=15, max_depth=5, random_state=42)")
    },
    {
      id: "knn", name: "K 近鄰（KNN）", english: "K-Nearest Neighbors",
      category: "classification", dataset: "moons",
      summary: "找出距離最近的 K 筆樣本，由鄰居投票。",
      intro: "K 近鄰以相近的資料會有相似標籤為出發點。點一下圖表，模型會標出待測樣本最接近的 K 筆訓練資料。",
      instruction: "移動待測樣本並改變 K，觀察用細線連起來的鄰居如何影響預測。",
      controls: [range("neighbors", "鄰居數 K", 5, 1, 23, 2, "小 K 對局部變化敏感，大 K 的投票範圍較廣。")],
      principle: "模型保留訓練樣本，等到收到查詢才計算距離。在鄰居等權的分類中，以最近 K 筆資料的多數類別為預測。",
      formula: "d(x, z) = √Σ (xᵢ − zᵢ)²",
      formulaNote: "本實驗用歐氏距離衡量兩筆資料的接近程度。有不同量綱的特徵時，常先用訓練資料估計標準化參數。",
      steps: ["儲存訓練資料及其標籤。", "計算待測樣本到訓練樣本的距離，挑出最近 K 筆。", "計算鄰居的類別票數，選擇票數較多的類別。"],
      advantages: ["原理直觀，幾乎不需擬合參數。", "在合適的特徵空間中，能呈現局部非線性邊界。"],
      limitations: ["資料量大時，尋找鄰居的成本與資料儲存需求會增加。", "對特徵尺度、無關特徵及高維資料較敏感。"],
      code: classifierCode("from sklearn.neighbors import KNeighborsClassifier", "KNeighborsClassifier(n_neighbors=5)", true)
    },
    {
      id: "svm", name: "支援向量機（SVM）", english: "Support Vector Machine",
      category: "classification", dataset: "moons",
      summary: "利用間隔找到決策邊界，可透過核函數處理非線性。",
      intro: "支援向量機在特徵空間中尋找有較大間隔的分隔面。靠近間隔或違反間隔的部分樣本，會成為支援向量。",
      instruction: "切換線性核與 RBF 核，並調整 C 比較邊界。加上外圈的資料點是支援向量，虛線是決策函數的 ±1 等高線。",
      controls: [
        { key: "kernel", label: "核函數", value: "rbf", options: [["rbf", "RBF（徑向基底）"], ["linear", "線性核"]] },
        range("cost", "懲罰參數 C", 1, 0.1, 5, 0.1, "較大的 C 對間隔違反施加更高成本。")
      ],
      principle: "軟間隔 SVM 平衡大間隔與間隔違反。使用 RBF 核時，在原始輸入空間可形成曲線邊界，支援向量透過核相似度共同影響預測。",
      formula: "min ½‖w‖² + C Σ max(0, 1 − yᵢf(xᵢ))",
      formulaNote: "yᵢ 為 −1 或 +1，f(x) 為決策分數。瀏覽器範例將 RBF 的 γ 固定為 0.65。",
      steps: ["選定核函數與 C，決定相似度和間隔違反的成本。", "最佳化軟間隔目標，找出有非零雙對偶係數的支援向量。", "計算新樣本的決策分數，依正負判定類別。"],
      advantages: ["間隔提供明確的判別準則，適合許多中小規模問題。", "使用核函數可表達非線性分類邊界。"],
      limitations: ["選核、C 和 γ 時通常需要驗證調參，且對尺度敏感。", "核式訓練在資料量大時成本較高，決策分數也不是機率。"],
      code: classifierCode("from sklearn.svm import SVC", "SVC(kernel=\"rbf\", C=1.0, gamma=0.65)", true)
    },
    {
      id: "linear", name: "線性迴歸", english: "Linear Regression",
      category: "regression", dataset: "linear",
      summary: "找出讓預測與觀測值的平方誤差最小的直線。",
      intro: "線性迴歸用線性關係預測連續數值。本頁用一個特徵，讓你直接觀察擬合直線、資料雜訊與誤差。",
      instruction: "提高資料雜訊，再切換成彎曲分布，比較訓練 RMSE 與擬合直線。",
      controls: [noise],
      principle: "普通最小平方法選擇讓殘差平方和最小的係數。殘差是觀測值與預測值之差；平方會讓較大的偏差在目標函數中占較多比重。",
      formula: "ŷ = b + wx，最小化 Σ (yᵢ − ŷᵢ)²",
      formulaNote: "w 是斜率，x 每增加 1，預測值改變 w。b 是 x = 0 時的預測值。",
      steps: ["準備特徵及對應的連續目標值。", "用最小平方法估計截距與斜率。", "代入新的 x 值，得到預測 ŷ。"],
      advantages: ["公式簡單，斜率與截距有直接的解讀。", "是建立連續值預測基準的快速方法。"],
      limitations: ["使用原始特徵時，可能無法表達曲線趨勢。", "平方誤差對離群值敏感，多特徵版本也可能受共線性影響。"],
      code: regressionCode("LinearRegression", "LinearRegression()")
    },
    {
      id: "lasso", name: "Lasso 迴歸", english: "Lasso Regression",
      category: "regression", dataset: "curve",
      summary: "透過 L1 懲罰縮小係數，部分係數可變成零。",
      intro: "Lasso 在迴歸的平方誤差之外，對係數絕對值加上懲罰。提高 α 可觀察部分多項式特徵的係數被壓到零。",
      instruction: "拖曳 α，觀察擬合曲線與係數。把多項式次數提高，看看哪些特徵會從模型中消失。",
      controls: [range("alpha", "正則化強度 α", 0.15, 0.01, 2, 0.01, "懲罰越強，通常有更多係數變成零。"), degree],
      principle: "Lasso 最小化平方誤差與 L1 懲罰的總和。L1 對每個係數的懲罰形狀使最優解可以落在零，因而提供稀疏解。",
      formula: "min (1 / 2n) Σ (yᵢ − ŷᵢ)² + α Σ |wⱼ|",
      formulaNote: "n 是樣本數。圖表的係數對應標準化後的多項式特徵，截距不受懲罰。",
      steps: ["建立多項式特徵並用訓練資料進行標準化。", "以座標下降逐一更新係數，對每個係數套用 L1 軟閾值。", "以截距與保留下來的係數預測連續值。"],
      advantages: ["部分係數會成為零，有助於篩選特徵和簡化模型。", "能抑制高次特徵過多時的過度擬合。"],
      limitations: ["強相關特徵之間可能只選一部分，且選擇對資料變動較敏感。", "α 太大時，重要特徵也可能被移除而導致欠擬合。"],
      code: regressionCode("Lasso", "Lasso(alpha=0.15, max_iter=20000)", true)
    },
    {
      id: "ridge", name: "Ridge 迴歸", english: "Ridge Regression",
      category: "regression", dataset: "curve",
      summary: "透過 L2 懲罰縮小係數，降低估計的波動。",
      intro: "Ridge（嶺迴歸）對係數的平方和加上懲罰。提高 α，觀察擬合曲線及係數如何逐漸收縮。",
      instruction: "拖曳 α 或調整多項式次數，觀察擬合曲線。也可與 Lasso 比較係數收縮的方式。",
      controls: [range("alpha", "正則化強度 α", 8, 0.5, 85, 0.5, "懲罰越強，係數通常越接近零。"), degree],
      principle: "Ridge 將殘差平方和與係數平方和一併最小化，限制係數的幅度。當多個特徵高度相關時，這種懲罰可使估計更穩定。",
      formula: "min Σ (yᵢ − ŷᵢ)² + α Σ wⱼ²",
      formulaNote: "圖表的係數對應標準化後的多項式特徵，截距不受懲罰。此 α 的尺度和 Lasso 目標函數中的 α 不同。",
      steps: ["建立多項式特徵並用訓練資料進行標準化。", "以 L2 懲罰限制係數大小，求解正則化最小平方法。", "用得到的平滑係數對新樣本進行預測。"],
      advantages: ["可讓共線性下的估計更穩定。", "平滑縮小係數，有助於降低預測變異。"],
      limitations: ["一般不會產生稀疏係數，無法直接用作特徵選擇。", "特徵尺度會影響懲罰效果，需要選擇合適的 α。"],
      code: regressionCode("Ridge", "Ridge(alpha=8.0)", true)
    }
  ];

  models.forEach(model => {
    model.datasets = model.category === "classification" ? classificationData : regressionData;
  });
  window.ModelCatalog = models;
})();
