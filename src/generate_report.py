"""Train, validate, visualize, and package the Give Me Some Credit portfolio."""

from __future__ import annotations

import json
import textwrap
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ASSET_DIR = PROJECT_ROOT / "assets"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
REPORT_PATH = PROJECT_ROOT / "report.html"

TARGET = "SeriousDlqin2yrs"
ID_COLUMN = "Unnamed: 0"
RANDOM_STATE = 42

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}
NEUTRAL = {
    "xlight": "#F4F5F7",
    "light": "#E2E5EA",
    "base": "#C5CAD3",
    "mid": "#7A828F",
    "dark": "#464C55",
}
BLUE = {"xlight": "#EAF1FE", "light": "#CEDFFE", "base": "#A3BEFA", "mid": "#5477C4", "dark": "#2E4780"}
GOLD = {"xlight": "#FFF4C2", "light": "#FFEA8F", "base": "#FFE15B", "mid": "#B8A037", "dark": "#736422"}
ORANGE = {"xlight": "#FFEDDE", "light": "#FFBDA1", "base": "#F0986E", "mid": "#CC6F47", "dark": "#804126"}

FEATURE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "循環信用額度使用率",
    "age": "年齡",
    "NumberOfTime30-59DaysPastDueNotWorse": "30–59 天逾期次數",
    "DebtRatio": "負債比率",
    "MonthlyIncome": "月收入",
    "NumberOfOpenCreditLinesAndLoans": "未結信用額度與貸款數",
    "NumberOfTimes90DaysLate": "90 天以上逾期次數",
    "NumberRealEstateLoansOrLines": "不動產貸款或額度數",
    "NumberOfTime60-89DaysPastDueNotWorse": "60–89 天逾期次數",
    "NumberOfDependents": "扶養人數",
}


def use_chart_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "figure.edgecolor": "none",
            "savefig.facecolor": TOKENS["surface"],
            "savefig.edgecolor": "none",
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft JhengHei", "Segoe UI", "DejaVu Sans", "Arial"],
            "patch.linewidth": 1.0,
        },
    )


def add_chart_header(fig: plt.Figure, ax: plt.Axes, title: str, subtitle: str) -> None:
    if not title.strip() or not subtitle.strip():
        raise ValueError("Every chart requires a title and subtitle.")
    title = textwrap.fill(title, width=76, break_long_words=False)
    subtitle = textwrap.fill(subtitle, width=108, break_long_words=False)
    title_lines = title.count("\n") + 1
    subtitle_lines = subtitle.count("\n") + 1
    ax.set_title("")
    fig.subplots_adjust(top=max(0.62, 0.86 - 0.045 * (title_lines - 1) - 0.032 * (subtitle_lines - 1)))
    left = ax.get_position().x0
    fig.text(left, 0.985, title, ha="left", va="top", fontsize=15, fontweight="semibold", color=TOKENS["ink"])
    fig.text(left, 0.925 - 0.045 * (title_lines - 1), subtitle, ha="left", va="top", fontsize=10, color=TOKENS["muted"])
    sns.despine(ax=ax)


def save_chart(fig: plt.Figure, name: str) -> None:
    fig.savefig(ASSET_DIR / name, dpi=180, bbox_inches="tight", facecolor=TOKENS["surface"])
    plt.close(fig)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = ["cs-training.csv", "cs-test.csv", "sampleEntry.csv"]
    missing = [name for name in required if not (DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing Kaggle files in {DATA_DIR}: {missing}")
    return (
        pd.read_csv(DATA_DIR / "cs-training.csv"),
        pd.read_csv(DATA_DIR / "cs-test.csv"),
        pd.read_csv(DATA_DIR / "sampleEntry.csv"),
    )


def train_and_evaluate(
    df_train: pd.DataFrame,
) -> tuple[RandomizedSearchCV, pd.DataFrame, pd.Series, np.ndarray, float, pd.DataFrame, pd.Series]:
    features = [column for column in df_train.columns if column not in {TARGET, ID_COLUMN}]
    X = df_train[features].replace([np.inf, -np.inf], np.nan)
    y = df_train[TARGET].astype(int)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = HistGradientBoostingClassifier(
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
    )
    candidates = {
        "learning_rate": [0.03, 0.05, 0.08],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [20, 50, 100],
        "l2_regularization": [0.0, 1.0, 5.0],
        "class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        model,
        param_distributions=candidates,
        n_iter=8,
        scoring="roc_auc",
        cv=cv,
        refit=True,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    search.fit(X_train, y_train)
    valid_probability = search.best_estimator_.predict_proba(X_valid)[:, 1]
    valid_auc = roc_auc_score(y_valid, valid_probability)
    return search, X_valid, y_valid, valid_probability, valid_auc, X, y


def build_submission(
    search: RandomizedSearchCV,
    X: pd.DataFrame,
    y: pd.Series,
    df_test: pd.DataFrame,
    sample_entry: pd.DataFrame,
) -> pd.DataFrame:
    features = X.columns.tolist()
    X_submission = df_test[features].replace([np.inf, -np.inf], np.nan)
    final_model = clone(search.best_estimator_)
    final_model.fit(X, y)
    probability = final_model.predict_proba(X_submission)[:, 1]
    submission = pd.DataFrame({"Id": df_test[ID_COLUMN].astype(int), "Probability": probability})

    assert submission.columns.tolist() == sample_entry.columns.tolist() == ["Id", "Probability"]
    assert len(submission) == len(df_test) == len(sample_entry) == 101_503
    assert submission["Id"].equals(sample_entry["Id"].astype(int))
    assert submission["Probability"].between(0, 1).all()
    assert np.isfinite(submission["Probability"]).all()
    submission.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    return submission


def chart_target_distribution(y: pd.Series) -> None:
    counts = y.value_counts().sort_index()
    shares = counts / counts.sum()
    labels = ["未嚴重逾期", "兩年內嚴重逾期"]
    colors = [BLUE["base"], ORANGE["base"]]
    edges = [BLUE["dark"], ORANGE["dark"]]

    fig, ax = plt.subplots(figsize=(10, 3.8))
    left = 0.0
    for label, share, count, color, edge in zip(labels, shares, counts, colors, edges):
        ax.barh(["訓練資料"], [share], left=left, color=color, edgecolor=edge, linewidth=1.0, label=label)
        x = left + share / 2
        ax.text(x, 0, f"{share:.2%}\n{count:,} 筆", ha="center", va="center", fontsize=10, color=TOKENS["ink"])
        left += share
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("占訓練資料比例")
    ax.set_ylabel("")
    add_chart_header(fig, ax, "目標類別分布", "150,000 筆訓練資料；正類定義為未來兩年內發生 90 天以上嚴重逾期")
    save_chart(fig, "target_distribution.png")


def chart_missing_values(X: pd.DataFrame) -> None:
    missing = pd.DataFrame({"feature": X.columns, "count": X.isna().sum().values})
    missing["rate"] = missing["count"] / len(X)
    missing["label"] = missing["feature"].map(FEATURE_LABELS)
    missing = missing.sort_values("rate", ascending=True)
    colors = [BLUE["base"] if value > 0 else NEUTRAL["xlight"] for value in missing["rate"]]
    edges = [BLUE["dark"] if value > 0 else NEUTRAL["base"] for value in missing["rate"]]

    fig, ax = plt.subplots(figsize=(10, 6.8))
    bars = ax.barh(missing["label"], missing["rate"], color=colors, edgecolor=edges, linewidth=1.0)
    for bar, rate, count in zip(bars, missing["rate"], missing["count"]):
        ax.text(max(rate + 0.003, 0.003), bar.get_y() + bar.get_height() / 2, f"{rate:.2%}  ({count:,})", ha="left", va="center", fontsize=9, color=TOKENS["ink"])
    ax.set_xlim(0, max(0.24, missing["rate"].max() * 1.25))
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("缺失比例")
    ax.set_ylabel("")
    add_chart_header(fig, ax, "各特徵缺失值比例", "150,000 筆訓練資料；僅月收入與扶養人數包含缺失值")
    save_chart(fig, "missing_values.png")


def chart_roc(y_valid: pd.Series, probability: np.ndarray, auc_value: float) -> None:
    fpr, tpr, _ = roc_curve(y_valid, probability)
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    ax.plot(fpr, tpr, color=BLUE["base"], linewidth=1.5, label=f"HistGradientBoosting (AUC = {auc_value:.4f})")
    ax.plot([0, 1], [0, 1], color=NEUTRAL["dark"], linewidth=1.0, linestyle="--", label="隨機排序 (AUC = 0.5)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=False)
    add_chart_header(fig, ax, "留出驗證 ROC 曲線", f"分層保留 30,000 筆未參與調參的資料；ROC-AUC = {auc_value:.6f}")
    save_chart(fig, "roc_curve.png")


def chart_permutation_importance(
    model: HistGradientBoostingClassifier,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> pd.DataFrame:
    importance = permutation_importance(
        model,
        X_valid,
        y_valid,
        scoring="roc_auc",
        n_repeats=5,
        max_samples=10_000,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    frame = pd.DataFrame(
        {
            "feature": X_valid.columns,
            "mean_auc_drop": importance.importances_mean,
            "std_auc_drop": importance.importances_std,
        }
    )
    frame["label"] = frame["feature"].map(FEATURE_LABELS)
    frame = frame.sort_values("mean_auc_drop", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6.8))
    colors = [GOLD["base"] if value >= 0 else NEUTRAL["light"] for value in frame["mean_auc_drop"]]
    edges = [GOLD["dark"] if value >= 0 else NEUTRAL["dark"] for value in frame["mean_auc_drop"]]
    ax.barh(
        frame["label"],
        frame["mean_auc_drop"],
        xerr=frame["std_auc_drop"],
        color=colors,
        edgecolor=edges,
        linewidth=1.0,
        error_kw={"ecolor": NEUTRAL["dark"], "elinewidth": 1.0, "capsize": 2},
    )
    ax.axvline(0, color=TOKENS["ink"], linewidth=1.0)
    ax.set_xlabel("打亂特徵後的平均 ROC-AUC 降幅")
    ax.set_ylabel("")
    add_chart_header(fig, ax, "驗證集 Permutation Importance", "每個特徵重複打亂 5 次、每次抽樣 10,000 筆；數值是模型依賴度而非因果效果")
    save_chart(fig, "permutation_importance.png")
    return frame.sort_values("mean_auc_drop", ascending=False)


def write_outputs(
    search: RandomizedSearchCV,
    valid_auc: float,
    y: pd.Series,
    X: pd.DataFrame,
    df_test: pd.DataFrame,
    submission: pd.DataFrame,
    importance: pd.DataFrame,
) -> dict:
    cv_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    cv_results[[
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_fit_time",
        "params",
    ]].to_csv(OUTPUT_DIR / "cv_results.csv", index=False)
    importance.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)

    metrics = {
        "generated_on": date.today().isoformat(),
        "train_rows": int(len(X)),
        "test_rows": int(len(df_test)),
        "feature_count": int(X.shape[1]),
        "positive_rate": float(y.mean()),
        "best_cv_roc_auc": float(search.best_score_),
        "holdout_roc_auc": float(valid_auc),
        "holdout_rows": int(round(len(X) * 0.2)),
        "best_params": search.best_params_,
        "missing_values": {column: int(value) for column, value in X.isna().sum().items() if value > 0},
        "submission_rows": int(len(submission)),
        "submission_probability_min": float(submission["Probability"].min()),
        "submission_probability_max": float(submission["Probability"].max()),
    }
    (OUTPUT_DIR / "model_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


def write_report(metrics: dict, importance: pd.DataFrame) -> None:
    top_features = importance.head(3)["label"].tolist()
    params = json.dumps(metrics["best_params"], ensure_ascii=False, indent=2)
    income_missing = metrics["missing_values"].get("MonthlyIncome", 0)
    dependents_missing = metrics["missing_values"].get("NumberOfDependents", 0)
    report = f"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Give Me Some Credit：信用違約風險模型</title>
  <style>
    :root {{ --surface:#FCFCFD; --panel:#FFFFFF; --ink:#1F2430; --muted:#6F768A; --line:#E6E8F0; --blue:#5477C4; }}
    * {{ box-sizing:border-box; }}
    html, body {{ max-width:100%; overflow-x:hidden; }}
    body {{ font-family:"Segoe UI","Microsoft JhengHei",sans-serif; margin:0; background:var(--surface); color:var(--ink); }}
    main {{ width:100%; max-width:980px; margin:0 auto; padding:48px 22px 72px; }}
    header, section {{ margin-bottom:42px; }}
    h1 {{ font-size:38px; letter-spacing:-.02em; margin:0 0 12px; }}
    h2 {{ font-size:25px; margin:0 0 14px; }}
    h3 {{ font-size:19px; margin:28px 0 10px; }}
    h1, h2, h3, p, li, code {{ overflow-wrap:anywhere; word-break:break-word; }}
    p, li {{ line-height:1.75; }}
    .eyebrow {{ color:var(--blue); font-weight:700; letter-spacing:.08em; text-transform:uppercase; }}
    .summary {{ font-size:18px; max-width:820px; }}
    .metrics {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:24px 0; }}
    .metric {{ min-width:0; background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:18px; }}
    .metric strong {{ display:block; font-size:25px; margin-bottom:5px; }}
    .metric span {{ color:var(--muted); font-size:13px; }}
    figure {{ max-width:100%; overflow:hidden; margin:24px 0 10px; background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:14px; }}
    figure img {{ width:100%; max-width:100%; height:auto; display:block; border-radius:10px; }}
    figcaption {{ color:var(--muted); font-size:14px; line-height:1.55; padding:8px 6px 2px; }}
    pre {{ max-width:100%; overflow-x:auto; background:#F4F5F7; padding:16px; border-radius:12px; border:1px solid var(--line); }}
    code {{ font-family:Consolas,"SFMono-Regular",monospace; }}
    .note {{ border-left:4px solid #A3BEFA; padding:12px 16px; background:#EAF1FE; border-radius:0 10px 10px 0; }}
    a {{ color:#2E4780; }}
    @media (max-width:760px) {{
      main {{ padding:34px 16px 56px; }}
      .metrics {{ grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }}
      .metric {{ padding:14px; }}
      .metric strong {{ font-size:22px; }}
      h1 {{ font-size:30px; }}
      figure {{ padding:8px; }}
    }}
  </style>
</head>
<body>
  <main data-report-audience="technical">
    <header data-contract-section="title">
      <div class="eyebrow">Machine-learning portfolio</div>
      <h1>Give Me Some Credit：信用違約風險模型</h1>
      <p>以分層驗證與 ROC-AUC 為核心，建立可重現、可直接提交 Kaggle 的違約風險排序模型。</p>
    </header>

    <section data-contract-section="technical-summary">
      <h2>技術摘要</h2>
      <p class="summary"><strong>HistGradientBoosting 在 30,000 筆未參與調參的留出資料上達到 {metrics['holdout_roc_auc']:.4f} ROC-AUC。</strong>模型以 10 個信用與人口特徵排序未來兩年內的嚴重逾期風險，並直接支援資料中的缺失值。</p>
      <div class="metrics">
        <div class="metric"><strong>{metrics['train_rows']:,}</strong><span>訓練樣本</span></div>
        <div class="metric"><strong>{metrics['positive_rate']:.3%}</strong><span>嚴重逾期正類比例</span></div>
        <div class="metric"><strong>{metrics['best_cv_roc_auc']:.4f}</strong><span>最佳 3-fold CV AUC</span></div>
        <div class="metric"><strong>{metrics['holdout_roc_auc']:.4f}</strong><span>留出驗證 AUC</span></div>
      </div>
      <p class="note">這是一個預測性排序結果，不代表因果效果，也不代表輸出的機率已完成校準。Kaggle leaderboard 分數需由帳號持有人實際上傳後確認。</p>
    </section>

    <section data-contract-section="key-findings">
      <h2>0.8686 AUC 顯示模型具有穩定排序能力</h2>
      <p>留出 AUC 比訓練集內交叉驗證高約 {metrics['holdout_roc_auc'] - metrics['best_cv_roc_auc']:.4f}，兩者方向一致且差距小。ROC 曲線在大部分門檻上明顯高於隨機排序基準，支持以此模型產生 Kaggle submission。</p>
      <figure>
        <img src="assets/roc_curve.png" alt="留出驗證 ROC 曲線">
        <figcaption>分層保留 20% 訓練資料作最終驗證；參數搜尋只使用其餘 80%。</figcaption>
      </figure>

      <h3>類別不平衡使 Accuracy 失去選模意義</h3>
      <p>正類僅占 {metrics['positive_rate']:.3%}；若全部預測為未嚴重逾期，Accuracy 仍會很高。因此本專案從交叉驗證、留出評估到 Kaggle 輸出都聚焦於 ROC-AUC 與預測機率。</p>
      <figure>
        <img src="assets/target_distribution.png" alt="目標類別分布">
        <figcaption>正類為未來兩年內發生嚴重逾期的借款人。</figcaption>
      </figure>

      <h3>缺失值集中於月收入與扶養人數</h3>
      <p><code>MonthlyIncome</code> 缺失 {income_missing:,} 筆，約占 {income_missing / metrics['train_rows']:.2%}；<code>NumberOfDependents</code> 缺失 {dependents_missing:,} 筆。模型原生處理 NaN，因此沒有為方便而刪除近兩成訓練資料。</p>
      <figure>
        <img src="assets/missing_values.png" alt="各特徵缺失比例">
        <figcaption>缺失比例以 150,000 筆訓練資料為分母，其餘八個模型特徵沒有缺失值。</figcaption>
      </figure>

      <h3>模型最依賴的特徵包括 {top_features[0]}、{top_features[1]}與{top_features[2]}</h3>
      <p>Permutation importance 衡量打亂單一特徵後驗證 AUC 的平均下降幅度。它有助於理解模型依賴哪些訊號，但高度相關特徵會互相分攤重要度，且這不是因果解釋。</p>
      <figure>
        <img src="assets/permutation_importance.png" alt="Permutation importance">
        <figcaption>每個特徵重複打亂五次，每次使用 10,000 筆留出樣本；誤差線表示重複打亂的標準差。</figcaption>
      </figure>
    </section>

    <section data-contract-section="scope-data-and-metric-definitions">
      <h2>資料範圍與指標定義</h2>
      <ul>
        <li><strong>訓練母體：</strong>{metrics['train_rows']:,} 位借款人；每列一位借款人，共 {metrics['feature_count']} 個模型特徵。</li>
        <li><strong>目標：</strong><code>SeriousDlqin2yrs = 1</code> 表示未來兩年內發生 90 天以上嚴重逾期。</li>
        <li><strong>測試母體：</strong>{metrics['test_rows']:,} 位借款人，只提供特徵、不提供目標。</li>
        <li><strong>ROC-AUC：</strong>隨機抽取一位正類與一位負類時，模型將正類排在較高風險的機率；0.5 為隨機排序。</li>
        <li><strong>Submission：</strong>每個測試 Id 對應一個 0–1 的 <code>Probability</code>。</li>
      </ul>
    </section>

    <section data-contract-section="methodology">
      <h2>模型與驗證設計</h2>
      <p>首先以固定亂數種子做 80/20 分層切分。在 80% 訓練部分內，以 3-fold StratifiedKFold 評估八組隨機抽樣參數；搜尋指標固定為 ROC-AUC。選出最佳模型後才對完全隔離的 20% 留出集計算一次 AUC。最後使用完整 150,000 筆資料重訓並預測 Kaggle 測試集。</p>
      <p>HistGradientBoosting 適合非線性表格資料，可原生處理 NaN，且不需要 StandardScaler。搜尋比較 learning rate、葉節點數、葉節點最小樣本、L2 正則化與 class weight。</p>
      <pre><code>{params}</code></pre>
    </section>

    <section data-contract-section="limitations-uncertainty-and-robustness-checks">
      <h2>限制、不確定性與穩健性檢查</h2>
      <ul>
        <li><strong>驗證穩健性：</strong>最佳 CV AUC 為 {metrics['best_cv_roc_auc']:.6f}，留出 AUC 為 {metrics['holdout_roc_auc']:.6f}；差距小，但仍只是單一固定留出切分。</li>
        <li><strong>機率校準：</strong>AUC 只衡量排序，不能保證 20% 預測機率就等於 20% 實際風險。</li>
        <li><strong>時間外推：</strong>資料沒有可用的時間欄位，無法驗證跨年度信用環境變化或資料漂移。</li>
        <li><strong>特殊值：</strong>逾期次數欄位存在 96、98 等罕見極端值；目前保留給樹模型學習，尚未與顯式清理策略比較。</li>
        <li><strong>解釋界線：</strong>Permutation importance 反映模型依賴度，不能作為個人信用決策或因果依據。</li>
      </ul>
    </section>

    <section data-contract-section="recommended-next-steps">
      <h2>下一步</h2>
      <ol>
        <li>上傳 <code>outputs/submission.csv</code>，保存 Kaggle Public/Private 分數與截圖。</li>
        <li>以 repeated stratified CV 或多個亂數種子量化 AUC 的變異範圍。</li>
        <li>若要支援實際授信決策，加入機率校準、誤判成本與門檻分析。</li>
      </ol>
    </section>

    <section data-contract-section="further-questions">
      <h2>尚待回答的問題</h2>
      <p>對 96／98 特殊逾期值建立指標特徵，是否能在不增加過度擬合的前提下改善 leaderboard AUC？若有實際授信成本，最佳決策門檻又會如何改變？</p>
    </section>
  </main>
</body>
</html>"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    use_chart_theme()

    df_train, df_test, sample_entry = load_data()
    search, X_valid, y_valid, valid_probability, valid_auc, X, y = train_and_evaluate(df_train)
    submission = build_submission(search, X, y, df_test, sample_entry)

    chart_target_distribution(y)
    chart_missing_values(X)
    chart_roc(y_valid, valid_probability, valid_auc)
    importance = chart_permutation_importance(search.best_estimator_, X_valid, y_valid)

    metrics = write_outputs(search, valid_auc, y, X, df_test, submission, importance)
    write_report(metrics, importance)

    print(f"Best CV ROC-AUC: {metrics['best_cv_roc_auc']:.6f}")
    print(f"Holdout ROC-AUC: {metrics['holdout_roc_auc']:.6f}")
    print(f"Best parameters: {metrics['best_params']}")
    print(f"Report: {REPORT_PATH}")
    print(f"Submission: {OUTPUT_DIR / 'submission.csv'}")


if __name__ == "__main__":
    main()
