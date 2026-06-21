# Source and reproducibility notes

## Reporting job

- Question: 能否建立一個可重現、可提交 Kaggle 的信用違約排序模型？
- Audience: technical reviewer / machine-learning portfolio reader.
- Success criteria: 無資料洩漏的 ROC-AUC 驗證、合法 submission 格式、方法與限制可稽核。
- Delivery surface: portable static HTML report (`report.html`).

## Source inventory

| Source | Role | Grain |
|---|---|---|
| `data/cs-training.csv` | 模型訓練與驗證 | 每列一位借款人，共 150,000 列 |
| `data/cs-test.csv` | Kaggle 推論 | 每列一位借款人，共 101,503 列 |
| `data/sampleEntry.csv` | Submission schema | `Id, Probability` |
| `notebooks/Give_Me_Some_Credit.ipynb` | 可稽核分析流程 | 資料處理、模型搜尋、評估、輸出 |
| `outputs/cv_results.csv` | 參數搜尋證據 | 每列一組候選參數 |
| `outputs/model_metrics.json` | 報告指標來源 | 單一模型執行摘要 |

## Report structure mapping

| Technical specification role | Visible report section |
|---|---|
| Technical summary | 技術摘要 |
| Key findings with evidence | 0.8686 AUC、類別不平衡、缺失值、模型驅動特徵 |
| Scope/data/definitions | 資料範圍與指標定義 |
| Methodology/model specification | 模型與驗證設計 |
| Limitations/robustness | 限制、不確定性與穩健性檢查 |
| Recommended next steps | 下一步 |
| Further questions | 尚待回答的問題 |

## Chart map

| Report segment | Analytical question | Family / chart | Fields | Takeaway | Palette | Artifact |
|---|---|---|---|---|---|---|
| Target balance | 正負類如何構成？ | Composition / 100% stacked horizontal bar | target, count, share | 正類僅 6.684% | Blue + Orange | `assets/target_distribution.png` |
| Data quality | 哪些特徵有缺失？ | Comparison / ranked horizontal bars | feature, missing_count, missing_rate | 缺失集中在兩欄 | Blue + neutrals | `assets/missing_values.png` |
| Model validation | 模型排序能力是否優於隨機？ | Uncertainty & benchmark / ROC line | FPR, TPR, AUC | 留出 AUC 0.8686 | Blue + neutral baseline | `assets/roc_curve.png` |
| Model interpretation | 打亂哪些特徵最影響 AUC？ | Comparison / ranked horizontal bars | feature, mean_auc_drop, std | 顯示驗證集上的模型依賴度 | Gold + neutrals | `assets/permutation_importance.png` |

## Caveats and omissions

- 未將 Kaggle leaderboard 分數寫成成果，因提交尚未由帳號持有人上傳。
- 未提供放款閾值、召回率或成本矩陣，因題目只定義 ROC-AUC，沒有誤判成本。
- Permutation importance 是模型依賴度，不是因果關係或個人信用決策解釋。
- 原始 Kaggle CSV 不上傳 GitHub；使用者需依競賽規則自行下載。
