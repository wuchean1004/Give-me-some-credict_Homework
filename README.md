# Give Me Some Credit：信用違約風險預測

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Give_Me_Some_Credit-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/GiveMeSomeCredit)

這是一個端到端的二元分類專案，目標是預測借款人在未來兩年內發生嚴重逾期的機率。專案涵蓋資料品質檢查、分層驗證、ROC-AUC 模型選擇、特徵重要度、技術報告與 Kaggle 提交檔產生。

## 專案成果

| 指標 | 結果 |
|---|---:|
| 訓練資料 | 150,000 筆 |
| 測試資料 | 101,503 筆 |
| 正類比例 | 6.684% |
| 最佳 3-fold CV ROC-AUC | 0.863937 |
| 留出驗證 ROC-AUC | **0.868563** |
| Kaggle 分數 | 待上傳 `outputs/submission.csv` 後補上 |

模型在未見過的 30,000 筆留出資料上達到 0.8686 ROC-AUC。由於競賽採用 ROC-AUC，整個訓練與調參流程都使用違約機率而非 0/1 分類標籤進行評估。

![Validation ROC curve](assets/roc_curve.png)

## 關鍵觀察

- 資料高度不平衡：只有 6.684% 樣本屬於嚴重逾期正類，因此 Accuracy 不適合作為主要選模指標。
- `MonthlyIncome` 缺失 29,731 筆（19.82%），`NumberOfDependents` 缺失 3,924 筆（2.62%）。
- 使用 `HistGradientBoostingClassifier` 原生處理缺失值，避免為了方便而刪除近兩成資料。
- 透過 80/20 分層切分與訓練集內 3-fold 交叉驗證，將模型搜尋與最終驗證隔離。

![Target class composition](assets/target_distribution.png)

完整圖表、方法、限制與後續建議請見 [技術報告](report.html)。

## 專案結構

```text
.
├── assets/                    # 報告與 README 使用的圖表
├── data/                      # Kaggle 原始資料（不納入 Git）
├── docs/source-notes.md       # 資料來源、圖表契約與重現註記
├── notebooks/
│   └── Give_Me_Some_Credit.ipynb
├── outputs/
│   ├── cv_results.csv
│   ├── model_metrics.json
│   └── submission.csv         # 可直接上傳 Kaggle
├── src/generate_report.py     # 重訓、驗證、圖表與報告產生器
├── report.html                # 可離線閱讀的完整技術報告
└── requirements.txt
```

## 模型流程

1. 排除流水號與目標欄，保留 10 個數值特徵。
2. 使用分層抽樣保留 20% 作獨立驗證集。
3. 在其餘 80% 資料上用 3-fold `RandomizedSearchCV` 搜尋 8 組參數。
4. 以 ROC-AUC 選出最佳 `HistGradientBoostingClassifier`。
5. 用 `predict_proba` 評估留出集並產生 Kaggle 機率預測。
6. 使用完整訓練資料重訓最佳模型，輸出 `Id,Probability` 格式的提交檔。

最佳參數：

```python
{
    "learning_rate": 0.03,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 50,
    "l2_regularization": 5.0,
    "class_weight": None,
}
```

## 如何重現

1. 從 [Kaggle competition data](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) 下載並解壓縮資料。
2. 將 `cs-training.csv`、`cs-test.csv`、`sampleEntry.csv` 放入 `data/`。
3. 建立環境並執行：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/generate_report.py
```

也可以開啟 [notebook](notebooks/Give_Me_Some_Credit.ipynb) 逐格查看完整分析流程。

## 評估限制

- ROC-AUC 衡量排序能力，不代表預測機率已校準，也沒有直接決定放款門檻。
- 留出驗證採固定隨機切分；資料沒有時間欄位，因此無法模擬真正的跨時間信用風險漂移。
- 逾期次數欄位包含 96、98 等特殊極端值；目前交由樹模型學習，後續可比較顯式清理與指標特徵。
- Kaggle 公開／私有榜分數需實際上傳提交檔後才能確認。

## 作者

[wuchean1004](https://github.com/wuchean1004)
