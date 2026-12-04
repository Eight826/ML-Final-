# 機器學習期末專題：三個任務的模型比較

組員：呂允仁（4112056015）、許唐豪（4112056005）

## 交件內容

| 路徑 | 說明 |
| --- | --- |
| `ml_final.ipynb` | 完整 notebook，保留全部執行結果（Part A、B、C、結論與附錄） |
| `report.pdf` | 報告 |
| `predict.py` | 隱藏測試集預測腳本，也是模型類別與存檔格式的定義 |
| `models/` | 四個最終模型，都用 train + val 重訓：`cifar_classical.joblib`（RBF-SVM）、`cifar_cnn.pt`（CNN）、`housing.joblib`（Random Forest）、`climate.pt`（GRU） |
| `requirements.txt` | 第一行註明 Python 版本，套件版本用 `==` 固定 |
| `splits/splits.npz` | 三份資料的切分索引，notebook 讀這一份，確保結果可重現 |
| `results/` | 每個模型的指標（JSON / CSV），報告表格的來源 |
| `figures/` | 報告中的圖 |

## 執行 predict.py

```bash
conda create -n mlfinal python=3.11 -y
conda activate mlfinal
pip install -r requirements.txt
python predict.py --data-dir <資料夾> --out-dir <輸出資料夾>
```

會在輸出資料夾寫出 `pred_cifar_classical.csv`、`pred_cifar_cnn.csv`、`pred_housing.csv`、`pred_climate.csv`。模型全部在 CPU 上載入與預測，不需要 GPU。

## 重跑 notebook

把 `cifar_train.npz`、`housing_train.npz`、`climate_train.npz` 放到 `data/student_dataset/`，從頭到尾執行 `ml_final.ipynb`（RTX 3070 約 30 分鐘）。所有隨機過程的 seed 都是 42。
