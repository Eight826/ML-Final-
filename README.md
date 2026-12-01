# ML Final Project — 起始套件

> **目前要用的是 `ml_final_v2.ipynb`**（依助教 12/1 回覆修改：所有 held-out test 成績都來自超參數固定後用 train + val 重訓的模型、四個最終模型都是單一模型、傳統模型可用 HOG 特徵）。`ml_final.ipynb` 是舊版，保留 12/1 的執行結果供參考。
>
> 原始資料不在 repo 裡（cifar_train.npz 超過 GitHub 單檔 100 MB 上限）：請把老師給的 `student_dataset.zip` 解壓縮到 `data/`，路徑要是 `data/student_dataset/*.npz`。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `ml_final.ipynb` | 最終要交的 notebook。第 0 節共用；A2、A3、Part C 已寫好可直接跑；A1、A4、Part B 是給組員 B 的骨架 |
| `predict.py` | 助教執行的預測腳本，也是模型類別、特徵函式、存檔格式的唯一來源（notebook 用 import 取得） |
| `splits/splits.npz` | 三份資料的切分索引，兩人都讀這一份，不要重新產生 |
| `make_selfcheck.py` | 從 held-out test 切 200 筆，做成跟隱藏集一樣格式的檔案 |
| `verify.py` | 檢查 predict.py 輸出的 4 個 CSV 格式，並估算 benchmark 分數 |
| `pin_requirements.py` | 用目前環境的版本產生 requirements.txt（自動去掉 torch 的 +cuXXX） |

## 第一次使用

1. 把 `cifar_train.npz`、`housing_train.npz`、`climate_train.npz` 放到 `data/student_dataset/`（這個資料夾不進 git）。
2. 建好虛擬環境並安裝套件（3070 要用 pytorch.org 給的 CUDA 版 torch 指令）：
   `pip install numpy pandas scikit-learn joblib matplotlib scikit-image` 再加上 torch。
3. 在 notebook 第一格把 `SMOKE = True`，從頭到尾跑一次（幾分鐘），確認不會出錯。
4. 改回 `SMOKE = False` 正式跑。

## 交件前的自我檢查

```bash
python make_selfcheck.py --data-dir data/student_dataset --splits splits/splits.npz --out selfcheck
python pin_requirements.py > requirements.txt
```

開一個全新的資料夾，只放 `predict.py`、`models/`、`requirements.txt`、`selfcheck/`，建新的虛擬環境 `pip install -r requirements.txt`，然後：

```powershell
$env:CUDA_VISIBLE_DEVICES = ""      # Windows PowerShell；Mac/Linux 用 CUDA_VISIBLE_DEVICES= python ...
python predict.py --data-dir selfcheck --out-dir out
python verify.py --data-dir selfcheck --out-dir out
```

`verify.py` 顯示「格式檢查：全部通過」才算過。

## 注意

- 模型架構或存檔格式只改 `predict.py`，notebook 會自動跟著用新的。
- `scikit-learn` 版本：訓練 joblib 模型的人、另一位組員、requirements.txt 三邊要一致。
- 交出去的 notebook 要保留執行結果（完整跑一次再存檔）。
