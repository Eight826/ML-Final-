"""
predict.py — 助教在隱藏測試集上執行的預測腳本，同時也是「模型定義 + 存檔格式」的唯一來源。

執行方式（規格要求）：
    python predict.py --data-dir <資料夾> --out-dir <輸出資料夾>

notebook 透過 `from predict import ...` 使用這裡的模型類別與 save_* 函式，
所以訓練時存的格式一定跟這裡載入的格式一致。要改架構或存檔格式，只改這個檔案。

models/ 內容：
    cifar_classical.joblib   {"model": sklearn Pipeline, "features": "pixel" 或 "hog"}
    cifar_cnn.pt             {"config", "state_dict", "mean", "std"}
    housing.joblib           {"model": sklearn Pipeline}（第一步可為 housing_fe() 特徵工程）
    climate.pt               {"config", "state_dicts"(可多個做平均), "x_mean", "x_std", "y_mean", "y_std", "delta"}
    climate.joblib           （只有在 Part C 最佳模型是 Linear Regression 時才用）{"model": Pipeline}
"""
import argparse
import os
import sys
import traceback

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")

# housing.joblib 存的 Pipeline 參照 predict.housing_features；直接執行本檔時讓這個名稱指向本檔，
# 不論從哪個資料夾、用什麼參數執行 python predict.py，都能正確載入模型。
sys.modules.setdefault("predict", sys.modules[__name__])


# ───────────────────────── 模型定義 ─────────────────────────

class CNN(nn.Module):
    """VGG 風格 CNN：每個 block = 2 × [Conv3×3 → BatchNorm → ReLU] → MaxPool，最後接全連接層。
    forward 輸出 logits；機率 = softmax(logits)（CrossEntropyLoss 內含 log-softmax）。"""

    def __init__(self, n_classes=10, widths=(64, 128, 256), dropout=0.3, fc=256):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers += [
                nn.Conv2d(c_in, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = w
        side = 32 // (2 ** len(widths))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(c_in * side * side, fc), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(fc, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class RNNRegressor(nn.Module):
    """輸入 (batch, 72, 14) 的序列，輸出一個數值。cell 可選 'rnn'（Simple RNN）、'lstm'、'gru'。"""

    def __init__(self, cell="gru", n_features=14, hidden=64, layers=1, dropout=0.2):
        super().__init__()
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(n_features, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


# ───────────────────────── 特徵 ─────────────────────────

def cifar_features(X, kind="pixel"):
    """傳統模型的輸入特徵。X: (N, 32, 32, 3) uint8。
    pixel：攤平成 3072 維並除以 255；hog：HOG + 每個顏色通道 16 格直方圖（需 scikit-image）。"""
    if kind == "pixel":
        return X.reshape(len(X), -1).astype(np.float32) / 255.0
    if kind == "hog":
        from skimage.color import rgb2gray
        from skimage.feature import hog
        out = []
        for im in X:
            h = hog(rgb2gray(im), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
            hist = [np.histogram(im[..., c], bins=16, range=(0, 256))[0] for c in range(3)]
            out.append(np.r_[h, np.concatenate(hist) / 1024.0])
        return np.asarray(out, dtype=np.float32)
    raise ValueError(f"unknown feature kind: {kind}")


def cifar_to_tensor(X, mean, std):
    """(N, 32, 32, 3) uint8 → 標準化後的 (N, 3, 32, 32) float tensor。"""
    x = torch.as_tensor(X).permute(0, 3, 1, 2).float().div(255.0)
    return (x - mean) / std


HOUSING_FE_NAMES = ["lon_plus_lat", "lon_minus_lat", "rooms_per_household",
                    "bedrooms_per_room", "population_per_household"]


def housing_features(X):
    """房價的特徵工程：原始 8 個特徵後面再加 5 個逐列計算的特徵，不需要 fit，不會有資料洩漏。
    欄位順序：longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population,
    households, median_income。
    經度 ± 緯度是旋轉 45° 的座標，讓樹能沿著斜的海岸線切；其餘三個是每戶 / 每間的比值。"""
    X = np.asarray(X, dtype=np.float64)
    lon, lat, rooms, bedrooms, pop, hh = X[:, 0], X[:, 1], X[:, 3], X[:, 4], X[:, 5], X[:, 6]

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    return np.column_stack([X, lon + lat, lon - lat, ratio(rooms, hh), ratio(bedrooms, rooms), ratio(pop, hh)])


def housing_fe():
    """放在 sklearn Pipeline 第一步的特徵工程；存進 housing.joblib，predict.py 載入後自動套用。"""
    from sklearn.preprocessing import FunctionTransformer
    return FunctionTransformer(housing_features)


# ───────────────────────── 存檔（notebook 用） ─────────────────────────

def _models_dir():
    os.makedirs(MODEL_DIR, exist_ok=True)
    return MODEL_DIR


def save_classical(model, features="pixel"):
    joblib.dump({"model": model, "features": features},
                os.path.join(_models_dir(), "cifar_classical.joblib"), compress=("xz", 6))


def save_cnn(model, config, mean, std):
    """mean/std：形狀 (1, 3, 1, 1) 的 tensor，用訓練集算出的每個通道平均與標準差（0–1 尺度）。"""
    torch.save({"config": dict(config),
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "mean": mean.detach().cpu().float(), "std": std.detach().cpu().float()},
               os.path.join(_models_dir(), "cifar_cnn.pt"))


def save_housing(model):
    joblib.dump({"model": model}, os.path.join(_models_dir(), "housing.joblib"),
                compress=("xz", 6))  # xz：Random Forest 檔案約小 4 成，載入結果與 compress=3 相同


def save_climate(models, config, x_mean, x_std, y_mean, y_std, delta):
    """models：一個或多個 RNNRegressor（多個時預測取平均）。
    x_mean/x_std：14 個特徵的訓練段統計；y_mean/y_std：目標（若 delta=True 則是溫度變化量）的統計。
    delta=True 代表模型預測的是「24 小時後溫度 − 最後一小時溫度」。"""
    if isinstance(models, nn.Module):
        models = [models]
    path_joblib = os.path.join(_models_dir(), "climate.joblib")
    if os.path.exists(path_joblib):
        os.remove(path_joblib)  # 兩種格式只能留一種，避免 predict.py 載錯
    torch.save({"config": dict(config),
                "state_dicts": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in models],
                "x_mean": torch.as_tensor(x_mean).float().cpu(), "x_std": torch.as_tensor(x_std).float().cpu(),
                "y_mean": float(y_mean), "y_std": float(y_std), "delta": bool(delta)},
               os.path.join(_models_dir(), "climate.pt"))


def save_climate_sklearn(model):
    """只有 Part C 最佳模型是 Linear Regression（輸入攤平 1,008 維）時才用。"""
    path_pt = os.path.join(_models_dir(), "climate.pt")
    if os.path.exists(path_pt):
        os.remove(path_pt)
    joblib.dump({"model": model}, os.path.join(_models_dir(), "climate.joblib"), compress=3)


# ───────────────────────── 預測 ─────────────────────────

def predict_cifar_classical(X):
    b = joblib.load(os.path.join(MODEL_DIR, "cifar_classical.joblib"))
    return b["model"].predict(cifar_features(X, b["features"])).astype(int)


@torch.no_grad()
def predict_cifar_cnn(X, batch_size=500):
    b = torch.load(os.path.join(MODEL_DIR, "cifar_cnn.pt"), map_location="cpu")
    net = CNN(**b["config"])
    net.load_state_dict(b["state_dict"])
    net.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        preds.append(net(cifar_to_tensor(X[i:i + batch_size], b["mean"], b["std"])).argmax(1))
    return torch.cat(preds).numpy().astype(int)


def predict_housing(X):
    b = joblib.load(os.path.join(MODEL_DIR, "housing.joblib"))
    return b["model"].predict(X)


@torch.no_grad()
def predict_climate(X, batch_size=1000):
    path_joblib = os.path.join(MODEL_DIR, "climate.joblib")
    if os.path.exists(path_joblib):
        return joblib.load(path_joblib)["model"].predict(X.reshape(len(X), -1))
    b = torch.load(os.path.join(MODEL_DIR, "climate.pt"), map_location="cpu")
    nets = []
    for sd in b["state_dicts"]:
        net = RNNRegressor(**b["config"])
        net.load_state_dict(sd)
        net.eval()
        nets.append(net)
    out = []
    for i in range(0, len(X), batch_size):
        xb = (torch.as_tensor(X[i:i + batch_size]).float() - b["x_mean"]) / b["x_std"]
        out.append(torch.stack([n(xb) for n in nets]).mean(0))
    y = torch.cat(out).numpy() * b["y_std"] + b["y_mean"]
    if b["delta"]:
        y = y + X[:, -1, 1]  # 欄位 1 = T (degC)，加回最後一小時的溫度
    return y


JOBS = [
    ("cifar_hidden_X.npz", "pred_cifar_classical.csv", predict_cifar_classical),
    ("cifar_hidden_X.npz", "pred_cifar_cnn.csv", predict_cifar_cnn),
    ("housing_hidden_X.npz", "pred_housing.csv", predict_housing),
    ("climate_hidden_X.npz", "pred_climate.csv", predict_climate),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_grad_enabled(False)

    n_ok = 0
    for src, dst, fn in JOBS:  # 每項各自 try/except：一項失敗，其他三個 CSV 照樣產生
        try:
            data = np.load(os.path.join(args.data_dir, src))
            ids, X = data["id"], data["X"]
            pred = np.asarray(fn(X)).reshape(-1)
            pd.DataFrame({"id": ids, "pred": pred}).to_csv(os.path.join(args.out_dir, dst), index=False)
            print(f"OK    {dst}  ({len(ids)} rows)")
            n_ok += 1
        except Exception:
            print(f"FAIL  {dst}")
            traceback.print_exc()
    print(f"{n_ok}/{len(JOBS)} files written to {args.out_dir}")


if __name__ == "__main__":
    main()
