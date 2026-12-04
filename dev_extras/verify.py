"""
檢查 predict.py 的輸出格式，並用真值算分、對照 benchmark 門檻。

    python verify.py --data-dir selfcheck --out-dir out
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", default="selfcheck")
parser.add_argument("--out-dir", default="out")
parser.add_argument("--truth-dir", default=None, help="預設為 <data-dir>/truth")
args = parser.parse_args()
truth_dir = args.truth_dir or os.path.join(args.data_dir, "truth")

# (CSV, 輸入檔, 類型, 指標, [(門檻, 分數), ...]（由高分到低分）, 滿分)
CHECKS = [
    ("pred_cifar_classical.csv", "cifar", "cls", "accuracy", [(0.56, 7), (0.52, 5), (0.45, 3)], 7),
    ("pred_cifar_cnn.csv", "cifar", "cls", "accuracy", [(0.83, 8), (0.76, 6), (0.70, 3)], 8),
    ("pred_housing.csv", "housing", "reg", "RMSE", [(0.52, 10), (0.60, 7), (0.75, 4)], 10),
    ("pred_climate.csv", "climate", "reg", "RMSE", [(3.0, 10), (3.15, 7), (3.4, 4)], 10),
]

all_ok, total = True, 0
for csv, name, kind, metric, tiers, full in CHECKS:
    path = os.path.join(args.out_dir, csv)
    problems = []
    if not os.path.exists(path):
        print(f"[缺檔] {csv}")
        all_ok = False
        continue
    df = pd.read_csv(path)
    ids_in = np.load(os.path.join(args.data_dir, f"{name}_hidden_X.npz"))["id"]
    if list(df.columns) != ["id", "pred"]:
        problems.append(f"標題列是 {list(df.columns)}，應為 ['id', 'pred']")
    if not {"id", "pred"} <= set(df.columns):
        print(f"[格式錯誤] {csv}: " + "；".join(problems))
        all_ok = False
        continue
    if df["id"].duplicated().any():
        problems.append("id 有重複")
    if set(df["id"]) != set(ids_in.tolist()):
        problems.append(f"id 沒有完整涵蓋輸入（輸入 {len(ids_in)} 筆，輸出 {len(df)} 筆）")
    if df["pred"].isna().any() or not np.isfinite(df["pred"].astype(float)).all():
        problems.append("pred 有 NaN 或無限大")
    if kind == "cls" and not df["pred"].isin(range(10)).all():
        problems.append("分類的 pred 應為 0–9 的整數")

    score_txt = ""
    truth_path = os.path.join(truth_dir, f"{name}_y.npz")
    if not problems and os.path.exists(truth_path):
        t = np.load(truth_path)
        y = pd.Series(t["y"], index=t["id"]).loc[df["id"]].to_numpy()
        p = df["pred"].to_numpy()
        if kind == "cls":
            value = float((p == y).mean())
            pts = next((s for th, s in tiers if value >= th), 1)
        else:
            value = float(np.sqrt(np.mean((p - y) ** 2)))
            pts = next((s for th, s in tiers if value <= th), 1)
        total += pts
        score_txt = f"{metric} = {value:.4f} → 約 {pts}/{full} 分"

    if problems:
        all_ok = False
        print(f"[格式錯誤] {csv}: " + "；".join(problems))
    else:
        print(f"[OK] {csv:26s} {score_txt}")

print(f"\n格式檢查：{'全部通過' if all_ok else '有問題，請修正'}"
      + (f"；benchmark 估計 {total}/35 分（樣本少，只供參考）" if total else ""))
sys.exit(0 if all_ok else 1)
