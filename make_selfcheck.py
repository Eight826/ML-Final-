"""
從 held-out test 各取 N 筆，做成跟助教隱藏集一樣格式的檔案（只有 id、X），另外把真值存在 truth/ 給 verify.py 算分。

    python make_selfcheck.py --data-dir data/student_dataset --splits splits/splits.npz --out selfcheck --n 200
"""
import argparse
import os

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", default="data/student_dataset")
parser.add_argument("--splits", default="splits/splits.npz")
parser.add_argument("--out", default="selfcheck")
parser.add_argument("--n", type=int, default=200)
args = parser.parse_args()

os.makedirs(os.path.join(args.out, "truth"), exist_ok=True)
splits = np.load(args.splits)
rng = np.random.default_rng(42)

for name in ["cifar", "housing", "climate"]:
    d = np.load(os.path.join(args.data_dir, f"{name}_train.npz"))
    test_idx = splits[f"{name}_test"]
    pick = np.sort(rng.choice(test_idx, size=min(args.n, len(test_idx)), replace=False))
    ids = rng.permutation(100000)[: len(pick)]  # 隨機 id，確認 predict.py 不是靠位置對答案
    X = d["X"][pick]  # 直接切原陣列，dtype 與原檔相同
    np.savez(os.path.join(args.out, f"{name}_hidden_X.npz"), id=ids, X=X)
    np.savez(os.path.join(args.out, "truth", f"{name}_y.npz"), id=ids, y=d["y"][pick])
    print(f"{name:8s} X{X.shape} {X.dtype}  → {args.out}/{name}_hidden_X.npz")
