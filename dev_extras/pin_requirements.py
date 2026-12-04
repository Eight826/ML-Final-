"""
用目前虛擬環境裡實際安裝的版本產生 requirements.txt：
- 第一行用註解寫明 Python 版本（助教 12/1 要求）
- 套件版本一律用 == 固定，並自動去掉 torch 的 +cuXXX 尾巴（否則助教 pip install 會失敗）

    python pin_requirements.py > requirements.txt
"""
import sys
from importlib.metadata import PackageNotFoundError, version

PACKAGES = ["numpy", "pandas", "scikit-learn", "joblib", "torch", "matplotlib", "scikit-image"]

print(f"# Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
for pkg in PACKAGES:
    try:
        print(f"{pkg}=={version(pkg).split('+')[0]}")
    except PackageNotFoundError:
        print(f"# {pkg} 沒有安裝（沒用到 HOG 的話可以不需要 scikit-image）")
