# dev_extras：開發用的工具與紀錄（不交）

這個資料夾不放進交件的 zip。裡面是開發過程中用來自我檢查的工具，之後要改模型或重跑時還用得到。

| 檔案 | 用途 |
| --- | --- |
| `make_zip.py` | 打包交件用的 `ML_Final_4112056015_4112056005.zip`：先檢查內容，再只放交件檔案，最後解壓到乾淨資料夾跑一次 predict.py 與 verify.py。執行：`.\.venv\Scripts\python.exe dev_extras\make_zip.py` |
| `organize.ps1` | 12/4 整理資料夾用的腳本：產生 requirements.txt、搬移開發工具、刪除舊 notebook，最後在乾淨資料夾跑一次自我檢查 |
| `make_selfcheck.py` | 從 held-out test 各取 200 筆，做成跟助教隱藏集一樣格式的檔案 |
| `verify.py` | 檢查 predict.py 輸出的 4 個 CSV 格式，並用真值估算 benchmark 分數 |
| `pin_requirements.py` | 用目前 `.venv` 的實際版本產生 requirements.txt（第一行寫 Python 版本，自動去掉 torch 的 `+cuXXX`） |
| `selfcheck/` | make_selfcheck.py 產生的測試輸入，`truth/` 是對應的真值 |
| `out/` | 最近一次自我檢查時 predict.py 輸出的 4 個 CSV |
| `README_starter_kit.md` | 起始套件原本的說明（兩人分工時的使用方式） |

## 重新做一次自我檢查

在專案根目錄的 PowerShell 執行：

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
.\.venv\Scripts\python.exe predict.py --data-dir dev_extras\selfcheck --out-dir dev_extras\out
.\.venv\Scripts\python.exe dev_extras\verify.py --data-dir dev_extras\selfcheck --out-dir dev_extras\out
```

## 重新產生 requirements.txt

```powershell
.\.venv\Scripts\python.exe dev_extras\pin_requirements.py | Set-Content -Encoding ascii requirements.txt
```
