"""打包交件用的 zip。在專案根目錄的 PowerShell 執行：

    .\\.venv\\Scripts\\python.exe dev_extras\\make_zip.py

做的事：
1. 檢查交件內容：報告 PDF、notebook 從頭跑完且沒有錯誤、requirements.txt、predict.py、4 個模型。
2. 只把交件需要的檔案（白名單）放進 ML_Final_4112056015_4112056005.zip；
   不放 data/、dev_extras/、.venv/。zip 內路徑一律用 /，Windows、macOS、Linux 解壓都正常。
3. 把 zip 解壓到暫存資料夾，在只有 predict.py、models/、requirements.txt 和自我檢查資料的乾淨資料夾
   跑一次 predict.py 與 verify.py，確認解壓出來的東西真的能用。
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

NAME = "ML_Final_4112056015_4112056005"   # zip 檔名，也是 zip 內最上層資料夾的名稱
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = os.path.join(ROOT, "dev_extras")
MODELS = ["models/cifar_classical.joblib", "models/cifar_cnn.pt", "models/housing.joblib", "models/climate.pt"]


def fail(msg):
    print(f"\n[停止] {msg}")
    sys.exit(1)


def ok(msg):
    print(f"[OK] {msg}")


os.chdir(ROOT)
print(f"== 1/3 檢查交件內容（{ROOT}）==")

# 報告：優先用 report.pdf；沒有的話，根目錄只有一個 PDF 就用它，放進 zip 時改名為 report.pdf
if os.path.exists("report.pdf"):
    report = "report.pdf"
else:
    pdfs = sorted(glob.glob("*.pdf"))
    if not pdfs:
        fail("根目錄找不到報告 PDF。請從投影片匯出 PDF，放在 ml_final.ipynb 旁邊後再執行一次。")
    if len(pdfs) > 1:
        fail(f"根目錄有多個 PDF：{pdfs}。請只留報告那一個，或把它改名為 report.pdf。")
    report = pdfs[0]
with open(report, "rb") as f:
    if f.read(5) != b"%PDF-":
        fail(f"{report} 不是有效的 PDF 檔。")
ok(f"報告：{report}（{os.path.getsize(report) / 1e6:.1f} MB，zip 內命名為 report.pdf）")

# notebook：執行編號 1..N 連續、沒有錯誤輸出
with open("ml_final.ipynb", encoding="utf-8") as f:
    nb = json.load(f)
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
counts = [c.get("execution_count") for c in code]
errors = [o.get("ename") for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
if errors:
    fail(f"ml_final.ipynb 有錯誤輸出：{errors}。請 Restart 後 Run All 再存檔。")
if counts != list(range(1, len(code) + 1)):
    fail("ml_final.ipynb 的執行編號不是 1 到 N 連續（不是一次從頭跑完）。請 Restart 後 Run All 再存檔。")
ok(f"ml_final.ipynb：{len(code)} 個程式格從頭依序執行，沒有錯誤")

with open("requirements.txt", encoding="utf-8") as f:
    first = f.readline().strip()
if not first.startswith("# Python"):
    fail("requirements.txt 第一行應該是 Python 版本的註解（助教 12/1 的要求）。")
ok(f"requirements.txt：{first}")

for p in ["predict.py", "README.md", "splits/splits.npz"] + MODELS:
    if not os.path.exists(p):
        fail(f"找不到 {p}")
ok("predict.py、README.md、splits/splits.npz 與 4 個模型都在")

# 白名單
files = ["ml_final.ipynb", "requirements.txt", "predict.py", "README.md", report, "splits/splits.npz"] + MODELS
files += sorted(glob.glob("results/*")) + sorted(glob.glob("figures/*"))
files = [p for p in files if os.path.isfile(p)]

print(f"\n== 2/3 打包 {NAME}.zip ==")
out = os.path.join(ROOT, NAME + ".zip")
tmp_out = out + ".tmp"
with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in files:
        arc = "report.pdf" if p == report else p.replace(os.sep, "/")
        z.write(p, f"{NAME}/{arc}")
os.replace(tmp_out, out)

with zipfile.ZipFile(out) as z:
    bad = z.testzip()
    names = z.namelist()
if bad:
    fail(f"zip 驗證失敗：{bad}")
top = sorted({n.split("/")[1] for n in names})
ok(f"{len(names)} 個檔案，CRC 檢查通過；最上層：{', '.join(top)}")
print(f"     大小 {os.path.getsize(out) / 1e6:.1f} MB → {out}")

print("\n== 3/3 解壓後在乾淨資料夾跑 predict.py 與 verify.py ==")
selfcheck = os.path.join(DEV, "selfcheck")
if not os.path.isdir(selfcheck):
    print("找不到 dev_extras/selfcheck，略過這一步。")
    sys.exit(0)
work = tempfile.mkdtemp(prefix="ml_zipcheck_")
try:
    with zipfile.ZipFile(out) as z:
        z.extractall(work)
    src = os.path.join(work, NAME)
    clean = os.path.join(work, "clean")
    os.makedirs(clean)
    for p in ["predict.py", "requirements.txt"]:
        shutil.copy(os.path.join(src, p), clean)
    shutil.copytree(os.path.join(src, "models"), os.path.join(clean, "models"))
    shutil.copytree(selfcheck, os.path.join(clean, "selfcheck"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")      # 模擬助教沒有 GPU 的環境
    r1 = subprocess.run([sys.executable, "predict.py", "--data-dir", "selfcheck", "--out-dir", "out"],
                        cwd=clean, env=env)
    r2 = subprocess.run([sys.executable, os.path.join(DEV, "verify.py"), "--data-dir", "selfcheck",
                         "--out-dir", "out"], cwd=clean, env=env)
    if r1.returncode != 0 or r2.returncode != 0:
        fail("解壓後的 predict.py 或 verify.py 執行失敗，看上面的訊息。")
finally:
    shutil.rmtree(work, ignore_errors=True)

print(f"\n完成：{NAME}.zip 可以直接上傳 iLearning（記得確認上傳大小上限）。")
