# 整理 ML 期末專題資料夾，變成交件格式。重複執行也安全。
# 執行方式（在專案根目錄）：powershell -ExecutionPolicy Bypass -File .\dev_extras\organize.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$dev = Join-Path $root "dev_extras"
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "找不到 $py，請確認 .venv 在專案根目錄" }

Write-Host "== 1/5 確認 ml_final.ipynb 是含 A4 的最終版 ==" -ForegroundColor Cyan
if (-not (Test-Path "ml_final.ipynb")) { throw "找不到 ml_final.ipynb，先停下來" }
$nb = Get-Content "ml_final.ipynb" -Raw -Encoding UTF8
if ($nb -notmatch "A4-3" -or $nb -notmatch "Random Forest Regressor") {
    throw "ml_final.ipynb 不是最終版（缺 A4 或附錄），先停下來，不刪任何檔案"
}
Write-Host "OK"

Write-Host "== 2/5 用 .venv 的實際版本產生 requirements.txt ==" -ForegroundColor Cyan
$pin = if (Test-Path "pin_requirements.py") { "pin_requirements.py" } else { Join-Path $dev "pin_requirements.py" }
$req = & $py $pin
if ($LASTEXITCODE -ne 0) { throw "pin_requirements.py 執行失敗" }
$req | Set-Content -Encoding ascii "requirements.txt"
Get-Content "requirements.txt"

Write-Host "== 3/5 把不用交的工具搬到 dev_extras\ ==" -ForegroundColor Cyan
New-Item -ItemType Directory -Force $dev | Out-Null
foreach ($f in "make_selfcheck.py", "verify.py", "pin_requirements.py", "selfcheck", "out") {
    if ((Test-Path $f) -and -not (Test-Path (Join-Path $dev $f))) {
        Move-Item $f $dev
        Write-Host "搬移 $f"
    } elseif ((Test-Path $f) -and (Test-Path (Join-Path $dev $f))) {
        Write-Host "略過 $f（dev_extras 裡已經有同名的，請手動確認）" -ForegroundColor Yellow
    }
}

Write-Host "== 4/5 刪除舊 notebook 與暫存資料夾 ==" -ForegroundColor Cyan
foreach ($f in "ml_final_v2.ipynb", "__pycache__", ".ipynb_checkpoints") {
    if (Test-Path $f) {
        Remove-Item $f -Recurse -Force
        Write-Host "刪除 $f"
    }
}

Write-Host "== 5/5 在乾淨資料夾跑一次自我檢查（只放 predict.py、models、requirements.txt、selfcheck） ==" -ForegroundColor Cyan
$tmp = Join-Path $env:TEMP ("ml_selfcheck_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory $tmp | Out-Null
Copy-Item "predict.py", "requirements.txt" $tmp
Copy-Item "models" (Join-Path $tmp "models") -Recurse
Copy-Item (Join-Path $dev "selfcheck") (Join-Path $tmp "selfcheck") -Recurse
$env:CUDA_VISIBLE_DEVICES = "-1"   # 模擬助教沒有 GPU 的環境
Push-Location $tmp
try {
    & $py "predict.py" --data-dir selfcheck --out-dir out
    & $py (Join-Path $dev "verify.py") --data-dir selfcheck --out-dir out
} finally {
    Pop-Location
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
}
New-Item -ItemType Directory -Force (Join-Path $dev "out") | Out-Null
Copy-Item (Join-Path $tmp "out\*") (Join-Path $dev "out") -Force
Remove-Item $tmp -Recurse -Force

Write-Host ""
Write-Host "== 整理完成，目前的資料夾 ==" -ForegroundColor Green
Get-ChildItem -Force | Where-Object { $_.Name -ne ".venv" } | Format-Table Mode, LastWriteTime, Length, Name -AutoSize
