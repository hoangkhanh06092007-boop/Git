[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
$Parent = Split-Path -Parent $Root
$ShareDir = Join-Path $Parent "Do_An_ViVQA_RAG_GuiBan"
$ShareZip = Join-Path $Parent "Do_An_ViVQA_RAG_GuiBan.zip"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  DONG GOI DU AN DE GUI CHO MAY KHAC (BO VENV CHO NHE)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Goi gui ban se tu dong:" -ForegroundColor White
Write-Host "  - LOAI BO thu muc venv/ (~1.8 GB) vi venv khong chay cheo may duoc." -ForegroundColor Gray
Write-Host "  - GIU NGUYEN data/, chroma_db/, outputs/, src/, Chay_Ung_Dung.bat." -ForegroundColor Gray
Write-Host "  - May nguoi nhan chi can giai nen va bam dup Chay_Ung_Dung.bat la tu chay!" -ForegroundColor Green
Write-Host ""

$ansEnv = Read-Host "Ban co muon KEM THEO tep .env (chua API Key cua ban) khong? [Y/N] (mac dinh: N)"
$includeEnv = ($ansEnv -match "^[Yy]")

$ansZip = Read-Host "Ban co muon nen thanh 1 tep .zip luon khong? [Y/N] (mac dinh: Y)"
$makeZip = -not ($ansZip -match "^[Nn]")

if (Test-Path $ShareDir) {
    Remove-Item -Path $ShareDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $ShareDir | Out-Null

Write-Host ""
Write-Host "-> Dang sao chep du an sach ra: $ShareDir ..." -ForegroundColor Yellow

$excludeDirs = @("venv", ".venv", "tools", "__pycache__", ".git", ".vscode", ".idea")
$excludeFiles = @("*.pyc", "*.pyo", "*.log")
if (-not $includeEnv) {
    $excludeFiles += ".env"
}

$roboArgs = @(
    $Root,
    $ShareDir,
    "/E",
    "/R:2",
    "/W:1",
    "/NFL",
    "/NDL",
    "/NJH",
    "/NJS",
    "/XD"
) + $excludeDirs + @("/XF") + $excludeFiles

& robocopy @roboArgs | Out-Null
$rc = $LASTEXITCODE
if ($rc -ge 8) {
    Write-Host "[LOI] Sao chep that bai (robocopy code $rc)." -ForegroundColor Red
    exit 1
}

# Tinh dung luong thu muc sau khi dong goi
$totalBytes = (Get-ChildItem -Path $ShareDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$totalMB = [math]::Round($totalBytes / 1MB, 1)
Write-Host "[OK] Da tao thu muc sach: $ShareDir ($totalMB MB)" -ForegroundColor Green

if ($makeZip) {
    Write-Host "-> Dang nen thanh tep ZIP (co the mat 15-40 giay)..." -ForegroundColor Yellow
    if (Test-Path $ShareZip) { Remove-Item $ShareZip -Force }
    Compress-Archive -Path "$ShareDir\*" -DestinationPath $ShareZip -CompressionLevel Optimal
    $zipMB = [math]::Round((Get-Item $ShareZip).Length / 1MB, 1)
    Write-Host "[OK] Da nen thanh cong: $ShareZip ($zipMB MB)" -ForegroundColor Green
}

Write-Host ""
Write-Host "=== HUONG DAN CHO NGUOI NHAN ===" -ForegroundColor Cyan
Write-Host "1. Giai nen tep ZIP (hoac mo thu muc Do_An_ViVQA_RAG_GuiBan)."
Write-Host "2. Bam dup tep 'Chay_Ung_Dung.bat'."
Write-Host "3. Lan dau se tu dong tai Python 3.12 + thu vien (1-3 phut), sau do tu mo Web!"
if (-not $includeEnv) {
    Write-Host "4. Dan GEMINI_API_KEY (lay mien phi tai aistudio.google.com) vao cua so hoac thanh ben trai Web."
}
Write-Host ""
