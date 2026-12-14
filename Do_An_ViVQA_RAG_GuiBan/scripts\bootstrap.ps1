[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  HE THONG MULTIMODAL RAG SINH HOC (LOP 6 - 12)" -ForegroundColor Cyan
Write-Host "  Khoi dong tu dong 1-Click (Ho tro chay tren moi may Windows)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

$VenvPython = Join-Path $Root "venv\Scripts\python.exe"
$VenvStreamlit = Join-Path $Root "venv\Scripts\streamlit.exe"

function Test-VenvHealthy {
    if (-not (Test-Path $VenvPython) -or -not (Test-Path $VenvStreamlit)) {
        return $false
    }
    try {
        & $VenvPython -c "import streamlit, chromadb, google.genai, sentence_transformers, pymupdf, plotly, pandas, openpyxl, sklearn, pypdf, dotenv" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Get-PortableUv {
    $sysUv = Get-Command uv -ErrorAction SilentlyContinue
    if ($sysUv) { return $sysUv.Source }

    $toolsDir = Join-Path $Root "tools"
    $uvExe = Join-Path $toolsDir "uv.exe"
    if (Test-Path $uvExe) { return $uvExe }

    Write-Host "[1/4] Dang tai cong cu cai dat nhanh (uv portable, khong can quyen Admin)..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
    $zipPath = Join-Path $toolsDir "uv.zip"
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zipPath -UseBasicParsing -TimeoutSec 60
        Expand-Archive -Path $zipPath -DestinationPath $toolsDir -Force
        Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
        $found = Get-ChildItem -Path $toolsDir -Filter "uv.exe" -Recurse | Select-Object -First 1
        if ($found -and $found.FullName -ne $uvExe) {
            Move-Item -Path $found.FullName -Destination $uvExe -Force
        }
        if (Test-Path $uvExe) { return $uvExe }
    } catch {
        Write-Host "[Canh bao] Khong tai duoc uv tu dong ($($_.Exception.Message)). Chuyen sang dung Python he thong..." -ForegroundColor DarkYellow
    }
    return $null
}

function Find-SystemPython310to312 {
    $candidates = @(
        @("py", @("-3.12")),
        @("py", @("-3.11")),
        @("py", @("-3.10")),
        @("python3.12", @()),
        @("python3.11", @()),
        @("python3.10", @()),
        @("python", @())
    )
    foreach ($item in $candidates) {
        $cmd = $item[0]
        $prefix = $item[1]
        if (Get-Command $cmd -ErrorAction SilentlyContinue) {
            try {
                $ver = & $cmd @prefix -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
                if ($ver -match "^3\.(10|11|12)$") {
                    $exe = & $cmd @prefix -c "import sys; print(sys.executable)" 2>$null
                    if ($exe -and (Test-Path $exe.Trim())) {
                        return $exe.Trim()
                    }
                }
            } catch {}
        }
    }
    return $null
}

# 1. Kiem tra moi truong ao venv (tu dong cai dat lan dau tren may moi)
if (-not (Test-VenvHealthy)) {
    Write-Host "[Thiet lap lan dau] Chua co moi truong Python phu hop tren may nay." -ForegroundColor Yellow
    Write-Host "He thong se tu dong cai dat (chi lam 1 lan duy nhat, mat khoang 1-3 phut)..." -ForegroundColor Yellow
    Write-Host ""

    if (Test-Path (Join-Path $Root "venv")) {
        Write-Host "-> Phat hien thu muc venv cu (hoac chep tu may khac), dang tao lai sach se..." -ForegroundColor DarkYellow
        Remove-Item -Path (Join-Path $Root "venv") -Recurse -Force -ErrorAction SilentlyContinue
    }

    $corePkgs = @(
        "chromadb==1.5.9",
        "google-genai>=1.0.0",
        "sentence-transformers>=3.0.0",
        "streamlit>=1.40.0",
        "pandas>=2.2.0",
        "openpyxl>=3.1.0",
        "scikit-learn>=1.5.0",
        "numpy>=1.26.0",
        "pypdf>=5.0.0",
        "pymupdf>=1.24.0",
        "pillow>=10.0.0",
        "python-dotenv>=1.0.0",
        "plotly>=5.20.0",
        "altair>=5.0.0",
        "tqdm>=4.66.0"
    )

    $uvPath = Get-PortableUv
    if ($uvPath) {
        Write-Host "[2/4] Dang khoi tao moi truong Python 3.12 bang uv..." -ForegroundColor Cyan
        & $uvPath venv --python 3.12 (Join-Path $Root "venv")
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[Loi] Khong the tao moi truong Python 3.12 bang uv." -ForegroundColor Red
            exit 1
        }

        Write-Host "[3/4] Dang cai dat PyTorch (ban CPU gon nhe, tuong thich moi may)..." -ForegroundColor Cyan
        & $uvPath pip install --python $VenvPython torch --index-url "https://download.pytorch.org/whl/cpu"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[Loi] Cai dat PyTorch that bai. Vui long kiem tra ket noi mang." -ForegroundColor Red
            exit 1
        }

        Write-Host "[4/4] Dang cai dat cac thu vien ChromaDB, Gemini AI, Streamlit..." -ForegroundColor Cyan
        & $uvPath pip install --python $VenvPython @corePkgs
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[Loi] Cai dat thu vien that bai. Vui long kiem tra ket noi mang." -ForegroundColor Red
            exit 1
        }
    } else {
        $sysPy = Find-SystemPython310to312
        if (-not $sysPy) {
            Write-Host "[LOI] May nay chua cai Python 3.10 - 3.12 va khong tai duoc uv tu dong." -ForegroundColor Red
            Write-Host "Vui long cai Python 3.12 tai https://www.python.org/downloads/ (nho tich 'Add python.exe to PATH') roi bam chay lai." -ForegroundColor Yellow
            exit 1
        }
        Write-Host "[2/4] Dang tao moi truong ao bang $sysPy..." -ForegroundColor Cyan
        & $sysPy -m venv (Join-Path $Root "venv")
        & $VenvPython -m pip install --upgrade pip
        Write-Host "[3/4] Dang cai dat PyTorch CPU..." -ForegroundColor Cyan
        & $VenvPython -m pip install torch --index-url "https://download.pytorch.org/whl/cpu"
        Write-Host "[4/4] Dang cai dat cac thu vien du an..." -ForegroundColor Cyan
        & $VenvPython -m pip install @corePkgs
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[Loi] Cai dat thu vien that bai." -ForegroundColor Red
            exit 1
        }
    }
    Write-Host ""
    Write-Host "[OK] Hoan tat cai dat moi truong! Nhung lan sau se mo ngay trong 2 giay." -ForegroundColor Green
    Write-Host ""
} else {
    Write-Host "[OK] Moi truong Python & thu vien da san sang." -ForegroundColor Green
}

# 2. Kiem tra du lieu Train/Test (Step 1) va ChromaDB (Step 2)
if (-not (Test-Path (Join-Path $Root "outputs\vivqa_test_20pct.csv")) -or -not (Test-Path (Join-Path $Root "outputs\vivqa_kb_80pct.csv"))) {
    Write-Host "-> Dang chuan bi tap Train 80% / Test 20% (Step 1)..." -ForegroundColor Cyan
    & $VenvPython (Join-Path $Root "src\step1_prepare_data.py")
}

if (-not (Test-Path (Join-Path $Root "chroma_db\chroma.sqlite3"))) {
    Write-Host "-> Chua co kho vector chroma_db. Dang lap chi muc 7 cuon SGK PDF (Step 2)..." -ForegroundColor Cyan
    & $VenvPython (Join-Path $Root "src\step2_build_vectordb.py")
}

# 3. Kiem tra file .env (API Key)
$envFile = Join-Path $Root ".env"
if (-not (Test-Path $envFile)) {
    Write-Host ""
    Write-Host "[Luu y] Chua tim thay tep .env (chua co GEMINI_API_KEY)." -ForegroundColor Yellow
    Write-Host "Ban co the dan ma GEMINI_API_KEY ngay tai day (hoac bam Enter de nhap tren giao dien Web):" -ForegroundColor Yellow
    $inputKey = Read-Host "GEMINI_API_KEY"
    if ($inputKey -and $inputKey.Trim().Length -gt 5) {
        "GEMINI_API_KEY=$($inputKey.Trim())" | Out-File -FilePath $envFile -Encoding utf8
        Write-Host "[OK] Da luu GEMINI_API_KEY vao tep .env!" -ForegroundColor Green
    } else {
        Write-Host "-> Ban co the dan API Key o thanh ben trai (Sidebar) sau khi Web mo." -ForegroundColor DarkYellow
    }
}

# 4. Tat man hinh hoi Email lan dau cua Streamlit
$stUserDir = Join-Path $env:USERPROFILE ".streamlit"
$stCreds = Join-Path $stUserDir "credentials.toml"
if (-not (Test-Path $stUserDir)) {
    New-Item -ItemType Directory -Force -Path $stUserDir | Out-Null
}
if (-not (Test-Path $stCreds)) {
    "[general]`nemail = `"`"`n" | Out-File -FilePath $stCreds -Encoding ascii
}

# 5. Kiem tra cong 8501 va khoi chay Streamlit
$portBusy = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
if ($portBusy) {
    Write-Host ""
    Write-Host "[Thong bao] Ung dung da dang chay san tai http://localhost:8501" -ForegroundColor Green
    Write-Host "Dang mo trinh duyet..." -ForegroundColor Green
    Start-Process "http://localhost:8501"
    Start-Sleep -Seconds 2
    exit 0
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  Dang mo giao dien Web tai: http://localhost:8501" -ForegroundColor Green
Write-Host "  (Giu cua so nay mo trong khi su dung trang Web)" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""

& $VenvStreamlit run (Join-Path $Root "src\app_demo.py") --server.port 8501 --browser.gatherUsageStats false
