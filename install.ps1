# LightLlama installer (Windows amd64), all-in-one:
#   irm https://raw.githubusercontent.com/dunkelness/lightllama/main/install.ps1 | iex
# No git/Go needed when a GitHub Release exists: resolves the
# latest release, downloads the prebuilt binary, verifies its
# SHA-256, installs to %LOCALAPPDATA%\Programs\LightLlama
# (previous kept as lightllama.exe.bak), adds it to the user PATH
# once, and finishes with version + doctor. Later upgrades:
# `lightllama update` / `lightllama update --check`.
# $env:LIGHTLLAMA_DRY_RUN='1' prints the plan and writes nothing.
# Routes, in order:
#   1. $env:LIGHTLLAMA_ZIP=C:\path\lightllama-binaries.zip (local zip)
#      $env:LIGHTLLAMA_BINARY=C:\path\lightllama-windows-amd64.exe
#   2. Release archive lightllama_<version>_windows_amd64.zip
#   3. Release raw binary lightllama-windows-amd64.exe
#   4. Source build: this checkout, else git clone + go build
#      (needs git+Go; $env:LIGHTLLAMA_NO_SOURCE=1 skips; dev version)
# Checksums fail-closed for zip/release routes; override with
# $env:LIGHTLLAMA_ALLOW_UNVERIFIED='1'. Optional authenticity:
# $env:LIGHTLLAMA_MINISIGN_PUBKEY=<public key from README> requires
# checksums.txt.minisig + minisign.exe. Not Microsoft code-signed
# (SmartScreen: More info -> Run anyway).
$ErrorActionPreference = 'Stop'
$Dir = if ($env:LIGHTLLAMA_INSTALL_DIR) { $env:LIGHTLLAMA_INSTALL_DIR } else { "$env:LOCALAPPDATA\Programs\LightLlama" }
$Raw = 'lightllama-windows-amd64.exe'
# Version: explicit override, else latest GitHub Release, else
# the pinned next release (404s until published; zip/source
# fallbacks below take over, never a fake success).
$Version = $env:LIGHTLLAMA_VERSION
if ($Version) {
  if ($Version -match '^[0-9]') { $Version = "v$Version" }
} elseif (-not $env:LIGHTLLAMA_DOWNLOAD_BASE -and -not $env:LIGHTLLAMA_ZIP -and -not $env:LIGHTLLAMA_BINARY -and $env:LIGHTLLAMA_DRY_RUN -ne '1') {
  try {
    $rel = Invoke-RestMethod 'https://api.github.com/repos/dunkelness/lightllama/releases/latest' -Headers @{ 'User-Agent' = 'lightllama-installer' }
    if ($rel.tag_name -match '^v[0-9]') { $Version = $rel.tag_name; Write-Host "Latest release: $Version" }
  } catch { }
  if (-not $Version) { $Version = 'v1.9.0'; Write-Host "No published GitHub Release found (or offline); trying $Version, then zip/source fallbacks" }
} else { $Version = 'v1.9.0' }
$Base = if ($env:LIGHTLLAMA_DOWNLOAD_BASE) { $env:LIGHTLLAMA_DOWNLOAD_BASE } else { "https://github.com/dunkelness/lightllama/releases/download/$Version" }
$Asset = "lightllama_${Version}_windows_amd64.zip"
if ($env:LIGHTLLAMA_DRY_RUN -eq '1') {
  Write-Host 'LightLlama install plan (dry run, nothing written):'
  Write-Host "  download:  $Base/$Asset (fallback: $Base/$Raw; SHA-256 vs checksums.txt, fail-closed)"
  Write-Host "  install:   $Dir\lightllama.exe (previous kept as lightllama.exe.bak)"
  Write-Host "  PATH:      add $Dir to the user PATH once"
  Write-Host '  finish:    lightllama version; lightllama doctor'
  exit 0
}
New-Item -ItemType Directory -Force $Dir | Out-Null
$Tmp = Join-Path $env:TEMP ("lightllama-" + [guid]::NewGuid())
New-Item -ItemType Directory $Tmp | Out-Null

function Finish($Exe) {
  if (Test-Path "$Dir\lightllama.exe") { Copy-Item "$Dir\lightllama.exe" "$Dir\lightllama.exe.bak" -Force }
  Copy-Item $Exe "$Dir\lightllama.exe" -Force
  & "$Dir\lightllama.exe" version
  if ($LASTEXITCODE -ne 0) {
    if (Test-Path "$Dir\lightllama.exe.bak") { Copy-Item "$Dir\lightllama.exe.bak" "$Dir\lightllama.exe" -Force; Write-Host 'New binary does not run here; previous binary restored from lightllama.exe.bak' }
    throw "Installed $Dir\lightllama.exe but it does not run on this machine; install FAILED"
  }
  $path = [Environment]::GetEnvironmentVariable('Path', 'User')
  $segments = if ([string]::IsNullOrEmpty($path)) { @() } else { $path -split ';' }
  if ($segments -notcontains $Dir) {
    [Environment]::SetEnvironmentVariable('Path', (($segments + $Dir) -join ';'), 'User')
    Write-Host "PATH: added $Dir to the user PATH (open a new terminal)"
  }
  & "$Dir\lightllama.exe" doctor
  Write-Host 'Open a new terminal. Next: lightllama search qwen3'
  Write-Host '      lightllama run qwen2.5:0.5b "Hola en una frase"'
  exit 0
}
function Verify($File, $Sums, $Name) {
  if (-not (Test-Path $Sums)) {
    if ($env:LIGHTLLAMA_ALLOW_UNVERIFIED -eq '1') { Write-Warning "No checksums.txt; installing $Name UNVERIFIED"; return }
    throw "No checksums.txt available for $Name; refusing unverified install (set LIGHTLLAMA_ALLOW_UNVERIFIED=1 to override)"
  }
  if ($env:LIGHTLLAMA_MINISIGN_PUBKEY) {
    if (-not (Get-Command minisign -ErrorAction SilentlyContinue)) { throw 'LIGHTLLAMA_MINISIGN_PUBKEY set but minisign not found; refusing' }
    if (-not (Test-Path "$Sums.minisig")) { throw "LIGHTLLAMA_MINISIGN_PUBKEY set but $Sums.minisig missing; refusing" }
    & minisign -Vm $Sums -P $env:LIGHTLLAMA_MINISIGN_PUBKEY | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'minisign verification FAILED for checksums.txt; refusing to install' }
    Write-Host 'minisign OK: checksums.txt'
  }
  $line = Get-Content $Sums | Where-Object { $_ -match ('\s\*?' + [regex]::Escape($Name) + '$') } | Select-Object -First 1
  if (-not $line) {
    if ($env:LIGHTLLAMA_ALLOW_UNVERIFIED -eq '1') { Write-Warning "$Name not in checksums.txt; installing UNVERIFIED"; return }
    throw "$Name not listed in checksums.txt; refusing unverified install"
  }
  $want = ($line -split '\s+')[0].ToLower()
  $got = (Get-FileHash $File -Algorithm SHA256).Hash.ToLower()
  if ($want -ne $got) { throw "Checksum verification FAILED for $Name (want $want, got $got); refusing to install" }
  Write-Host "Checksum OK: $Name"
}
function TryDownload($Url, $Dest) {
  try { Invoke-WebRequest $Url -OutFile $Dest -UseBasicParsing; return $true }
  catch { return $false }
}

try {
  # 1. Local zip / binary
  if ($env:LIGHTLLAMA_BINARY) {
    if (-not (Test-Path $env:LIGHTLLAMA_BINARY)) { throw "LIGHTLLAMA_BINARY not found: $($env:LIGHTLLAMA_BINARY)" }
    Finish $env:LIGHTLLAMA_BINARY
  }
  if ($env:LIGHTLLAMA_ZIP) {
    if (-not (Test-Path $env:LIGHTLLAMA_ZIP)) { throw "LIGHTLLAMA_ZIP not found: $($env:LIGHTLLAMA_ZIP)" }
    Expand-Archive $env:LIGHTLLAMA_ZIP -DestinationPath "$Tmp\zip" -Force
    $zipSig = Join-Path (Split-Path $env:LIGHTLLAMA_ZIP) 'checksums-binaries.txt.minisig'
    if (Test-Path $zipSig) { Copy-Item $zipSig "$Tmp\zip\checksums.txt.minisig" -Force }
    if (-not (Test-Path "$Tmp\zip\$Raw")) { throw "$($env:LIGHTLLAMA_ZIP) does not contain $Raw" }
    Verify "$Tmp\zip\$Raw" "$Tmp\zip\checksums.txt" $Raw
    Finish "$Tmp\zip\$Raw"
  }
  # 2. Release archive
  Write-Host "Downloading $Base/$Asset"
  if (TryDownload "$Base/$Asset" "$Tmp\$Asset") {
    [void](TryDownload "$Base/checksums.txt" "$Tmp\checksums.txt")
    [void](TryDownload "$Base/checksums.txt.minisig" "$Tmp\checksums.txt.minisig")
    Verify "$Tmp\$Asset" "$Tmp\checksums.txt" $Asset
    Expand-Archive "$Tmp\$Asset" -DestinationPath $Tmp -Force
    if (-not (Test-Path "$Tmp\lightllama.exe")) { throw "Archive $Asset did not contain lightllama.exe" }
    Finish "$Tmp\lightllama.exe"
  }
  Write-Host "Release archive not available ($Version may not be published yet); trying raw binary asset..."
  # 3. Release raw binary
  if (TryDownload "$Base/$Raw" "$Tmp\$Raw") {
    [void](TryDownload "$Base/checksums.txt" "$Tmp\checksums.txt")
    [void](TryDownload "$Base/checksums.txt.minisig" "$Tmp\checksums.txt.minisig")
    Verify "$Tmp\$Raw" "$Tmp\checksums.txt" $Raw
    Finish "$Tmp\$Raw"
  }
  Write-Host "No release asset found at $Base"
  # 4. Source build
  if ($env:LIGHTLLAMA_NO_SOURCE -ne '1' -and (Get-Command go -ErrorAction SilentlyContinue)) {
    $here = if ($PSScriptRoot) { $PSScriptRoot } else { '.' }
    if ((Test-Path "$here\go.mod") -and (Test-Path "$here\cmd\lightllama")) {
      Write-Host "Building from this checkout ($here) with Go..."
      Push-Location $here; $env:CGO_ENABLED = '0'
      go build -trimpath -ldflags "-s -w" -o "$Tmp\lightllama.exe" ./cmd/lightllama
      Pop-Location; Finish "$Tmp\lightllama.exe"
    } elseif (Get-Command git -ErrorAction SilentlyContinue) {
      Write-Host 'Building from source: git clone https://github.com/dunkelness/lightllama.git ...'
      git clone --depth 1 https://github.com/dunkelness/lightllama.git "$Tmp\src"
      Push-Location "$Tmp\src"; $env:CGO_ENABLED = '0'
      go build -trimpath -ldflags "-s -w" -o "$Tmp\lightllama.exe" ./cmd/lightllama
      Pop-Location; Finish "$Tmp\lightllama.exe"
    }
  }
  Write-Host @"
Could not install LightLlama automatically. Pick one route:
  A) Zip (no Go/git): get lightllama-binaries.zip, then
       `$env:LIGHTLLAMA_ZIP='C:\path\to\lightllama-binaries.zip'; .\install.ps1
     or unzip it and run .\lightllama-windows-amd64.exe doctor
  B) Source (needs Go 1.23+ and git):
       git clone https://github.com/dunkelness/lightllama.git
       cd lightllama; go build -o lightllama.exe ./cmd/lightllama; .\lightllama.exe doctor
  C) Retry later once release $Version is published.
"@
  exit 1
} finally {
  Remove-Item $Tmp -Recurse -Force -ErrorAction SilentlyContinue
}
