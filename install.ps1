$ErrorActionPreference='Stop'
$Version=if($env:LIGHTLLAMA_VERSION){$env:LIGHTLLAMA_VERSION}else{'v1.9.0'}
$Base=if($env:LIGHTLLAMA_DOWNLOAD_BASE){$env:LIGHTLLAMA_DOWNLOAD_BASE}else{"https://github.com/dunkelness/lightllama/releases/download/$Version"}
$Dir=if($env:LIGHTLLAMA_INSTALL_DIR){$env:LIGHTLLAMA_INSTALL_DIR}else{"$env:LOCALAPPDATA\Programs\LightLlama"}
$Asset="lightllama_${Version}_windows_amd64.zip"
New-Item -ItemType Directory -Force $Dir | Out-Null
$Tmp=Join-Path $env:TEMP ("lightllama-"+[guid]::NewGuid()); New-Item -ItemType Directory $Tmp | Out-Null
Invoke-WebRequest "$Base/$Asset" -OutFile "$Tmp\$Asset"
try { Invoke-WebRequest "$Base/checksums.txt" -OutFile "$Tmp\checksums.txt"; $line=Get-Content "$Tmp\checksums.txt" | Where-Object { $_ -match $Asset }; if($line){ $want=($line -split '\s+')[0]; $got=(Get-FileHash "$Tmp\$Asset" -Algorithm SHA256).Hash.ToLower(); if($want.ToLower() -ne $got){ throw 'Checksum verification failed' } } } catch { if($_.Exception.Message -eq 'Checksum verification failed'){ throw } }
Expand-Archive "$Tmp\$Asset" -DestinationPath $Tmp -Force
Copy-Item "$Tmp\lightllama.exe" "$Dir\lightllama.exe" -Force
$path=[Environment]::GetEnvironmentVariable('Path','User'); if($path -notlike "*$Dir*"){ [Environment]::SetEnvironmentVariable('Path',($path.TrimEnd(';')+';'+$Dir),'User') }
& "$Dir\lightllama.exe" doctor
Write-Host 'Open a new terminal. Next: lightllama search qwen3'
