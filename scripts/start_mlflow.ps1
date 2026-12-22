param([int]$Port = 5000)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Store = Join-Path $Root "mlflow_store"
New-Item -ItemType Directory -Force -Path $Store | Out-Null
$Database = (Join-Path $Store "tracking.db").Replace("\", "/")
$Artifacts = Join-Path $Store "artifacts"
New-Item -ItemType Directory -Force -Path $Artifacts | Out-Null
$ArtifactUri = ([System.Uri]::new($Artifacts + [System.IO.Path]::DirectorySeparatorChar)).AbsoluteUri
Push-Location $Root
try {
    & (Join-Path $Root ".venv/Scripts/python.exe") -m mlflow server `
        --backend-store-uri "sqlite:///$Database" `
        --default-artifact-root $ArtifactUri --host 127.0.0.1 --port $Port --workers 1
} finally {
    Pop-Location
}
