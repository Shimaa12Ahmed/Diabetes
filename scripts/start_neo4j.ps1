$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$composeFile = Join-Path $projectRoot 'docker-compose.yml'
$containerName = 'diabetes-neo4j'

Push-Location $projectRoot
try {
    if (-not (Test-Path -LiteralPath '.env')) {
        Write-Error 'Root .env is missing. Run python scripts/configure_env.py first.'
        exit 2
    }

    docker info --format '{{.ServerVersion}}' *> $null
    if ($LASTEXITCODE -ne 0) {
        $desktopCandidates = @(
            (Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'),
            (Join-Path $env:LOCALAPPDATA 'Programs\Docker\Docker\Docker Desktop.exe')
        )
        $desktop = $desktopCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        if (-not $desktop) {
            Write-Error 'Docker Desktop was not found. Install and start Docker Desktop first.'
            exit 2
        }
        if (-not (Get-Process -Name 'Docker Desktop' -ErrorAction SilentlyContinue)) {
            $null = Start-Process -FilePath $desktop -WindowStyle Hidden
        }
        $engineReady = $false
        for ($i = 0; $i -lt 40; $i++) {
            docker info --format '{{.ServerVersion}}' *> $null
            if ($LASTEXITCODE -eq 0) { $engineReady = $true; break }
            Start-Sleep -Seconds 3
        }
        if (-not $engineReady) {
            Write-Error 'Docker Desktop did not become ready. No database state was changed.'
            exit 3
        }
    }

    $python = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
    & $python -c "from dotenv import dotenv_values; from pathlib import Path; import sys; v=dotenv_values(Path('.env')); sys.exit(0 if v.get('NEO4J_USER', 'neo4j') == 'neo4j' and v.get('NEO4J_PASSWORD') else 1)"
    if ($LASTEXITCODE -ne 0) {
        Write-Error 'Set NEO4J_USER=neo4j and a non-empty NEO4J_PASSWORD in the root .env.'
        exit 2
    }

    docker compose --file $composeFile config --quiet
    if ($LASTEXITCODE -ne 0) {
        Write-Error 'Compose configuration is invalid. Review .env and docker-compose.yml.'
        exit 2
    }

    docker inspect $containerName *> $null
    if ($LASTEXITCODE -eq 0) {
        $image = docker inspect --format '{{.Config.Image}}' $containerName
        if ($image -notmatch '^neo4j:5(\.|-)') {
            Write-Error 'A container named diabetes-neo4j exists with a different image. It was left untouched.'
            exit 4
        }
        $running = docker inspect --format '{{.State.Running}}' $containerName
        if ($running -ne 'true') {
            docker start $containerName *> $null
            if ($LASTEXITCODE -ne 0) {
                Write-Error 'Existing Neo4j container did not start. It and its data were preserved.'
                exit 4
            }
        }
    }
    else {
        docker compose --file $composeFile up --detach neo4j
        if ($LASTEXITCODE -ne 0) {
            Write-Error 'Neo4j could not be started. Existing volumes were not removed.'
            exit 4
        }
    }

    $checkScript = Join-Path $projectRoot 'scripts\check_neo4j.py'
    $ready = $false
    for ($i = 0; $i -lt 40; $i++) {
        & $python $checkScript --quiet *> $null
        if ($LASTEXITCODE -eq 0) { $ready = $true; break }
        Start-Sleep -Seconds 3
    }
    if (-not $ready) {
        Write-Error 'Neo4j did not become ready. Existing container and volume were left intact.'
        exit 5
    }
    Write-Output 'Neo4j is ready at the configured local Bolt endpoint. Existing healthy containers are reused.'
}
finally {
    Pop-Location
}
