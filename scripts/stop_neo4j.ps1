$ErrorActionPreference = 'Stop'
$containerName = 'diabetes-neo4j'

docker info --format '{{.ServerVersion}}' *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Error 'Docker Desktop is not running. No container or volume was changed.'
    exit 1
}

docker inspect $containerName *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Output 'Neo4j container does not exist; no data was changed.'
    exit 0
}

$running = docker inspect --format '{{.State.Running}}' $containerName
if ($LASTEXITCODE -ne 0) { exit 1 }
if ($running -eq 'true') {
    docker stop $containerName *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Error 'Neo4j could not be stopped. The container and volume were preserved.'
        exit 1
    }
}
Write-Output 'Neo4j stopped. Its container and named data volumes were preserved.'
