param(
    [Parameter(Mandatory)][string]$Server,
    [Parameter(Mandatory)][string]$Model,
    [string]$VisionProjector,
    [ValidateRange(1, 262144)][int]$Context = 8192,
    [ValidateRange(1, 2048)][int]$MicroBatch = 256,
    [switch]$Ptq1Mmq,
    [ValidateSet('off','16','32')][string]$GdnChunk = 'off',
    [ValidateSet('q4_0','q8_0','turbo3','f16')][string]$Cache = 'q4_0',
    [ValidateRange(0, 3)][int]$DraftTokens = 0,
    [ValidateRange(-1, 65536)][int]$HostCacheMiB,
    [ValidateRange(0, 32)][int]$Checkpoints,
    [ValidateSet('auto','off','decode','force')][string]$CudaGraphs = 'auto',
    [switch]$FastCopy,
    [switch]$DisableConcatTile,
    [ValidateRange(1, 65535)][int]$Port = 8080
)

$ErrorActionPreference = 'Stop'
$serverPath = (Resolve-Path -LiteralPath $Server).ProviderPath
$modelPath = (Resolve-Path -LiteralPath $Model).ProviderPath
$arguments = @(
    '-m', $modelPath, '-ngl', '99', '-c', "$Context", '-b', "$MicroBatch", '-ub', "$MicroBatch",
    '-fa', 'on', '-np', '1', '-ctk', $Cache, '-ctv', $Cache,
    '--jinja', '--host', '127.0.0.1', '--port', "$Port"
)
if ($VisionProjector) {
    $arguments += @('--mmproj', (Resolve-Path -LiteralPath $VisionProjector).ProviderPath)
}
if ($PSBoundParameters.ContainsKey('HostCacheMiB')) {
    $arguments += @('--cache-ram', "$HostCacheMiB")
}
if ($PSBoundParameters.ContainsKey('Checkpoints')) {
    $arguments += @('--ctx-checkpoints', "$Checkpoints")
}
if ($DraftTokens -gt 0) {
    $arguments += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$DraftTokens")
    if ($Cache -eq 'turbo3') {
        $arguments += @('-ctkd', 'q4_0', '-ctvd', 'q4_0')
    }
} else {
    $arguments += @('--spec-type', 'none')
}

$environment = @{
    GGML_CUDA_GDN_PASCAL_CHUNK = $GdnChunk
    GGML_CUDA_PASCAL_PTQ1_MMQ = $(if ($Ptq1Mmq) { '1' } else { [NullString]::Value })
    GGML_CUDA_PASCAL_GRAPHS = $(if ($CudaGraphs -in 'decode','force') { $CudaGraphs } else { [NullString]::Value })
    GGML_CUDA_DISABLE_GRAPHS = $(if ($CudaGraphs -eq 'off') { '1' } else { [NullString]::Value })
    GGML_CUDA_PASCAL_FAST_CPY = [string][int]$FastCopy.IsPresent
    GGML_CUDA_PASCAL_DISABLE_CONCAT_TILE = $(if ($DisableConcatTile) { '1' } else { [NullString]::Value })
}
$previous = @{}
foreach ($name in $environment.Keys) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    foreach ($name in $environment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $environment[$name], 'Process')
    }
    Write-Host "PrismML; Ptq1Mmq=$Ptq1Mmq; GdnChunk=$GdnChunk; Cache=$Cache; Draft=$DraftTokens; Context=$Context; CudaGraphs=$CudaGraphs; FastCopy=$FastCopy; ConcatTile=$(-not $DisableConcatTile.IsPresent)"
    & $serverPath @arguments
    if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE." }
} finally {
    foreach ($name in $previous.Keys) {
        $value = $previous[$name]
        if ($null -eq $value) { $value = [NullString]::Value }
        [Environment]::SetEnvironmentVariable($name, $value, 'Process')
    }
}
