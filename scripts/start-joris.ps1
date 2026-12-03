param(
    [Parameter(Mandatory)][string]$Server,
    [Parameter(Mandatory)][string]$Model,
    [string]$VisionProjector,
    [ValidateRange(1, 262144)][int]$Context = 32768,
    [ValidateRange(1, 2048)][int]$MicroBatch = 256,
    [ValidateSet('auto','off','on')][string]$Prefill = 'auto',
    [ValidateSet('auto','off','on')][string]$Decode = 'auto',
    [ValidateSet('auto','off','staged')][string]$Recurrent = 'auto',
    [ValidateSet('q4_0','q8_0','turbo3','f16')][string]$Cache = 'q4_0',
    [ValidateRange(0, 3)][int]$DraftTokens = 0,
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
if ($DraftTokens -gt 0) {
    $arguments += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$DraftTokens", '-ctkd', 'q4_0', '-ctvd', 'q4_0')
}

$environment = @{
    GGML_CUDA_PTQ1_PASCAL_MMQ = $Prefill
    GGML_CUDA_PTQ1_PASCAL_GEMV = $Decode
    GGML_CUDA_GDN_PASCAL = $Recurrent
}
$previous = @{}
foreach ($name in $environment.Keys) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    foreach ($name in $environment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $environment[$name], 'Process')
    }
    Write-Host "Prefill=$Prefill; Decode=$Decode; Recurrent=$Recurrent; Cache=$Cache; Draft=$DraftTokens; Context=$Context"
    & $serverPath @arguments
    if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE." }
} finally {
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
}
