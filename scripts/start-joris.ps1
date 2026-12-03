param(
    [Parameter(Mandatory)][string]$Server,
    [Parameter(Mandatory)][string]$Model,
    [string]$VisionProjector,
    [ValidateRange(1, 262144)][int]$Context = 32768,
    [ValidateRange(1, 2048)][int]$MicroBatch = 256,
    [ValidateSet('auto','off','on')][string]$Prefill = 'auto',
    [ValidateSet('auto','off','on')][string]$Decode = 'auto',
    [switch]$DecodeMulti,
    [ValidateSet('auto','off','staged')][string]$Recurrent = 'auto',
    [ValidateSet('auto','off','16','32')][string]$GdnChunk = 'auto',
    [ValidateSet('q4_0','q8_0','turbo3','f16')][string]$Cache = 'q4_0',
    [ValidateRange(0, 3)][int]$DraftTokens = 0,
    [ValidateRange(-1, 65536)][int]$HostCacheMiB,
    [ValidateRange(-1, 65536)][int]$CheckpointMaxMiB,
    [ValidatePattern('\A\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*\z')][string]$Q8Layers,
    [switch]$FastCopy,
    [switch]$DisableConcatTile,
    [switch]$AllowExperimentalCombination,
    [ValidateRange(1, 65535)][int]$Port = 8080
)

$ErrorActionPreference = 'Stop'
if ($Cache -eq 'turbo3' -and $DraftTokens -gt 0 -and -not $AllowExperimentalCombination) {
    throw 'Turbo3 with MTP is unverified in this build. Test them separately, or opt in with -AllowExperimentalCombination.'
}
if ($Decode -eq 'off' -and $DecodeMulti) {
    throw '-DecodeMulti requires the Pascal decode path. Remove -DecodeMulti or enable -Decode.'
}
if ($Recurrent -eq 'off' -and $GdnChunk -in '16','32') {
    throw 'A fixed -GdnChunk requires the Pascal recurrent path. Remove -GdnChunk or enable -Recurrent.'
}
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
if ($PSBoundParameters.ContainsKey('CheckpointMaxMiB')) {
    $arguments += @('--checkpoint-max-mib', "$CheckpointMaxMiB")
}
if ($Q8Layers) {
    $arguments += @('--kv-q8-layers', $Q8Layers)
}
if ($DraftTokens -gt 0) {
    $arguments += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$DraftTokens", '-ctkd', 'q4_0', '-ctvd', 'q4_0')
}

$environment = @{
    GGML_CUDA_PTQ1_PASCAL_MMQ = $Prefill
    GGML_CUDA_PTQ1_PASCAL_GEMV = $Decode
    GGML_CUDA_PTQ1_PASCAL_MULTI = $(if ($DecodeMulti) { 'on' } else { 'off' })
    GGML_CUDA_GDN_PASCAL = $Recurrent
    GGML_CUDA_GDN_PASCAL_CHUNK = $GdnChunk
    GGML_CUDA_PASCAL_FAST_CPY = [string][int]$FastCopy.IsPresent
    GGML_CUDA_PASCAL_CONCAT_TILE = [string][int](-not $DisableConcatTile.IsPresent)
}
$previous = @{}
foreach ($name in $environment.Keys) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    foreach ($name in $environment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $environment[$name], 'Process')
    }
    Write-Host "Prefill=$Prefill; Decode=$Decode; DecodeMulti=$DecodeMulti; Recurrent=$Recurrent; GdnChunk=$GdnChunk; Cache=$Cache; Draft=$DraftTokens; Context=$Context; FastCopy=$FastCopy; ConcatTile=$(-not $DisableConcatTile.IsPresent)"
    & $serverPath @arguments
    if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE." }
} finally {
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
}
)][string]$Q8Layers,
    [switch]$FastCopy,
    [switch]$DisableConcatTile,
    [switch]$AllowExperimentalCombination,
    [ValidateRange(1, 65535)][int]$Port = 8080
)

$ErrorActionPreference = 'Stop'
if ($Cache -eq 'turbo3' -and $DraftTokens -gt 0 -and -not $AllowExperimentalCombination) {
    throw 'Turbo3 with MTP is unverified in this build. Test them separately, or opt in with -AllowExperimentalCombination.'
}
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
    GGML_CUDA_PASCAL_FAST_CPY = [string][int]$FastCopy.IsPresent
    GGML_CUDA_PASCAL_CONCAT_TILE = [string][int](-not $DisableConcatTile.IsPresent)
}
$previous = @{}
foreach ($name in $environment.Keys) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    foreach ($name in $environment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $environment[$name], 'Process')
    }
    Write-Host "Prefill=$Prefill; Decode=$Decode; Recurrent=$Recurrent; Cache=$Cache; Draft=$DraftTokens; Context=$Context; FastCopy=$FastCopy; ConcatTile=$(-not $DisableConcatTile.IsPresent)"
    & $serverPath @arguments
    if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE." }
} finally {
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
}
