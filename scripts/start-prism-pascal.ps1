param(
    [Parameter(Mandatory)][string]$Server,
    [Parameter(Mandatory)][string]$Model,
    [string]$VisionProjector,
    [switch]$VisionOnCpu,
    [switch]$VisionGpuOnDemand,
    [ValidateRange(0, 65536)][int]$VisionGpuReserveMiB = 512,
    [ValidateRange(1, 262144)][int]$Context = 8192,
    [ValidateRange(1, 2048)][int]$MicroBatch = 256,
    [switch]$Ptq1Mmq,
    [switch]$Ptq1Fusion2Col,
    [ValidateSet('off','16','32')][string]$GdnChunk = 'off',
    [ValidateSet('q4_0','q8_0','turbo3','f16')][string]$Cache = 'q4_0',
    [ValidateRange(0, 3)][int]$DraftTokens = 0,
    [string]$DraftModel,
    [ValidateRange(0, 262144)][int]$DraftWindow,
    [ValidateRange(0, 262144)][int]$DraftPrefillTail,
    [ValidateSet('default','kv-only','lean')][string]$MtpPrefill,
    [ValidateRange(-1, 65536)][int]$HostCacheMiB,
    [ValidateRange(0, 32)][int]$Checkpoints,
    [ValidateRange(0, 262144)][int]$CheckpointMinStep,
    [ValidateSet('auto','off','matvec-off','ptq1-off')][string]$CudaFusion,
    [ValidateSet('auto','off','decode','force')][string]$CudaGraphs = 'auto',
    [switch]$FastCopy,
    [switch]$DisableConcatTile,
    [ValidateRange(1, 65535)][int]$Port = 8080
)

$ErrorActionPreference = 'Stop'
if ($DraftTokens -eq 0 -and ($DraftModel -or $PSBoundParameters.ContainsKey('DraftWindow') -or $DraftPrefillTail -or $MtpPrefill)) {
    throw 'DraftModel, DraftWindow, DraftPrefillTail and MtpPrefill require DraftTokens greater than zero.'
}
if (($VisionOnCpu -or $VisionGpuOnDemand) -and !$VisionProjector) {
    throw 'VisionOnCpu and VisionGpuOnDemand require a VisionProjector.'
}
if ($PSBoundParameters.ContainsKey('VisionGpuReserveMiB') -and !$VisionGpuOnDemand) {
    throw 'VisionGpuReserveMiB requires VisionGpuOnDemand.'
}
$serverPath = (Resolve-Path -LiteralPath $Server).ProviderPath
$modelPath = (Resolve-Path -LiteralPath $Model).ProviderPath
$arguments = @(
    '-m', $modelPath, '-ngl', '99', '-c', "$Context", '-b', "$MicroBatch", '-ub', "$MicroBatch",
    '-fa', 'on', '-np', '1', '-ctk', $Cache, '-ctv', $Cache,
    '--jinja', '--host', '127.0.0.1', '--port', "$Port",
    '--cuda-pascal-gdn-chunk', $GdnChunk, '--cuda-pascal-graphs', $CudaGraphs,
    '--cuda-pascal-ptq1-mmq', $(if ($Ptq1Mmq) { 'on' } else { 'off' }),
    '--cuda-pascal-fast-copy', $(if ($FastCopy) { 'on' } else { 'off' }),
    '--cuda-pascal-concat-tile', $(if ($DisableConcatTile) { 'off' } else { 'on' })
)
if ($CudaFusion) {
    $arguments += @('--cuda-fusion', $CudaFusion)
}
if ($Ptq1Fusion2Col) {
    $arguments += @('--cuda-pascal-ptq1-fusion-2col', 'on')
}
if ($VisionProjector) {
    $arguments += @('--mmproj', (Resolve-Path -LiteralPath $VisionProjector).ProviderPath)
    if ($VisionOnCpu) {
        $arguments += '--no-mmproj-offload'
    }
    if ($VisionGpuOnDemand) {
        $arguments += @('--mmproj-gpu-on-demand', '--mmproj-gpu-reserve-mib', "$VisionGpuReserveMiB")
    }
}
if ($PSBoundParameters.ContainsKey('HostCacheMiB')) {
    $arguments += @('--cache-ram', "$HostCacheMiB")
}
if ($PSBoundParameters.ContainsKey('Checkpoints')) {
    $arguments += @('--ctx-checkpoints', "$Checkpoints")
}
if ($PSBoundParameters.ContainsKey('CheckpointMinStep')) {
    $arguments += @('--checkpoint-min-step', "$CheckpointMinStep")
}
if ($DraftTokens -gt 0) {
    $arguments += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$DraftTokens")
    if ($DraftModel) {
        $arguments += @('--model-draft', (Resolve-Path -LiteralPath $DraftModel).ProviderPath)
    }
    if ($PSBoundParameters.ContainsKey('DraftWindow')) {
        $arguments += @('--spec-draft-window', "$DraftWindow")
    }
    if ($PSBoundParameters.ContainsKey('DraftPrefillTail')) {
        $arguments += @('--spec-draft-prefill-tail', "$DraftPrefillTail")
    }
    if ($MtpPrefill) {
        $arguments += @('--mtp-prefill', $MtpPrefill)
    }
    if ($Cache -eq 'turbo3') {
        $arguments += @('-ctkd', 'q4_0', '-ctvd', 'q4_0')
    }
} else {
    $arguments += @('--spec-type', 'none')
}

& $serverPath @arguments
if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE." }
