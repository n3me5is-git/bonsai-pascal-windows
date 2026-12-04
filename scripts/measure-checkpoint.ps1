param(
    [ValidateRange(1, 65535)][int]$Port = 8080,
    [ValidateRange(5, 120)][int]$RepeatsPerTurn = 40,
    [ValidateRange(16, 512)][int]$OutputTokens = 96
)

$ErrorActionPreference = 'Stop'
$url = "http://127.0.0.1:$Port"
$model = (Invoke-RestMethod "$url/v1/models" -TimeoutSec 30).data[0].id
$paragraph = "Inventory entry. The north annex contains sealed copper tubing, spare relays and the station weather archive. Each recorded item is checked against the manifest before departure."

function New-History([string]$name) {
    $messages = @()
    foreach ($turn in 1..4) {
        $site = if ($turn -eq 4) { $name } else { 'North' }
        $entry = "$site registry, turn $turn.`n" + ("$paragraph`n" * $RepeatsPerTurn)
        $messages += @{ role = 'user'; content = $entry }
        $messages += @{ role = 'assistant'; content = "I have read inventory turn $turn." }
    }
    $messages += @{ role = 'user'; content = 'Write a concise 35-word English answer describing what archive is stored in the annex and why the inventory is checked. Provide a complete answer.' }
    return $messages
}

function Measure-Chat([string]$label, [object[]]$messages) {
    $json = @{
        model = $model
        messages = $messages
        cache_prompt = $true
        reasoning_effort = 'none'
        max_tokens = $OutputTokens
        temperature = 0
        seed = 42
        stream = $false
    } | ConvertTo-Json -Depth 6 -Compress
    Write-Host "Running $label"
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $response = Invoke-RestMethod "$url/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $json -TimeoutSec 600
    $clock.Stop()
    $timings = $response.timings
    if ($null -eq $timings) {
        throw 'The server did not return completion timings.'
    }

    [pscustomobject]@{
        Case = $label
        SentPromptTokens = $response.usage.prompt_tokens
        CachedTokens = $timings.cache_n
        EvaluatedTokens = $timings.prompt_n
        PrefillMs = [Math]::Round($timings.prompt_ms, 1)
        GeneratedTokens = $timings.predicted_n
        DecodeTokensPerSecond = [Math]::Round($timings.predicted_per_second, 2)
        TotalMs = [Math]::Round($clock.Elapsed.TotalMilliseconds, 1)
        FinishReason = $response.choices[0].finish_reason
        OutputCharacters = ([string]$response.choices[0].message.content).Length
    }
}

# The edited prompt changes the start of user turn 4. Turn 5 stays
# identical so that turn 4 is an intermediate checkpoint boundary.
Measure-Chat 'seed history' @(New-History 'North')
Measure-Chat 'edit user turn 4' @(New-History 'South')
