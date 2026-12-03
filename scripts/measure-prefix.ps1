param(
    [ValidateRange(1, 65535)][int]$Port = 8080,
    [ValidateRange(128, 30000)][int]$PromptTokens = 4096,
    [ValidateRange(1, 512)][int]$OutputTokens = 16,
    [ValidateRange(1, 120)][int]$TimeoutMinutes = 30
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Net.Http
$client = [System.Net.Http.HttpClient]::new()
$client.BaseAddress = [Uri]"http://127.0.0.1:$Port/"
$client.Timeout = [TimeSpan]::FromMinutes($TimeoutMinutes)

function New-JsonBody($value) {
    $json = ConvertTo-Json -InputObject $value -Depth 4 -Compress
    [System.Net.Http.StringContent]::new($json, [Text.Encoding]::UTF8, 'application/json')
}

function Get-TokenIds([string]$text, [bool]$special) {
    $body = New-JsonBody @{ content = $text; add_special = $special }
    try {
        $response = $client.PostAsync('tokenize', $body).GetAwaiter().GetResult()
        try {
            [void]$response.EnsureSuccessStatusCode()
            $json = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
            return (ConvertFrom-Json $json).tokens
        } finally { $response.Dispose() }
    } finally { $body.Dispose() }
}

function Measure-Completion([string]$label, [int[]]$tokens, [bool]$cache, [int]$outputCount) {
    $body = New-JsonBody @{
        prompt = @($tokens)
        stream = $true
        cache_prompt = $cache
        n_predict = $outputCount
        temperature = 0
        seed = 42
    }
    $request = [System.Net.Http.HttpRequestMessage]::new([System.Net.Http.HttpMethod]::Post, 'completion')
    $request.Content = $body
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $first = $null
    $timings = $null
    $text = [Text.StringBuilder]::new()
    $response = $null
    $reader = $null
    try {
        $response = $client.SendAsync($request, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
        [void]$response.EnsureSuccessStatusCode()
        $reader = [IO.StreamReader]::new($response.Content.ReadAsStreamAsync().GetAwaiter().GetResult())
        while ($null -ne ($line = $reader.ReadLine())) {
            if (!$line.StartsWith('data:')) { continue }
            $data = $line.Substring(5).Trim()
            if ($data -eq '[DONE]') { break }
            $event = ConvertFrom-Json $data
            if ($event.error) { throw ($event.error | ConvertTo-Json -Compress) }
            if ($event.content) {
                if ($null -eq $first) { $first = $watch.Elapsed.TotalMilliseconds }
                [void]$text.Append($event.content)
            }
            if ($event.timings) { $timings = $event.timings }
            if ($event.stop) { break }
        }
        if ($null -eq $timings) { throw 'Server did not return completion timings.' }
        $digest = [Security.Cryptography.SHA256]::Create()
        try {
            $hash = [BitConverter]::ToString($digest.ComputeHash([Text.Encoding]::UTF8.GetBytes($text.ToString()))).Replace('-', '').ToLowerInvariant()
        } finally { $digest.Dispose() }
        [pscustomobject]@{
            Case = $label
            SentTokens = $tokens.Count
            CacheTokens = $timings.cache_n
            PromptTokens = $timings.prompt_n
            PromptMs = $timings.prompt_ms
            TTFTms = if ($null -ne $first) { [Math]::Round($first, 1) } else { $null }
            DecodeTokensPerSecond = $timings.predicted_per_second
            TotalMs = [Math]::Round($watch.Elapsed.TotalMilliseconds, 1)
            OutputSHA256 = $hash
        }
    } finally {
        if ($reader) { $reader.Dispose() }
        if ($response) { $response.Dispose() }
        $request.Dispose()
    }
}

try {
    # Stable synthetic input exercises cache and replay; there is no user data.
    $paragraph = "Inventory log. The north annex contains sealed copper tubing, spare relays and the station weather archive. Each recorded item is checked against the manifest before departure.`n"
    $allTokens = @(Get-TokenIds -text ($paragraph * ([int][Math]::Ceiling($PromptTokens / 12.0))) -special $true)
    if ($allTokens.Count -lt $PromptTokens) { throw 'Tokenizer produced fewer tokens than requested.' }
    $prefix = $allTokens[0..($PromptTokens - 1)]
    $suffix = @(Get-TokenIds -text "`nQuestion: What archive was in the north annex?`nAnswer:" -special $false)
    $full = $prefix + $suffix

    [void](Measure-Completion 'warm-up' $suffix $false 1)
    Measure-Completion 'seed prefix' $prefix $true 1
    Measure-Completion 'warm suffix' $full $true $OutputTokens
    Measure-Completion 'cold suffix' $full $false $OutputTokens
} finally {
    $client.Dispose()
}
