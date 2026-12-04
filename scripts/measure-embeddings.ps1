param(
    [Parameter(Mandatory)][string]$Server,
    [string]$ModelDirectory = '.\Models\Embeddings',
    [ValidateSet('cpu','gpu')][string]$Device = 'cpu',
    [ValidateSet('all','gemma','qwen')][string]$Model = 'all',
    [ValidateSet(1,2,4,8)][int]$BatchSize = 4,
    [ValidateSet(1,2,4,8)][int]$ParallelSlots = 1,
    [ValidateRange(1,6)][int]$PassageCopies = 1,
    [ValidateRange(1,20)][int]$Repeats = 3,
    [string]$Label = '',
    [int]$Port = 18183
)

$ErrorActionPreference = 'Stop'
$Server = (Resolve-Path -LiteralPath $Server).Path
$ModelDirectory = (Resolve-Path -LiteralPath $ModelDirectory).Path
$url = "http://127.0.0.1:$Port"
$cases = ConvertFrom-Csv @'
id|title|passage|query
0|Rete delle sedi|Se la galleria privata cade, la filiale rimane operativa con le risorse interne. Il ripristino compete al presidio infrastrutture entro due ore.|Chi deve riattivare il collegamento cifrato di una filiale quando si interrompe?
1|Accesso dei fornitori|I consulenti usano un collegamento nominativo con secondo fattore e credenziali valide per trenta giorni. La segreteria approva le richieste.|Come possono entrare da remoto i tecnici esterni?
2|Rete ospiti|Il Wi-Fi degli ospiti usa un segmento separato e un portale di autenticazione con codice che scade dopo otto ore.|Quanto dura il codice per il wireless dei visitatori?
3|Cambio operatore|Per migrare verso una nuova linea dati occorrono un inventario delle prese, una verifica del cablaggio e il consenso scritto dell'amministratore.|
4|Rimborso ferroviario|Le ricevute per viaggi in treno devono essere registrate sul portale entro trenta giorni. I tragitti in prima classe richiedono approvazione preventiva.|Entro quando devo presentare le spese del biglietto ferroviario?
5|Indennita chilometrica|La trasferta con auto propria si contabilizza allegando origine, destinazione e distanza. L'indennita segue la tabella ACI vigente.|Quale tariffario si applica per il viaggio di lavoro con la propria macchina?
6|Pernottamenti|I soggiorni si prenotano tramite l'agenzia aziendale. Il massimale fuori stagione e di centoventi euro a notte, tasse incluse.|Qual e il tetto di spesa giornaliera per un albergo?
7|Annullamento trasferte|Le cancellazioni dei viaggi prenotati vanno comunicate appena possibile al responsabile e all'agenzia. Eventuali penali vengono esaminate a parte.|
8|Archiviazione delle fatture|La documentazione contabile firmata si conserva nel fascicolo fiscale per dieci anni. I duplicati di consultazione sono eliminabili.|Per quanti anni si tengono i documenti originali della contabilita?
9|Registrazioni audio|Gli audio delle riunioni vengono cancellati automaticamente dopo quindici giorni. Il verbale approvato rimane nel fascicolo del progetto.|Per quanto tempo posso riascoltare l'audio di un meeting?
10|Ripristino dei fascicoli|Le cartelle condivise vengono salvate ogni notte. Per recuperare una versione precedente bisogna indicare percorso e data nel ticket al supporto.|Come recupero una versione meno recente di un documento condiviso?
11|Conservazione dei contratti|I contratti chiusi vanno copiati nell'archivio legale. Il titolare del procedimento controlla gli allegati e firma il passaggio.|
12|Macchina guasta|Se una valvola fa fuoriuscire fluido, premere l'arresto di emergenza e isolare l'area. Solo la squadra manutenzione puo riavviare la macchina.|Chi puo rimettere in funzione il macchinario dopo la perdita?
13|Guanti da laboratorio|Durante la manipolazione dei solventi gli operatori indossano guanti certificati in nitrile. I guanti lacerati si sostituiscono subito.|Che protezione serve per le mani quando si usano sostanze solventi?
14|Manutenzione ordinaria|Le pompe vengono controllate il primo martedi del mese. Lubrificazione e lettura dei manometri sono registrate nel quaderno di reparto.|
15|Controllo di accesso|Le chiavi della sala strumenti sono affidate al capoturno. I duplicati rimangono in una cassaforte numerata.|Chi custodisce le chiavi del locale con le apparecchiature?
'@ -Delimiter '|'

$paragraph = 'Il fascicolo contiene una scheda con la versione del documento, il nominativo del referente e le annotazioni della revisione interna. La squadra verifica i dati prima del passaggio al reparto interessato e registra le variazioni nel registro di servizio. Una copia della scheda e disponibile per la consultazione.'
$padding = (@($paragraph) * $PassageCopies) -join ' '
$corpus = @(foreach ($case in $cases) { "$($case.passage) $padding" })
$tests = @(
    @{id='gemma'; file='embeddinggemma-2-Q8_0.gguf'; alias='EmbeddingGemma2'; dims=768},
    @{id='qwen'; file='Qwen3-Embedding-0.6B-Q8_0.gguf'; alias='Qwen3-Embedding-0.6B'; dims=1024}
) | Where-Object { $Model -eq 'all' -or $_.id -eq $Model }

function Request-Embedding($inputTexts, $alias) {
    $body = @{model=$alias; input=@($inputTexts); encoding_format='float'} | ConvertTo-Json -Compress -Depth 4
    Invoke-RestMethod "$url/v1/embeddings" -Method Post -ContentType 'application/json; charset=utf-8' -Body $body -TimeoutSec 90
}

function Percentile($numbers, $fraction) {
    $sorted = @($numbers | Sort-Object)
    [Math]::Round($sorted[[Math]::Max(0,[Math]::Ceiling($fraction * $sorted.Count) - 1)], 1)
}

foreach ($test in $tests) {
    $weights = Join-Path $ModelDirectory $test.file
    if (!(Test-Path -LiteralPath $weights)) { throw "Weights missing: $weights" }
    try { $null = Invoke-RestMethod "$url/health" -TimeoutSec 2; $busy = $true } catch { $busy = $false }
    if ($busy) { throw "Port $Port is already in use" }

    $stem = Join-Path $ModelDirectory ('bench-'+$test.id+'-'+$Device+$Label)
    $gpuLayers = 0
    if ($Device -eq 'gpu') { $gpuLayers = 99 }
    $context = [Math]::Max(2048,1024*$ParallelSlots)
    $batchTokens = [Math]::Max(1024,512*$ParallelSlots)
    $arguments = '--host 127.0.0.1 --port {0} -m "{1}" --alias {2} --no-warmup --embeddings -ngl {3} -t 6 -tb 6 -c {4} -b {5} -ub {5} -np {6}' -f $Port, $weights, $test.alias, $gpuLayers, $context, $batchTokens, $ParallelSlots
    if ($Device -eq 'cpu') { $arguments += ' --device none' }
    Write-Host ('Loading ' + $test.alias + ' on ' + $Device)
    $process = Start-Process -FilePath $Server -ArgumentList $arguments -WindowStyle Hidden -RedirectStandardOutput ($stem+'.out') -RedirectStandardError ($stem+'.err') -PassThru
    try {
        $ready = $false
        for ($i=0; $i -lt 120 -and !$ready; $i++) {
            if ($process.HasExited) { throw "Server exited, see $stem.err" }
            try { $ready = (Invoke-RestMethod "$url/health" -TimeoutSec 2).status -eq 'ok' } catch { Start-Sleep -Milliseconds 500 }
        }
        if (!$ready) { throw "Server health timed out, see $stem.err" }
        $formatted = @(for ($i=0; $i -lt $cases.Count; $i++) {
            if ($test.id -eq 'gemma') { 'title: '+$cases[$i].title+' | text: '+$corpus[$i] } else { $cases[$i].title+': '+$corpus[$i] }
        })
        $null = Request-Embedding @($formatted[0]) $test.alias
        $vectors = [Collections.Generic.List[double[]]]::new()
        $times = [Collections.Generic.List[double]]::new()
        $tokens = 0
        for ($repeat=0; $repeat -lt $Repeats; $repeat++) {
            for ($offset=0; $offset -lt $formatted.Count; $offset+=$BatchSize) {
                $chunk = @($formatted[$offset..($offset+$BatchSize-1)] | ForEach-Object { $_ + " Revisione $repeat." })
                $watch = [Diagnostics.Stopwatch]::StartNew()
                $result = Request-Embedding $chunk $test.alias
                $watch.Stop()
                $times.Add($watch.Elapsed.TotalMilliseconds)
                $tokens += $result.usage.prompt_tokens
                if ($result.data.Count -ne $BatchSize -or $result.data[0].embedding.Count -ne $test.dims) { throw 'Unexpected embedding shape' }
                if ($repeat -eq 0) {
                    foreach ($row in ($result.data | Sort-Object index)) { $vectors.Add([double[]]$row.embedding) }
                }
            }
        }
        $queryMs = [Collections.Generic.List[double]]::new()
        $at1 = 0
        $at3 = 0
        foreach ($case in ($cases | Where-Object query)) {
            if ($test.id -eq 'gemma') { $query='task: search result | query: '+$case.query }
            else { $query="Instruct: Given a user question, retrieve relevant passages that answer the question`nQuery: "+$case.query }
            $watch = [Diagnostics.Stopwatch]::StartNew()
            $answer = Request-Embedding @($query) $test.alias
            $watch.Stop()
            $queryMs.Add($watch.Elapsed.TotalMilliseconds)
            $q = [double[]]$answer.data[0].embedding
            $scores = @(for ($i=0; $i -lt $vectors.Count; $i++) {
                $v = $vectors[$i]
                $score = 0.0
                for ($d=0; $d -lt $q.Count; $d++) { $score += $q[$d] * $v[$d] }
                [pscustomobject]@{id=$i; score=$score}
            }) | Sort-Object score -Descending
            if ($scores[0].id -eq [int]$case.id) { $at1++ }
            if ($scores[0..2].id -contains [int]$case.id) { $at3++ }
        }
        $process.Refresh()
        $seconds = ($times | Measure-Object -Sum).Sum / 1000
        [pscustomobject]@{
            Model=$test.alias; Device=$Device; Threads=6; Dimensions=$test.dims
            BatchSize=$BatchSize; ParallelSlots=$ParallelSlots; PassageCopies=$PassageCopies
            Documents=$formatted.Count*$Repeats; PromptTokens=$tokens
            DocumentsPerSecond=[Math]::Round(($formatted.Count*$Repeats)/$seconds, 2)
            InputTokensPerSecond=[Math]::Round($tokens/$seconds, 1)
            QueryCount=$queryMs.Count; P50QueryMs=(Percentile $queryMs 0.5); P95QueryMs=(Percentile $queryMs 0.95)
            Top1=$at1; Top3=$at3
            PeakWorkingSetMiB=[Math]::Round($process.PeakWorkingSet64/1MB, 0)
        } | ConvertTo-Json -Compress | Tee-Object -FilePath ($stem+'.json')
    } finally {
        if (!$process.HasExited) { Stop-Process -Id $process.Id }
    }
}
