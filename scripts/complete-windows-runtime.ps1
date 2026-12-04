param(
    [Parameter(Mandatory)][string]$Bundle,
    [string]$RuntimeOnly
)

$ErrorActionPreference = 'Stop'
$bundlePath = (Resolve-Path -LiteralPath $Bundle).ProviderPath
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if ($LASTEXITCODE -ne 0 -or -not $vs) { throw 'Visual Studio C++ tools were not found.' }

$redist = Get-ChildItem -LiteralPath (Join-Path $vs 'VC\Redist\MSVC') -Directory |
    Where-Object { $_.Name -match '^\d+\.\d+\.\d+(\.\d+)?$' -and
        (Test-Path -LiteralPath (Join-Path $_.FullName 'x64\Microsoft.VC143.CRT')) -and
        (Test-Path -LiteralPath (Join-Path $_.FullName 'x64\Microsoft.VC143.OpenMP')) } |
    Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
if (-not $redist) { throw 'Visual C++ x64 CRT and OpenMP redistributables were not found.' }

$dumpbin = Get-ChildItem -LiteralPath (Join-Path $vs 'VC\Tools\MSVC') -Directory |
    Where-Object { $_.Name -match '^\d+\.\d+\.\d+(\.\d+)?$' } |
    Sort-Object { [version]$_.Name } -Descending |
    ForEach-Object { Join-Path $_.FullName 'bin\Hostx64\x64\dumpbin.exe' } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $dumpbin) { throw 'dumpbin.exe was not found.' }

$sslBin = Join-Path $env:ProgramFiles 'OpenSSL\bin'
$runtimeFiles = @(
    (Join-Path $redist.FullName 'x64\Microsoft.VC143.CRT\msvcp140.dll')
    (Join-Path $redist.FullName 'x64\Microsoft.VC143.CRT\vcruntime140.dll')
    (Join-Path $redist.FullName 'x64\Microsoft.VC143.CRT\vcruntime140_1.dll')
    (Join-Path $redist.FullName 'x64\Microsoft.VC143.OpenMP\vcomp140.dll')
    (Join-Path $sslBin 'libcrypto-3-x64.dll')
    (Join-Path $sslBin 'libssl-3-x64.dll')
)
Copy-Item -LiteralPath $runtimeFiles -Destination $bundlePath

$sslExe = Join-Path $sslBin 'openssl.exe'
$sslVersion = & $sslExe version
if ($LASTEXITCODE -ne 0 -or $sslVersion -notmatch '^OpenSSL (?<version>\d+\.\d+\.\d+) ') {
    throw "Could not identify the packaged OpenSSL version: $sslVersion"
}
$sslLicense = Join-Path $bundlePath 'LICENSE-OpenSSL.txt'
Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/openssl/openssl/openssl-$($Matches.version)/LICENSE.txt" -OutFile $sslLicense
$runtimeInfo = Join-Path $bundlePath 'WINDOWS-RUNTIMES.txt'
@(
    "OpenSSL: $sslVersion"
    "Visual C++ x64 redistributable: $($redist.Name)"
    'Sources: GitHub Actions Windows runner software.'
    'CUDA driver: supplied by the installed NVIDIA display driver.'
) | Set-Content -LiteralPath $runtimeInfo -Encoding Ascii

$missing = [System.Collections.Generic.List[string]]::new()
foreach ($pe in (Get-ChildItem -LiteralPath $bundlePath -File | Where-Object Extension -in '.dll','.exe')) {
    $dependencies = & $dumpbin /NOLOGO /DEPENDENTS $pe.FullName
    if ($LASTEXITCODE -ne 0) { throw "Cannot inspect $($pe.Name)." }
    foreach ($line in $dependencies) {
        if ($line -notmatch '^\s+([A-Za-z0-9._-]+\.dll)\s*$') { continue }
        $dll = $Matches[1]
        if (Test-Path -LiteralPath (Join-Path $bundlePath $dll) -PathType Leaf) { continue }
        if ($dll -eq 'nvcuda.dll' -or $dll -match '^(api-ms-win-|ext-ms-win-)') { continue }
        # The runner has extra runtimes in System32. These dependencies must
        # resolve inside the package even when the runner can load them globally.
        $external = $dll -match '^(msvcp\d|vcruntime\d|vcomp\d|libomp|libssl|libcrypto|cudart|cublas|nvrtc|nvjitlink)'
        if ($external -or -not (Test-Path -LiteralPath (Join-Path "$env:SystemRoot\System32" $dll) -PathType Leaf)) {
            $missing.Add("$($pe.Name) -> $dll")
        }
    }
}
if ($missing.Count) { throw "Unbundled dependencies: $($missing -join ', ')" }
Write-Host 'Verified executable and DLL dependencies. nvcuda.dll is supplied by the NVIDIA driver.'

if ($RuntimeOnly) {
    $patch = New-Item -ItemType Directory -Path $RuntimeOnly -Force
    Copy-Item -LiteralPath ($runtimeFiles + $sslLicense + $runtimeInfo) -Destination $patch.FullName
}
