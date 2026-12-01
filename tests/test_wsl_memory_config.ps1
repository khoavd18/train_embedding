$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '../scripts/configure_wsl_memory.ps1')

$fixtures = @(
    '',
    "[wsl2]`nmemory=20GB`nprocessors=8`nnetworkingMode=mirrored`n[experimental]`nsparseVhd=true`n",
    '[wsl2]',
    "[WSL2]`r`nMemory = 20GB # old`r`n[Other]`r`nx=7`r`n",
    "# keep comment`n[wsl2]`nswap=0`n[experimental]`nautoMemoryReclaim=gradual`n"
)
foreach ($fixture in $fixtures) {
    $updated = Set-WslMemoryText $fixture 12 8
    foreach ($setting in @('memory=12GB', 'swap=8GB', 'autoMemoryReclaim=dropCache')) {
        if (([regex]::Matches($updated, '(?im)^' + [regex]::Escape($setting) + '\r?$')).Count -ne 1) {
            throw "Incorrect setting: $setting"
        }
    }
    foreach ($setting in @('processors=8', 'networkingMode=mirrored', 'sparseVhd=true', 'x=7', '# keep comment')) {
        if ($fixture.Contains($setting) -and -not $updated.Contains($setting)) { throw "Lost unrelated setting: $setting" }
    }
    if ($updated -cne (Set-WslMemoryText $updated 12 8)) { throw 'Merge is not idempotent.' }
}
foreach ($fixture in @("[wsl2]`nmemory=20GB`n[wsl2]`nswap=8GB", "[wsl2]`nmemory=20GB`nmemory=16GB")) {
    $rejected = $false
    try { Set-WslMemoryText $fixture 12 8 | Out-Null } catch { $rejected = $true }
    if (-not $rejected) { throw 'Ambiguous duplicate configuration must be rejected.' }
}
Write-Output 'PASS: five merge fixtures and two duplicate guards; no WSL settings changed.'
