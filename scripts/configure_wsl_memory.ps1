# Run on the Windows host, including via powershell.exe from WSL.
# This edits configuration only; it never stops WSL or touches datasets/runs.
[CmdletBinding()]
param(
    [ValidateRange(4, 64)][int]$MemoryGB = 12,
    [ValidateRange(0, 64)][int]$SwapGB = 8,
    [string]$ConfigPath = (Join-Path ([Environment]::GetFolderPath('UserProfile')) '.wslconfig')
)

$ErrorActionPreference = 'Stop'

function Set-WslIniValue {
    param([string]$Text, [string]$Section, [string]$Key, [string]$Value)
    $sectionPattern = '(?ims)(^[ \t]*\[' + [regex]::Escape($Section) + '\][ \t]*(?:[;#][^\r\n]*)?(?:\r?\n|\z))(?<body>.*?)(?=^[ \t]*\[|\z)'
    $sections = [regex]::Matches($Text, $sectionPattern)
    if ($sections.Count -gt 1) { throw "Duplicate [$Section] sections; review configuration manually." }
    if ($sections.Count -eq 0) {
        return $Text.TrimEnd() + "`r`n[$Section]`r`n$Key=$Value`r`n"
    }
    $sectionMatch = $sections[0]
    $body = $sectionMatch.Groups['body'].Value
    $keyPattern = '(?im)^[ \t]*' + [regex]::Escape($Key) + '[ \t]*=[^\r\n]*'
    if (([regex]::Matches($body, $keyPattern)).Count -gt 1) { throw "Duplicate $Key keys; review configuration manually." }
    if ([regex]::IsMatch($body, $keyPattern)) {
        $body = [regex]::Replace($body, $keyPattern, "$Key=$Value")
    } else {
        $body = $body.TrimEnd() + "`r`n$Key=$Value`r`n"
    }
    $replacement = $sectionMatch.Groups[1].Value.TrimEnd("`r", "`n") + "`r`n" + $body
    return $Text.Substring(0, $sectionMatch.Index) + $replacement + $Text.Substring($sectionMatch.Index + $sectionMatch.Length)
}

function Set-WslMemoryText {
    param([string]$Text, [int]$MemoryGB, [int]$SwapGB)
    $updated = Set-WslIniValue $Text 'wsl2' 'memory' "${MemoryGB}GB"
    $updated = Set-WslIniValue $updated 'wsl2' 'swap' "${SwapGB}GB"
    return Set-WslIniValue $updated 'experimental' 'autoMemoryReclaim' 'dropCache'
}

# Dot-sourcing exposes the pure merge functions for tests, without editing anything.
if ($MyInvocation.InvocationName -eq '.') { return }

$hostPhysicalGB = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
if ($hostPhysicalGB - $MemoryGB -lt 8) {
    throw 'This preset must leave at least 8 GB for the Windows host. Choose a smaller -MemoryGB.'
}
$targetPath = [IO.Path]::GetFullPath($ConfigPath)
$original = if (Test-Path -LiteralPath $targetPath) { [IO.File]::ReadAllText($targetPath) } else { '' }
$updated = Set-WslMemoryText $original $MemoryGB $SwapGB
if ($updated -ceq $original) {
    Write-Output "Already configured: $targetPath"
} else {
    if (Test-Path -LiteralPath $targetPath) {
        $backupPath = "$targetPath.bak.$(Get-Date -Format 'yyyyMMdd_HHmmss_fffffff')"
        Copy-Item -LiteralPath $targetPath -Destination $backupPath
        Write-Output "Backup: $backupPath"
    }
    $temporaryPath = "$targetPath.tmp.$([guid]::NewGuid().ToString('N'))"
    try {
        [IO.File]::WriteAllText($temporaryPath, $updated, [Text.UTF8Encoding]::new($false))
        Move-Item -LiteralPath $temporaryPath -Destination $targetPath -Force
    } finally {
        if (Test-Path -LiteralPath $temporaryPath) { Remove-Item -LiteralPath $temporaryPath }
    }
    Write-Output "Updated: $targetPath"
}
Write-Output $updated
Write-Output 'Save work and stop training/other WSL tasks, quit unused Docker Desktop, then run wsl.exe --shutdown and reopen Ubuntu.'
