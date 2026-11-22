param(
    [Parameter(Mandatory = $true)][string]$SourcePath,
    [Parameter(Mandatory = $true)][string]$WorkspacePath,
    [Parameter(Mandatory = $true)][string]$Reason,
    [switch]$AllowCompleted
)

$ErrorActionPreference = 'Stop'
$workspaceRoot = (Resolve-Path -LiteralPath $WorkspacePath).Path.TrimEnd('\', '/')
$roundRoot = Join-Path $workspaceRoot 'outputs\experiments\round14'
$resolvedRound = (Resolve-Path -LiteralPath $roundRoot).Path.TrimEnd('\', '/')
$resolvedSource = (Resolve-Path -LiteralPath $SourcePath).Path.TrimEnd('\', '/')
if ((Get-Item -LiteralPath $resolvedRound).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint) -or
    -not $resolvedRound.StartsWith($workspaceRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Round14 root must be a real directory inside the resolved workspace.'
}
$historyRoot = Join-Path $resolvedRound 'history'
if (-not (Test-Path -LiteralPath $historyRoot)) {
    New-Item -ItemType Directory -Path $historyRoot | Out-Null
}
$resolvedHistory = (Resolve-Path -LiteralPath $historyRoot).Path.TrimEnd('\', '/')
$identifier = (Get-Date -Format 'yyyyMMdd-HHmmss-fff') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
$destinationPath = [IO.Path]::GetFullPath((Join-Path $resolvedHistory ($identifier + '-' + (Split-Path -Leaf $resolvedSource))))
if (-not $resolvedSource.StartsWith($resolvedRound + '\', [StringComparison]::OrdinalIgnoreCase) -or
    $resolvedSource.StartsWith($resolvedHistory + '\', [StringComparison]::OrdinalIgnoreCase) -or
    -not $destinationPath.StartsWith($resolvedHistory + '\', [StringComparison]::OrdinalIgnoreCase) -or
    -not $resolvedRound.StartsWith($workspaceRoot + '\', [StringComparison]::OrdinalIgnoreCase) -or
    (Get-Item -LiteralPath $resolvedSource).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint) -or
    (Get-Item -LiteralPath $resolvedHistory).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
    throw 'Archive source/destination must be real directories inside the checked round14 workspace.'
}
foreach ($checkedPath in @($resolvedSource, $resolvedHistory)) {
    $ancestorPath = $checkedPath
    while ($ancestorPath.StartsWith($workspaceRoot, [StringComparison]::OrdinalIgnoreCase)) {
        if ((Get-Item -LiteralPath $ancestorPath).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
            throw 'Archive paths cannot traverse a reparse-point ancestor.'
        }
        if ($ancestorPath -eq $workspaceRoot) { break }
        $ancestorPath = Split-Path -Parent $ancestorPath
    }
}
if (Test-Path -LiteralPath $destinationPath) { throw 'Archive destination already exists.' }
if (-not $AllowCompleted -and (Test-Path -LiteralPath (Join-Path $resolvedSource 'summary.json'))) {
    throw 'Completed evidence requires an explicit completed-history move.'
}
foreach ($nestedDirectory in @(Get-ChildItem -LiteralPath $resolvedSource -Directory -Recurse -Force)) {
    if ($nestedDirectory.Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
        throw 'Archive contains a reparse-point directory.'
    }
}
$before = @(Get-ChildItem -LiteralPath $resolvedSource -File -Recurse -Force | ForEach-Object {
    if ($_.Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) { throw 'Archive contains a reparse-point file.' }
    [pscustomobject]@{
        Relative = $_.FullName.Substring($resolvedSource.Length + 1)
        Bytes = $_.Length
        SHA256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
})
$receiptsPath = Join-Path $resolvedHistory 'movement-receipts'
New-Item -ItemType Directory -Path $receiptsPath -Force | Out-Null
$receiptPath = Join-Path $receiptsPath ($identifier + '.json')
$receipt = [ordered]@{
    Schema = 'round14-byte-verified-move-v1'
    CreatedAt = (Get-Date).ToString('yyyy-MM-ddTHH:mm:sszzz')
    Source = $resolvedSource
    Destination = $destinationPath
    Reason = $Reason
    Files = $before
    FileCount = $before.Count
    Bytes = [long](($before | Measure-Object -Property Bytes -Sum).Sum)
    Status = 'inventoried'
}
$receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
Move-Item -LiteralPath $resolvedSource -Destination $destinationPath
$afterFiles = @(Get-ChildItem -LiteralPath $destinationPath -File -Recurse -Force)
try {
    if ($afterFiles.Count -ne $before.Count) { throw 'Archive file count changed.' }
    foreach ($entry in $before) {
        $targetPath = Join-Path $destinationPath $entry.Relative
        $target = Get-Item -LiteralPath $targetPath
        if ($target.Length -ne $entry.Bytes -or
            (Get-FileHash -LiteralPath $targetPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.SHA256) {
            throw ('Archive byte verification failed: ' + $entry.Relative)
        }
    }
    if (Test-Path -LiteralPath $resolvedSource) { throw 'Original archive source still exists.' }
    $receipt.Status = 'verified'
    $receipt.VerifiedAt = (Get-Date).ToString('yyyy-MM-ddTHH:mm:sszzz')
} catch {
    $receipt.Status = 'failed'
    $receipt.Failure = $_.Exception.Message
    $receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
    throw
}
$receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
[pscustomobject]@{ source = $resolvedSource; destination = $destinationPath; receipt = $receiptPath;
    files = $before.Count; bytes = $receipt.Bytes; status = $receipt.Status } | ConvertTo-Json -Compress
