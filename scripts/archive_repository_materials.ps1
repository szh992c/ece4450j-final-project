param(
    [Parameter(Mandatory = $true)][string]$WorkspacePath,
    [Parameter(Mandatory = $true)][string]$DestinationPath,
    [Parameter(Mandatory = $true)][string[]]$Sources,
    [Parameter(Mandatory = $true)][string]$Reason
)

$ErrorActionPreference = 'Stop'
$workspaceRoot = (Resolve-Path -LiteralPath $WorkspacePath).Path.TrimEnd('\', '/')
$temporaryRoot = [IO.Path]::GetFullPath((Join-Path $workspaceRoot 'tmp'))
$experimentRoot = [IO.Path]::GetFullPath((Join-Path $workspaceRoot 'outputs\experiments'))
$destinationRoot = [IO.Path]::GetFullPath($DestinationPath).TrimEnd('\', '/')

function Assert-WorkspacePath([string]$CheckedPath) {
    if (-not $CheckedPath.StartsWith($workspaceRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw ('Path escapes the resolved workspace: ' + $CheckedPath)
    }
    $ancestor = $CheckedPath
    while ($ancestor -ne $workspaceRoot) {
        if (Test-Path -LiteralPath $ancestor) {
            if ((Get-Item -LiteralPath $ancestor -Force).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
                throw ('Archive paths cannot traverse a reparse point: ' + $ancestor)
            }
        }
        $ancestor = Split-Path -Parent $ancestor
    }
}

Assert-WorkspacePath $destinationRoot
if (-not $destinationRoot.StartsWith($experimentRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Archive destination must remain inside outputs/experiments.'
}
$relativeDestination = $destinationRoot.Substring($experimentRoot.Length + 1)
if ($relativeDestination -notmatch '^[^\\]+\\history\\[^\\]+$' -or
    (Test-Path -LiteralPath $destinationRoot)) {
    throw 'Use a new direct history directory under outputs/experiments/<experiment>; existing archives are immutable.'
}

$moves = @()
$seen = @{}
foreach ($requested in $Sources) {
    $sourcePath = (Resolve-Path -LiteralPath (Join-Path $workspaceRoot $requested)).Path.TrimEnd('\', '/')
    Assert-WorkspacePath $sourcePath
    if (-not $sourcePath.StartsWith($temporaryRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'This helper only moves explicitly named temporary materials; formal experiment paths are excluded.'
    }
    $sourceItem = Get-Item -LiteralPath $sourcePath -Force
    $targetPath = [IO.Path]::GetFullPath((Join-Path $destinationRoot $sourceItem.Name))
    Assert-WorkspacePath $targetPath
    if ($seen.ContainsKey($sourceItem.Name)) { throw 'Archive sources have colliding names.' }
    foreach ($prior in $moves) {
        $priorPath = Join-Path $workspaceRoot $prior.Source
        if ($sourcePath.StartsWith($priorPath + '\', [StringComparison]::OrdinalIgnoreCase) -or
            $priorPath.StartsWith($sourcePath + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'An archive batch cannot contain overlapping source directories.'
        }
    }
    $seen[$sourceItem.Name] = $true
    if ($sourceItem.PSIsContainer) {
        $items = @(Get-ChildItem -LiteralPath $sourcePath -Recurse -Force)
        if (@($items | Where-Object { $_.Attributes.HasFlag([IO.FileAttributes]::ReparsePoint) }).Count) {
            throw 'Temporary materials contain a reparse point.'
        }
        $files = @($items | Where-Object { -not $_.PSIsContainer } | Sort-Object FullName)
    } else {
        $files = @($sourceItem)
    }
    $entries = @($files | ForEach-Object {
        [pscustomobject]@{
            Relative = $(if ($sourceItem.PSIsContainer) { $_.FullName.Substring($sourcePath.Length + 1) } else { '' })
            Bytes = $_.Length
            SHA256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    })
    $moves += [pscustomobject]@{
        Source = $sourcePath.Substring($workspaceRoot.Length + 1).Replace('\', '/')
        Destination = $targetPath.Substring($workspaceRoot.Length + 1).Replace('\', '/')
        Kind = $(if ($sourceItem.PSIsContainer) { 'directory' } else { 'file' })
        Files = $entries
        FileCount = $entries.Count
        Bytes = [long](($entries | Measure-Object -Property Bytes -Sum).Sum)
        Status = 'inventoried'
    }
}
if (-not $moves.Count) { throw 'Specify at least one temporary source.' }

New-Item -ItemType Directory -Path $destinationRoot | Out-Null
$receiptPath = Join-Path $destinationRoot 'movement-receipt.json'
$receipt = [ordered]@{
    Schema = 'repository-temporary-materials-native-move-v1'
    CreatedAt = (Get-Date).ToString('yyyy-MM-ddTHH:mm:sszzz')
    Workspace = $workspaceRoot
    Reason = $Reason
    Moves = $moves
    FileCount = [long](($moves | Measure-Object -Property FileCount -Sum).Sum)
    Bytes = [long](($moves | Measure-Object -Property Bytes -Sum).Sum)
    DeletedFiles = 0
    Status = 'inventoried'
}
$receipt | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $receiptPath -Encoding utf8
try {
    foreach ($move in $moves) {
        $sourcePath = [IO.Path]::GetFullPath((Join-Path $workspaceRoot $move.Source))
        $targetPath = [IO.Path]::GetFullPath((Join-Path $workspaceRoot $move.Destination))
        Assert-WorkspacePath $sourcePath
        Assert-WorkspacePath $targetPath
        Move-Item -LiteralPath $sourcePath -Destination $targetPath
        $after = @(if ($move.Kind -eq 'directory') {
            @(Get-ChildItem -LiteralPath $targetPath -Recurse -Force -File)
        } else { @(Get-Item -LiteralPath $targetPath -Force) })
        if (@($after).Count -ne $move.FileCount -or (Test-Path -LiteralPath $sourcePath)) {
            throw ('Archive count or original-source check failed: ' + $move.Source)
        }
        foreach ($entry in $move.Files) {
            $retainedPath = $(if ($move.Kind -eq 'directory') { Join-Path $targetPath $entry.Relative } else { $targetPath })
            Assert-WorkspacePath ([IO.Path]::GetFullPath($retainedPath))
            $retained = Get-Item -LiteralPath $retainedPath -Force
            if ($retained.Length -ne $entry.Bytes -or
                (Get-FileHash -LiteralPath $retainedPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.SHA256) {
                throw ('Archive byte verification failed: ' + $move.Source + '/' + $entry.Relative)
            }
        }
        $move.Status = 'verified'
        $receipt | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $receiptPath -Encoding utf8
    }
    $receipt.Status = 'verified'
    $receipt.VerifiedAt = (Get-Date).ToString('yyyy-MM-ddTHH:mm:sszzz')
} catch {
    $receipt.Status = 'failed'
    $receipt.Failure = $_.Exception.Message
    $receipt | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $receiptPath -Encoding utf8
    throw
}
$receipt | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $receiptPath -Encoding utf8
[pscustomobject]@{
    status = $receipt.Status
    sources = $moves.Count
    files = $receipt.FileCount
    bytes = $receipt.Bytes
    receipt = $receiptPath
} | ConvertTo-Json -Compress
