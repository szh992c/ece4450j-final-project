param(
    [Parameter(Mandatory = $true)][string]$Plan,
    [Parameter(Mandatory = $true)][string]$ExpectedSHA256
)
$ErrorActionPreference = 'Stop'
$planPathTask = (Resolve-Path -LiteralPath $Plan).Path
if ((Get-FileHash -LiteralPath $planPathTask -Algorithm SHA256).Hash -ne $ExpectedSHA256) {
    throw 'The reviewed migration plan checksum changed.'
}
$manifestTask = Get-Content -Encoding UTF8 -LiteralPath $planPathTask -Raw | ConvertFrom-Json
$workspaceTask = [IO.Path]::GetFullPath($manifestTask.root).TrimEnd('\')
$prefixTask = $workspaceTask + '\'
function Get-BoundedTaskPath([string]$relativeTask) {
    if ([IO.Path]::IsPathRooted($relativeTask) -or ($relativeTask -split '[/\\]' -contains '..')) {
        throw "An absolute/traversing entity path is forbidden: $relativeTask"
    }
    $absoluteTask = [IO.Path]::GetFullPath((Join-Path $workspaceTask $relativeTask))
    if (-not $absoluteTask.StartsWith($prefixTask, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Migration target escapes the checked workspace: $absoluteTask"
    }
    $parentTask = Split-Path -Parent $absoluteTask
    while ($parentTask.StartsWith($workspaceTask, [StringComparison]::OrdinalIgnoreCase)) {
        if ((Test-Path -LiteralPath $parentTask) -and
            ((Get-Item -LiteralPath $parentTask).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Migration ancestor is a reparse point: $parentTask"
        }
        if ($parentTask -eq $workspaceTask) { break }
        $parentTask = Split-Path -Parent $parentTask
    }
    return $absoluteTask
}
function Test-EntityTask([string]$pathTask, $moveTask) {
    $foundTask = if ($moveTask.kind -eq 'directory') {
        @(Get-ChildItem -LiteralPath $pathTask -File -Force -Recurse)
    } else { @(Get-Item -LiteralPath $pathTask) }
    if ($foundTask.Count -ne $moveTask.file_count) { throw "File count changed: $pathTask" }
    foreach ($fileTask in $moveTask.files) {
        $candidateTask = if ($fileTask.relative) { Join-Path $pathTask $fileTask.relative } else { $pathTask }
        if (-not (Test-Path -LiteralPath $candidateTask -PathType Leaf) -or
            (Get-Item -LiteralPath $candidateTask).Length -ne $fileTask.bytes -or
            (Get-FileHash -LiteralPath $candidateTask -Algorithm SHA256).Hash -ne $fileTask.sha256) {
            throw "Entity bytes changed: $candidateTask"
        }
    }
}
$targetsTask = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$checkedTask = @()
foreach ($moveTask in $manifestTask.moves) {
    $sourceTask = Get-BoundedTaskPath $moveTask.source
    $destinationTask = Get-BoundedTaskPath $moveTask.destination
    if (-not (Test-Path -LiteralPath $sourceTask) -or
        ((Get-Item -LiteralPath $sourceTask).Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        (Test-Path -LiteralPath $destinationTask) -or -not $targetsTask.Add($destinationTask)) {
        throw "Source/target conflict: $sourceTask -> $destinationTask"
    }
    foreach ($priorTask in $checkedTask) {
        if ($sourceTask.StartsWith($priorTask.source + '\', [StringComparison]::OrdinalIgnoreCase) -or
            $priorTask.source.StartsWith($sourceTask + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'A parent and child would be moved twice.'
        }
    }
    Test-EntityTask $sourceTask $moveTask
    $checkedTask += [PSCustomObject]@{ source = $sourceTask; destination = $destinationTask; entry = $moveTask }
}
$receiptPathTask = Join-Path (Split-Path -Parent $planPathTask) 'native-move-receipt.json'
if (Test-Path -LiteralPath $receiptPathTask) { throw 'A migration receipt already exists; no replay or overwrite.' }
$receiptsTask = @()
foreach ($entityTask in $checkedTask) {
    # The resolved absolute boundaries were checked above, before any Move-Item.
    New-Item -ItemType Directory -Path (Split-Path -Parent $entityTask.destination) -Force | Out-Null
    Get-BoundedTaskPath $entityTask.entry.source | Out-Null
    Get-BoundedTaskPath $entityTask.entry.destination | Out-Null
    Move-Item -LiteralPath $entityTask.source -Destination $entityTask.destination
    Test-EntityTask $entityTask.destination $entityTask.entry
    if ($entityTask.entry.kind -eq 'directory') {
        New-Item -ItemType Junction -Path $entityTask.source -Target $entityTask.destination | Out-Null
    } else {
        # Hard links are supported without enabling developer mode or symlink privileges.
        New-Item -ItemType HardLink -Path $entityTask.source -Target $entityTask.destination | Out-Null
    }
    $receiptsTask += [ordered]@{ source = $entityTask.entry.source; destination = $entityTask.entry.destination;
        kind = $entityTask.entry.kind; files = $entityTask.entry.file_count; bytes = $entityTask.entry.bytes;
        verified_sha256 = $true; compatibility_link = if ($entityTask.entry.kind -eq 'directory') { 'junction' } else { 'hardlink' };
        moved_at = (Get-Date).ToString('o') }
    [ordered]@{ status = 'in_progress'; plan_sha256 = $ExpectedSHA256; entries = $receiptsTask } |
        ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 -LiteralPath $receiptPathTask
}
[ordered]@{ status = 'complete'; workspace = $workspaceTask; plan_sha256 = $ExpectedSHA256; entries = $receiptsTask } |
    ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 -LiteralPath $receiptPathTask
Write-Output "Native entity moves and compatibility links completed: $($receiptsTask.Count)"
