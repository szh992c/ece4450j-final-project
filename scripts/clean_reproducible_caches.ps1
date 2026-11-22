param(
    [Parameter(Mandatory = $true)][string]$WorkspacePath,
    [Parameter(Mandatory = $true)][string]$ReceiptDirectory,
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'
$workspaceRoot = (Resolve-Path -LiteralPath $WorkspacePath).Path.TrimEnd('\', '/')
$receiptRoot = [IO.Path]::GetFullPath($ReceiptDirectory).TrimEnd('\', '/')
$historyRoot = Join-Path $workspaceRoot 'outputs\experiments\shared\history'
$scopeNames = @('src', 'scripts', 'tests', '.venv', 'outputs\presentations\tooling')
$scopeRoots = @($scopeNames | ForEach-Object { [IO.Path]::GetFullPath((Join-Path $workspaceRoot $_)) })

function Assert-WorkspacePath([string]$CheckedPath) {
    if (-not $CheckedPath.StartsWith($workspaceRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw ('Path escapes the resolved workspace: ' + $CheckedPath)
    }
    $ancestor = $CheckedPath
    while ($ancestor -ne $workspaceRoot) {
        if (Test-Path -LiteralPath $ancestor) {
            if ((Get-Item -LiteralPath $ancestor -Force).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
                throw ('Cache cleanup cannot traverse a reparse point: ' + $ancestor)
            }
        }
        $ancestor = Split-Path -Parent $ancestor
    }
}

function Relative-WorkspacePath([string]$AbsolutePath) {
    return $AbsolutePath.Substring($workspaceRoot.Length + 1).Replace('\', '/')
}

function Assert-NoPythonWriter {
    $active = @(Get-Process -ErrorAction Stop | Where-Object { $_.ProcessName -match '^python(?:w|[0-9.]*)$' })
    if ($active.Count) {
        throw ('Python processes are active; inspect their work before cleanup. PIDs: ' + ($active.Id -join ', '))
    }
}

Assert-WorkspacePath $receiptRoot
if (-not $receiptRoot.StartsWith($historyRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Use a new receipt directory inside outputs/experiments/shared/history.'
}
if (Test-Path -LiteralPath $receiptRoot) { throw 'Existing cleanup receipts are immutable; use a new directory.' }
$gitRoot = (& git -C $workspaceRoot rev-parse --show-toplevel)
if ($LASTEXITCODE -ne 0 -or [IO.Path]::GetFullPath($gitRoot).TrimEnd('\', '/') -ne $workspaceRoot) {
    throw 'WorkspacePath must be the resolved Git repository root.'
}
$tracked = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
foreach ($name in (& git -C $workspaceRoot -c core.quotepath=false ls-files)) { [void]$tracked.Add($name) }
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect tracked files.' }
Assert-NoPythonWriter

$candidates = @()
foreach ($scopeRoot in $scopeRoots) {
    Assert-WorkspacePath $scopeRoot
    if (-not (Test-Path -LiteralPath $scopeRoot -PathType Container)) { continue }
    $pending = [Collections.Generic.Stack[string]]::new()
    $pending.Push($scopeRoot)
    while ($pending.Count) {
        $current = $pending.Pop()
        foreach ($child in @(Get-ChildItem -LiteralPath $current -Directory -Force)) {
            if ($child.Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) { continue }
            if ($child.Name -ne '__pycache__') { $pending.Push($child.FullName); continue }
            Assert-WorkspacePath $child.FullName
            $members = @(Get-ChildItem -LiteralPath $child.FullName -Force -Recurse)
            if (@($members | Where-Object { $_.PSIsContainer -or $_.Attributes.HasFlag([IO.FileAttributes]::ReparsePoint) }).Count) {
                throw ('Unexpected nested directory or reparse point in cache: ' + $child.FullName)
            }
            $files = @()
            foreach ($member in $members) {
                if ($member.Name -notmatch '^(?<stem>.+)\.cpython-\d+(?:\.opt-\d+)?\.pyc$') {
                    throw ('Unexpected cache content: ' + $member.FullName)
                }
                $sourcePath = Join-Path $child.Parent.FullName ($Matches.stem + '.py')
                Assert-WorkspacePath $sourcePath
                if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
                    throw ('Bytecode has no retained source: ' + $member.FullName)
                }
                $relative = Relative-WorkspacePath $member.FullName
                if ($tracked.Contains($relative)) { throw ('Tracked bytecode cannot be deleted: ' + $relative) }
                $files += [pscustomobject]@{
                    Path = $relative
                    Bytes = $member.Length
                    SHA256 = (Get-FileHash -LiteralPath $member.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
                    RetainedSource = Relative-WorkspacePath $sourcePath
                    RetainedSourceSHA256 = (Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash.ToLowerInvariant()
                }
            }
            $candidates += [pscustomobject]@{
                Path = Relative-WorkspacePath $child.FullName
                Scope = Relative-WorkspacePath $scopeRoot
                Files = $files
                FileCount = $files.Count
                Bytes = [long](($files | Measure-Object -Property Bytes -Sum).Sum)
            }
        }
    }
}

New-Item -ItemType Directory -Path $receiptRoot | Out-Null
$receiptPath = Join-Path $receiptRoot 'cleanup-receipt.json'
$receipt = [ordered]@{
    Schema = 'repository-reproducible-bytecode-cleanup-v1'
    CreatedAt = [DateTimeOffset]::Now.ToOffset([TimeSpan]::FromHours(8)).ToString('o')
    Workspace = $workspaceRoot
    SourceScript = Relative-WorkspacePath $PSCommandPath
    SourceScriptSHA256 = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
    Scopes = @($scopeNames | ForEach-Object { $_.Replace('\', '/') })
    Excluded = @('data', 'outputs/experiments', 'outputs/_archive', 'outputs/presentations/history', '.git')
    Candidates = $candidates
    DirectoryCount = $candidates.Count
    FileCount = [long](($candidates | Measure-Object -Property FileCount -Sum).Sum)
    Bytes = [long](($candidates | Measure-Object -Property Bytes -Sum).Sum)
    DeletedFiles = 0
    DeletedDirectories = 0
    Status = 'inventoried'
    Apply = $Apply.IsPresent
}
$receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $receiptPath -Encoding utf8

if ($Apply) {
    try {
        Assert-NoPythonWriter
        foreach ($candidate in $candidates) {
            $cachePath = [IO.Path]::GetFullPath((Join-Path $workspaceRoot $candidate.Path))
            Assert-WorkspacePath $cachePath
            if ((Split-Path -Leaf $cachePath) -ne '__pycache__' -or
                -not @($scopeRoots | Where-Object { $cachePath.StartsWith($_ + '\', [StringComparison]::OrdinalIgnoreCase) }).Count) {
                throw ('Deletion target is outside the explicit cache scope: ' + $cachePath)
            }
            $currentFiles = @(Get-ChildItem -LiteralPath $cachePath -Force -Recurse)
            if ($currentFiles.Count -ne $candidate.FileCount -or
                @($currentFiles | Where-Object { $_.PSIsContainer -or $_.Attributes.HasFlag([IO.FileAttributes]::ReparsePoint) }).Count) {
                throw ('Cache contents changed after inventory: ' + $cachePath)
            }
            foreach ($entry in $candidate.Files) {
                $cached = [IO.Path]::GetFullPath((Join-Path $workspaceRoot $entry.Path))
                $retained = [IO.Path]::GetFullPath((Join-Path $workspaceRoot $entry.RetainedSource))
                Assert-WorkspacePath $cached
                Assert-WorkspacePath $retained
                if ((Get-Item -LiteralPath $cached -Force).Length -ne $entry.Bytes -or
                    (Get-FileHash -LiteralPath $cached -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.SHA256 -or
                    (Get-FileHash -LiteralPath $retained -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.RetainedSourceSHA256) {
                    throw ('Cache or retained source changed after inventory: ' + $entry.Path)
                }
            }
            Remove-Item -LiteralPath $cachePath -Recurse -Force
            if (Test-Path -LiteralPath $cachePath) { throw ('Cache still exists after deletion: ' + $cachePath) }
            $receipt.DeletedFiles += $candidate.FileCount
            $receipt.DeletedDirectories += 1
        }
        $receipt.Status = 'verified'
    } catch {
        $receipt.Status = 'failed'
        $receipt.Failure = $_.Exception.Message
        $receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $receiptPath -Encoding utf8
        throw
    }
}
$receipt.CompletedAt = [DateTimeOffset]::Now.ToOffset([TimeSpan]::FromHours(8)).ToString('o')
$receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $receiptPath -Encoding utf8
[pscustomobject]@{
    status = $receipt.Status
    directories = $receipt.DirectoryCount
    files = $receipt.FileCount
    bytes = $receipt.Bytes
    deleted_files = $receipt.DeletedFiles
    receipt = $receiptPath
} | ConvertTo-Json -Compress
