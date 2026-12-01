#Requires -Version 5.1
<#
.SYNOPSIS
    Dump repository tree + file contents to one UTF-8 file for review.
.NOTES
    ASCII-only source: PS 5.1 reads BOM-less .ps1 as ANSI, and mangled box-drawing
    characters become smart quotes, which PowerShell parses as string delimiters.
    Reads content as strict UTF-8 and names any file that is not.
    Prunes excluded directories before descending, so .git is never enumerated.
#>
[CmdletBinding()]
param(
    [string]$Root = (Get-Location).Path,
    [string]$OutFile,
    [int]$MaxFileSizeKB = 512,
    [switch]$RawNotebooks
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath $Root).Path
if (-not $OutFile) { $OutFile = Join-Path $Root 'projectcodes.txt' }
if (Test-Path -LiteralPath $OutFile) { Remove-Item -LiteralPath $OutFile -Force }

function New-Set([string[]]$Items) {
    $s = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($i in $Items) { [void]$s.Add($i) }
    return $s
}

$skipDirs = New-Set @(
    '.git','.hg','.svn','node_modules','__pycache__','.venv','venv','env',
    '.idea','.vscode','.pytest_cache','.mypy_cache','.ruff_cache','.hypothesis',
    '.ipynb_checkpoints','dist','build','.eggs','.tox','htmlcov','coverage',
    'outputs','multirun','runs','.hydra'
)
$skipNames = New-Set @('.DS_Store','Thumbs.db','desktop.ini')
$skipExt = New-Set @(
    '.png','.jpg','.jpeg','.gif','.bmp','.ico','.tif','.tiff','.webp','.svg',
    '.mp4','.avi','.mov','.mkv','.wmv','.flv','.webm',
    '.mp3','.wav','.flac','.ogg','.m4a',
    '.doc','.docx','.ppt','.pptx','.xls','.xlsx','.pdf',
    '.zip','.rar','.7z','.tar','.gz','.bz2','.xz',
    '.exe','.dll','.so','.dylib','.o','.obj','.pyc','.pyo','.pyd','.class','.jar',
    '.bin','.dat','.db','.sqlite','.sqlite3',
    '.woff','.woff2','.ttf','.otf','.eot',
    '.jsonl','.parquet','.arrow','.h5','.hdf5','.pkl','.pickle',
    '.npy','.npz','.pt','.pth','.ckpt','.safetensors','.log'
)

$maxBytes   = $MaxFileSizeKB * 1KB
$strictUtf8 = [System.Text.UTF8Encoding]::new($false, $true)
$cp1252     = [System.Text.Encoding]::GetEncoding(1252)
$rule       = '-' * 78

$treeLines = [System.Collections.Generic.List[string]]::new()
$allFiles  = [System.Collections.Generic.List[object]]::new()

function Get-RelPath([string]$Full) {
    return $Full.Substring($Root.Length).TrimStart('\','/').Replace('\','/')
}

function Walk([string]$Path, [string]$Indent) {
    $entries = @(Get-ChildItem -LiteralPath $Path -Force -ErrorAction SilentlyContinue |
        Where-Object {
            -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -and
            -not $skipNames.Contains($_.Name) -and
            -not $_.Name.StartsWith('._')
        } |
        Sort-Object @{E={ -not $_.PSIsContainer }}, Name)

    for ($i = 0; $i -lt $entries.Count; $i++) {
        $e      = $entries[$i]
        $isLast = ($i -eq $entries.Count - 1)
        $branch = if ($isLast) { '\-- ' } else { '|-- ' }
        $next   = $Indent + $(if ($isLast) { '    ' } else { '|   ' })

        if ($e.PSIsContainer) {
            if ($skipDirs.Contains($e.Name)) {
                $treeLines.Add("$Indent$branch$($e.Name)/  [not walked]")
            } else {
                $treeLines.Add("$Indent$branch$($e.Name)/")
                Walk -Path $e.FullName -Indent $next
            }
        } else {
            $tag = if ($e.Length -eq 0) { '  [EMPTY]' } else { "  ($([math]::Round($e.Length/1KB,2)) KB)" }
            $treeLines.Add("$Indent$branch$($e.Name)$tag")
            $allFiles.Add([pscustomobject]@{
                Full = $e.FullName
                Rel  = (Get-RelPath $e.FullName)
                Size = $e.Length
                Ext  = $e.Extension.ToLower()
            })
        }
    }
}
Walk -Path $Root -Indent ''

function Read-Text([string]$Path) {
    $bytes = [IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -eq 0) { return @{ Text = ''; Enc = 'empty' } }
    $off = 0
    $bom = $false
    if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) {
        $off = 3; $bom = $true
    }
    $len = $bytes.Length - $off
    try {
        $enc = if ($bom) { 'utf-8-bom' } else { 'utf-8' }
        return @{ Text = $strictUtf8.GetString($bytes, $off, $len); Enc = $enc }
    } catch {
        return @{ Text = $cp1252.GetString($bytes, $off, $len); Enc = 'NOT-UTF8' }
    }
}

function Format-Notebook([string]$Json) {
    try { $nb = $Json | ConvertFrom-Json } catch { return $null }
    $sb = [System.Text.StringBuilder]::new()
    $n = 0
    foreach ($cell in $nb.cells) {
        $n++
        [void]$sb.AppendLine("--- cell $n [$($cell.cell_type)] ---")
        $src = if ($cell.source -is [array]) { $cell.source -join '' } else { [string]$cell.source }
        [void]$sb.AppendLine($src)
    }
    return $sb.ToString()
}

$git = @{ branch = '(none)'; commit = '(none)'; status = @(); tracked = @() }
if (Get-Command git -ErrorAction SilentlyContinue) {
    Push-Location $Root
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $b = & git rev-parse --abbrev-ref HEAD 2>$null
        if ($LASTEXITCODE -eq 0 -and $b) { $git.branch = $b }
        $c = & git rev-parse --short HEAD 2>$null
        if ($LASTEXITCODE -eq 0 -and $c) { $git.commit = $c }
        $git.status  = @(& git status --porcelain 2>$null)
        $git.tracked = @(& git ls-files 2>$null)
    } catch {
        # git present but repo unreadable; keep defaults
    } finally {
        $ErrorActionPreference = $prevEAP
        Pop-Location
    }
}

$writer = [System.IO.StreamWriter]::new($OutFile, $false, [System.Text.UTF8Encoding]::new($false))
$writer.NewLine = "`n"
$dumped  = 0
$skipped = [System.Collections.Generic.List[string]]::new()
$nonUtf8 = [System.Collections.Generic.List[string]]::new()

try {
    $writer.WriteLine('VERIFAI CODEBASE SNAPSHOT')
    $writer.WriteLine("generated : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
    $writer.WriteLine("root      : $Root")
    $writer.WriteLine("branch    : $($git.branch)   commit: $($git.commit)")
    $writer.WriteLine('')
    $writer.WriteLine('=== 1. TREE ===')
    foreach ($l in $treeLines) { $writer.WriteLine($l) }

    $writer.WriteLine('')
    $writer.WriteLine('=== 2. GIT ===')
    $writer.WriteLine('-- tracked files (git ls-files) --')
    if ($git.tracked.Count) { foreach ($t in $git.tracked) { $writer.WriteLine($t) } }
    else { $writer.WriteLine('(none - nothing staged yet)') }
    $writer.WriteLine('-- git status --porcelain --')
    if ($git.status.Count) { foreach ($s in $git.status) { $writer.WriteLine($s) } }
    else { $writer.WriteLine('(clean)') }

    $writer.WriteLine('')
    $writer.WriteLine('=== 3. FILE CONTENTS ===')
    foreach ($f in ($allFiles | Sort-Object Rel)) {
        $reason = $null
        if ($f.Full -eq $OutFile)                                 { $reason = 'this snapshot' }
        elseif ($skipExt.Contains($f.Ext))                        { $reason = "extension $($f.Ext)" }
        elseif ($f.Size -gt $maxBytes)                            { $reason = "size $([math]::Round($f.Size/1KB,1)) KB over limit" }
        elseif ($f.Rel -match '^datasets/' -and $f.Ext -ne '.md')  { $reason = 'dataset payload' }
        if ($reason) { $skipped.Add("$($f.Rel)  --  $reason"); continue }

        $r = Read-Text $f.Full
        if ($r.Enc -eq 'NOT-UTF8') { $nonUtf8.Add($f.Rel) }
        $text = $r.Text
        if ($f.Ext -eq '.ipynb' -and -not $RawNotebooks) {
            $cells = Format-Notebook $text
            if ($null -ne $cells) { $text = $cells }
        }
        $lines = if ($text) { ($text -split "`n").Count } else { 0 }

        $writer.WriteLine('')
        $writer.WriteLine($rule)
        $writer.WriteLine("FILE: $($f.Rel)")
        $writer.WriteLine("SIZE: $($f.Size) bytes | LINES: $lines | ENCODING: $($r.Enc)")
        $writer.WriteLine($rule)
        if ($f.Size -eq 0) {
            $writer.WriteLine('[EMPTY FILE - 0 bytes]')
        } else {
            $writer.Write($text)
            if (-not $text.EndsWith("`n")) { $writer.WriteLine('') }
        }
        $dumped++
    }

    $writer.WriteLine('')
    $writer.WriteLine('=== 4. SKIPPED (not shown above) ===')
    if ($skipped.Count) { foreach ($s in $skipped) { $writer.WriteLine($s) } }
    else { $writer.WriteLine('(none)') }

    $writer.WriteLine('')
    $writer.WriteLine('=== 5. SUMMARY ===')
    $writer.WriteLine("files on disk : $($allFiles.Count)")
    $writer.WriteLine("dumped        : $dumped")
    $writer.WriteLine("skipped       : $($skipped.Count)")
    $writer.WriteLine("empty files   : $(@($allFiles | Where-Object Size -eq 0).Count)")
    $writer.WriteLine("non-UTF8      : $($nonUtf8.Count)")
    foreach ($n in $nonUtf8) { $writer.WriteLine("  ! $n") }
}
finally { $writer.Close() }

$kb = [math]::Round((Get-Item -LiteralPath $OutFile).Length / 1KB, 1)
Write-Host "Done -> $OutFile  ($kb KB)"
Write-Host "  dumped $dumped / $($allFiles.Count), skipped $($skipped.Count), non-UTF8 $($nonUtf8.Count)"
if ($nonUtf8.Count) { Write-Warning 'Non-UTF8 files found - see section 5.' }