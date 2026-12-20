[CmdletBinding()]
param(
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "git is required on PATH to bootstrap third-party dependencies."
}

$Deps = @(
    @{
        Name   = "libvpx-src"
        Url    = "https://github.com/webmproject/libvpx.git"
        Ref    = "v1.17.0"
        Commit = "6df3ec34557879fff673706f4a1d9fbd0f3a6f0e"
        Patch  = "patches/libvpx-hcdt.patch"
    },
    @{
        Name   = "dav1d-src"
        Url    = "https://code.videolan.org/videolan/dav1d.git"
        Ref    = "master"
        Commit = "39834d7f71c85a9c555f2ddd7a7add6d671750de"
        Patch  = "patches/dav1d-hcdt.patch"
    },
    @{
        Name   = "openh264-src"
        Url    = "https://github.com/cisco/openh264.git"
        Ref    = "v2.7.0"
        Commit = "1bca62311e447fd9c39fc93de2c4b96cd5ce971c"
        Patch  = $null
    },
    @{
        Name   = "openhevc-src"
        Url    = "https://github.com/OpenHEVC/openHEVC.git"
        Ref    = "hevc_rext"
        Commit = "7c37bd65837403fac2d909dde99ec4299fc5547c"
        Patch  = "patches/openhevc-hcdt.patch"
    },
    @{
        Name   = "kvazaar-src"
        Url    = "https://github.com/ultravideo/kvazaar.git"
        Ref    = "v2.3.2"
        Commit = "6040962bed5cc68c5ad01234c38c08b8b2822068"
        Patch  = $null
    },
    @{
        Name   = "SVT-AV1-src"
        Url    = "https://github.com/AOMediaCodec/SVT-AV1.git"
        Ref    = "v4.3.1"
        Commit = "462771f87694e959cc1d3f9addde23d7015662e3"
        Patch  = $null
    }
)

function Invoke-GitChecked {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )
    & git @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "git command failed (exit $LASTEXITCODE): git $($Arguments -join ' ')"
    }
}

function Test-GitQuiet {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & git @Arguments >$null 2>&1
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Initialize-DependencyCheckout {
    param(
        [Parameter(Mandatory = $true)]
        [hashtable]$Dep
    )

    $targetDir = Join-Path $RepoRoot $Dep.Name
    $gitDir = Join-Path $targetDir ".git"

    $hasFiles = $false
    if (Test-Path -LiteralPath $targetDir) {
        $items = @(Get-ChildItem -LiteralPath $targetDir -Force -ErrorAction SilentlyContinue)
        $hasFiles = ($items.Count -gt 0)
    }

    if ($hasFiles -and -not $Force) {
        Write-Host "[OK] $($Dep.Name) already exists (skipping clone; pass -Force to reset to $($Dep.Commit.Substring(0, 12)))"
        return
    }

    if ($hasFiles -and $Force -and -not (Test-Path -LiteralPath $gitDir)) {
        Write-Host "[RESET] Removing non-git directory $($Dep.Name) for clean checkout..."
        Remove-Item -LiteralPath $targetDir -Recurse -Force
        $hasFiles = $false
    }

    if (-not (Test-Path -LiteralPath $targetDir)) {
        New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
    }

    if (-not (Test-Path -LiteralPath $gitDir)) {
        Invoke-GitChecked @("-C", $targetDir, "init", "-q")
        Invoke-GitChecked @("-C", $targetDir, "remote", "add", "origin", $Dep.Url)
    } else {
        Invoke-GitChecked @("-C", $targetDir, "remote", "set-url", "origin", $Dep.Url)
    }

    Invoke-GitChecked @("-C", $targetDir, "config", "core.autocrlf", "false")

    Write-Host "[FETCH] $($Dep.Name) <- $($Dep.Url) @ $($Dep.Commit.Substring(0, 12)) ($($Dep.Ref))"
    if (-not (Test-GitQuiet @("-C", $targetDir, "cat-file", "-e", "$($Dep.Commit)^{commit}"))) {
        if (-not (Test-GitQuiet @("-C", $targetDir, "fetch", "--depth", "1", "origin", $Dep.Commit))) {
            Invoke-GitChecked @("-C", $targetDir, "fetch", "--tags", "origin", $Dep.Ref)
        }
    }

    Invoke-GitChecked @("-C", $targetDir, "checkout", "-f", "-q", $Dep.Commit)
    Invoke-GitChecked @("-C", $targetDir, "clean", "-fd", "-q")

    $headSha = (& git -C $targetDir rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or $headSha -ne $Dep.Commit) {
        throw "Commit mismatch for $($Dep.Name): expected $($Dep.Commit), got $headSha"
    }
    Write-Host "[OK] Checked out $($Dep.Name) at $($Dep.Commit.Substring(0, 12))"
}

function Apply-DependencyPatch {
    param(
        [Parameter(Mandatory = $true)]
        [hashtable]$Dep
    )

    if ([string]::IsNullOrWhiteSpace($Dep.Patch)) {
        return
    }

    $patchPath = Join-Path $RepoRoot ($Dep.Patch -replace '/', '\')
    if (-not (Test-Path -LiteralPath $patchPath)) {
        throw "Required patch file not found: $patchPath"
    }

    $targetDir = Join-Path $RepoRoot $Dep.Name
    $targetGit = Join-Path $targetDir ".git"
    $rootGit = Join-Path $RepoRoot ".git"

    if (Test-Path -LiteralPath $targetGit) {
        if (Test-GitQuiet @("-C", $targetDir, "apply", "--reverse", "--check", "--ignore-whitespace", "--whitespace=nowarn", $patchPath)) {
            Write-Host "[OK] Patch already applied: $($Dep.Patch) -> $($Dep.Name)"
            return
        }
        Invoke-GitChecked @("-C", $targetDir, "apply", "--check", "--ignore-whitespace", "--whitespace=nowarn", $patchPath)
        Invoke-GitChecked @("-C", $targetDir, "apply", "--ignore-whitespace", "--whitespace=nowarn", $patchPath)
    } elseif (Test-Path -LiteralPath $rootGit) {
        if (Test-GitQuiet @("-C", $RepoRoot, "apply", "--directory=$($Dep.Name)", "--reverse", "--check", "--ignore-whitespace", "--whitespace=nowarn", $patchPath)) {
            Write-Host "[OK] Patch already applied: $($Dep.Patch) -> $($Dep.Name)"
            return
        }
        Invoke-GitChecked @("-C", $RepoRoot, "apply", "--directory=$($Dep.Name)", "--check", "--ignore-whitespace", "--whitespace=nowarn", $patchPath)
        Invoke-GitChecked @("-C", $RepoRoot, "apply", "--directory=$($Dep.Name)", "--ignore-whitespace", "--whitespace=nowarn", $patchPath)
    } else {
        Push-Location $targetDir
        try {
            if (Test-GitQuiet @("apply", "--reverse", "--check", "--ignore-whitespace", "--whitespace=nowarn", $patchPath)) {
                Write-Host "[OK] Patch already applied: $($Dep.Patch) -> $($Dep.Name)"
                return
            }
            Invoke-GitChecked @("apply", "--check", "--ignore-whitespace", "--whitespace=nowarn", $patchPath)
            Invoke-GitChecked @("apply", "--ignore-whitespace", "--whitespace=nowarn", $patchPath)
        } finally {
            Pop-Location
        }
    }

    Write-Host "[OK] Applied patch: $($Dep.Patch) -> $($Dep.Name)"
}

Write-Host "=== HCDT-VP9 Third-Party Dependency Bootstrap ==="
Write-Host "Repository root: $RepoRoot"
Write-Host ""

foreach ($dep in $Deps) {
    Initialize-DependencyCheckout -Dep $dep
    Apply-DependencyPatch -Dep $dep
}

Write-Host ""
Write-Host "=== Summary ==="
foreach ($dep in $Deps) {
    $patchNote = if ($dep.Patch) { " + $($dep.Patch)" } else { " (unmodified upstream)" }
    Write-Host ("  - {0,-14} {1} ({2}){3}" -f $dep.Name, $dep.Commit.Substring(0, 12), $dep.Ref, $patchNote)
}
Write-Host ""
Write-Host "All dependencies are ready. Next build step:"
Write-Host "  .\build.bat"
