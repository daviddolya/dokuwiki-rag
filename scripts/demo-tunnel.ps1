# Opens a public Cloudflare HTTPS tunnel to the Streamlit UI (port 8501).
# Does NOT touch docker compose - bring the stack up yourself beforehand.
# The target machine needs nothing but a browser.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\demo-tunnel.ps1
#
# Optional parameters:
#   -Port 8501        local port the tunnel attaches to
#   -Attempts 5       how many times to retry creating the tunnel
#
# Stop with Ctrl+C.

param(
    [int]$Port = 8501,
    [int]$Attempts = 5
)

$ErrorActionPreference = "Stop"

# --- Locate cloudflared (PATH may be stale right after a winget install) ---
$cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cloudflared) {
    $candidate = "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe"
    if (Test-Path $candidate) { $cloudflared = $candidate }
    else { throw "cloudflared not found. Install it: winget install --id Cloudflare.cloudflared" }
}

# --- Warn if the local UI is not answering, i.e. the stack is down ---
try {
    Invoke-WebRequest -Uri "http://localhost:$Port/_stcore/health" -TimeoutSec 5 -UseBasicParsing | Out-Null
    Write-Host "==> Local UI on :$Port is responding." -ForegroundColor Green
} catch {
    Write-Host "!! Local UI on :$Port is not responding. Bring the stack up:" -ForegroundColor Yellow
    Write-Host "   docker compose --profile app up -d" -ForegroundColor Yellow
    Write-Host "   Starting the tunnel anyway, but without a working UI the link will error." -ForegroundColor Yellow
}

$urlPattern = 'https://[a-z0-9-]+\.trycloudflare\.com'

for ($i = 1; $i -le $Attempts; $i++) {
    Write-Host ""
    Write-Host "==> Attempt $i/${Attempts}: opening a tunnel to http://localhost:$Port ..." -ForegroundColor Cyan

    $log = "$env:TEMP\cf-demo-$PID-$i.log"
    if (Test-Path $log) { Remove-Item $log -Force }

    $proc = Start-Process -FilePath $cloudflared `
        -ArgumentList 'tunnel', '--url', "http://localhost:$Port" `
        -RedirectStandardError $log `
        -RedirectStandardOutput "$log.out" `
        -PassThru -WindowStyle Hidden

    # Wait for the public link to appear, up to ~60 s.
    $url = $null
    for ($s = 0; $s -lt 12; $s++) {
        Start-Sleep -Seconds 5
        if (Test-Path $log) {
            $found = Select-String -Path $log -Pattern $urlPattern -AllMatches -ErrorAction SilentlyContinue
            if ($found) {
                $url = $found.Matches |
                    ForEach-Object { $_.Value } |
                    Where-Object { $_ -notlike '*api.trycloudflare.com*' } |
                    Select-Object -First 1
            }
        }
        if ($url) { break }
        if (-not (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue)) {
            Write-Host "   cloudflared exited before producing a link." -ForegroundColor DarkGray
            break
        }
    }

    if (-not $url) {
        Write-Host "   Could not obtain a link." -ForegroundColor Yellow
        if (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue) {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        }
        continue
    }

    Write-Host "   Got the link: $url" -ForegroundColor Green
    Write-Host "   Checking reachability from the internet (the tunnel needs a moment)..." -ForegroundColor Cyan

    # The Cloudflare edge does not register the connection instantly - give it time and retry.
    $ok = $false
    for ($v = 1; $v -le 6; $v++) {
        Start-Sleep -Seconds 5
        try {
            $h = Invoke-WebRequest -Uri "$url/_stcore/health" -TimeoutSec 20 -UseBasicParsing
            if ($h.StatusCode -eq 200) { $ok = $true; break }
        } catch {
            Write-Host "   ...not ready yet ($v/6)" -ForegroundColor DarkGray
        }
    }

    if ($ok) {
        Write-Host ""
        Write-Host "============================================================" -ForegroundColor Green
        Write-Host "  TUNNEL READY. Open this in a browser on the target machine:" -ForegroundColor Green
        Write-Host "  $url" -ForegroundColor White
        Write-Host "============================================================" -ForegroundColor Green
        Write-Host ""
        Write-Host "  Ctrl+C closes the tunnel." -ForegroundColor DarkGray
        try { Set-Clipboard -Value $url; Write-Host "  (link copied to the clipboard)" -ForegroundColor DarkGray } catch {}

        # Keep the script alive as long as the tunnel process lives.
        Wait-Process -Id $proc.Id
        Write-Host "Tunnel closed." -ForegroundColor Yellow
        exit 0
    }

    Write-Host "   The link is not reachable from the internet - recreating the tunnel." -ForegroundColor Yellow
    if (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "!! Could not establish a working tunnel in $Attempts attempts." -ForegroundColor Red
Write-Host "   Check your internet connection and access to Cloudflare (outbound port 7844)." -ForegroundColor Red
exit 1
