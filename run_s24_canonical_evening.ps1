# One command for the canonical S24 Ultra sweep on a borrowed phone.
#
# The phone is not ours and leaves again, so this does the whole sequence
# unattended once adb can reach it: install, wait for the canonical conditions,
# sweep all 18 combinations, rebuild the cross-device table, uninstall, push.
#
# It does NOT set up the connection. Do that first, with the cable in for about
# 30 seconds:
#     adb tcpip 5555
#     adb connect <phone-ip>:5555
# then unplug. Wireless debugging's pairing-code flow is not needed.
#
# Why waiting is built in rather than left to the operator: the first attempt
# died at 38.7 C against the 35 C ceiling because nobody could wait with it, and
# the on-charger pilot before that measured 12 of 18 combinations at thermal
# status 'severe'. Cooling is the binding constraint on this device, so the
# script owns it.

param(
    [Parameter(Mandatory = $true)][string]$Device,   # e.g. 192.168.43.180:5555
    [int]$CoolWaitMinutes = 90,
    [string]$Label = 'canonical',
    [switch]$NoPush
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$adbCandidates = @(
    'C:\Users\USER\Android\Sdk\platform-tools\adb.exe',
    'C:\Users\USER\AppData\Local\Android\Sdk\platform-tools\adb.exe'
)
$adb = $adbCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $adb) { $adb = (Get-Command adb -ErrorAction SilentlyContinue).Source }
if (-not $adb) { throw "adb.exe not found" }

function Say($m) { Write-Output ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) }

function Get-Conditions {
    $dump = & $adb -s $Device shell dumpsys battery 2>$null
    if (-not $dump) { return $null }
    $get = {
        param($pat)
        $line = $dump | Select-String -Pattern $pat | Select-Object -First 1
        if ($line) { ($line.ToString() -split ':')[1].Trim() } else { $null }
    }
    $lvl = & $get '^\s+level:'
    $tmp = & $get '^\s+temperature:'
    $ac  = & $get '^\s+AC powered:'
    $usb = & $get '^\s+USB powered:'
    $air = (& $adb -s $Device shell settings get global airplane_mode_on 2>$null)
    if ($null -eq $lvl -or $null -eq $tmp) { return $null }
    [pscustomobject]@{
        Level    = [int]$lvl
        TempC    = [math]::Round([int]$tmp / 10.0, 1)
        Charging = ($ac -eq 'true' -or $usb -eq 'true')
        Airplane = ("$air".Trim() -eq '1')
    }
}

Say "reconnecting to $Device"
& $adb connect $Device 2>&1 | Out-Null
$seen = @(& $adb devices | Select-String -Pattern ([regex]::Escape($Device)))
if ($seen.Count -lt 1) { throw "cannot reach $Device - set up the link with the cable first (see header)" }

# Reinstall: the app is uninstalled after every session on a borrowed phone, so
# it is normally absent at this point. -r keeps this safe if it is still there.
$apk = Join-Path $root 'android\app\build\outputs\apk\debug\app-debug.apk'
if (-not (Test-Path $apk)) { throw "APK missing at $apk - run assembleDebug first (about 7 minutes)" }
Say ("installing {0:N1} MB APK" -f ((Get-Item $apk).Length / 1MB))
& $adb -s $Device install -r $apk
if ($LASTEXITCODE -ne 0) { throw "install failed" }
$pkg = & $adb -s $Device shell pm list packages 2>$null | Select-String 'gh.ug.tomatoscan'
if (-not $pkg) { throw "install reported success but the package is not present" }
Say "app installed"

Say "waiting for canonical conditions (off charger, 40-80%, below 35 C, aeroplane mode on)"
$deadline = (Get-Date).AddMinutes($CoolWaitMinutes)
$ready = $false
while ((Get-Date) -lt $deadline) {
    $c = Get-Conditions
    if ($null -eq $c) {
        Say "adb unreachable; retrying"
        & $adb connect $Device 2>&1 | Out-Null
        Start-Sleep -Seconds 60
        continue
    }
    $blockers = @()
    if ($c.Charging)        { $blockers += 'on charger' }
    if ($c.Level -gt 80)    { $blockers += "battery $($c.Level)% above 80" }
    if ($c.Level -lt 40)    { $blockers += "battery $($c.Level)% below 40" }
    if ($c.TempC -ge 35.0)  { $blockers += "$($c.TempC) C not below 35" }
    if (-not $c.Airplane)   { $blockers += 'aeroplane mode off' }
    if ($blockers.Count -eq 0) {
        Say "conditions met: $($c.Level)%, $($c.TempC) C, aeroplane on, off charger"
        $ready = $true
        break
    }
    Say ("waiting - {0}" -f ($blockers -join '; '))
    Start-Sleep -Seconds 120
}
if (-not $ready) {
    $c = Get-Conditions
    Say "GAVE UP after $CoolWaitMinutes min. Last reading: $($c | ConvertTo-Json -Compress)"
    Say "app left INSTALLED so the run can be retried while the phone is still here."
    exit 2
}

Say "starting canonical sweep, 18 combinations"
& "$root\run_device_benchmark_s24.ps1" `
    -Models c0_fp32.tflite, c1_int8_ptq.tflite, `
        efficientnet_lite0_c0_fp32.tflite, efficientnet_lite0_c1_int8_ptq.tflite, `
        resnet50_c0_fp32.tflite, resnet50_c1_int8_ptq.tflite `
    -Delegates CPU, NNAPI, GPU -Canonical -Label $Label
$sweepExit = $LASTEXITCODE

# Count what actually landed before deciding whether the phone is finished with.
$outDir = Get-ChildItem (Join-Path $root 'artifacts\reports\device') -Directory -ErrorAction SilentlyContinue |
          Where-Object { $_.Name -like "*$Label*" } | Select-Object -First 1
$n = 0
if ($outDir) { $n = @(Get-ChildItem $outDir.FullName -Filter 'benchmark_*.json' -ErrorAction SilentlyContinue).Count }
Say "sweep exit $sweepExit; $n of 18 result files in $($outDir.FullName)"

Say "rebuilding the cross-device table"
& "$root\.venv\Scripts\python.exe" -m src.device_table

# Uninstall only when the sweep is genuinely complete. If it is short, the phone
# is still needed, and wiping the app would force a reinstall to retry.
if ($n -ge 18) {
    Say "uninstalling from the borrowed phone"
    & $adb -s $Device uninstall gh.ug.tomatoscan
    $left = & $adb -s $Device shell pm list packages 2>$null | Select-String 'tomato'
    if ($left) { Say "WARNING: package still present: $left" } else { Say "confirmed removed" }
    & $adb disconnect $Device | Out-Null
    Say "disconnected. Revoke USB debugging authorisations on the phone before returning it."
} else {
    Say "INCOMPLETE ($n of 18): app left installed and the link left open so this can be rerun."
}

if (-not $NoPush) {
    Say "committing and pushing"
    git add -- artifacts/reports/device artifacts/reports/device_comparison.md 2>&1 | Out-Null
    # git diff --cached --quiet exits 1 when something is staged. Check the exit
    # code on its own line: inlining it into the if was a parse error.
    git diff --cached --quiet 2>&1 | Out-Null
    $hasStaged = ($LASTEXITCODE -ne 0)
    if ($hasStaged) {
        $subject = if ($n -ge 18) {
            "S24 Ultra canonical sweep: all 18 combinations on battery, below 35 C"
        } else {
            "S24 Ultra canonical sweep, incomplete: $n of 18 combinations"
        }
        git -c core.safecrlf=false commit -q -m $subject -m @'
Run conditions are recorded in run_conditions.json, read before and after the
sweep. The earlier on-charger pilot is kept unchanged alongside it; its
EfficientNet-Lite0 and ResNet50 rows were measured at thermal status severe and
are not quoted as capability.
'@
        foreach ($i in 1..3) {
            git push origin main 2>&1 | Out-Null
            if ($LASTEXITCODE -eq 0) { Say "pushed"; break }
            Say "push attempt $i failed; retrying in 60s"
            Start-Sleep -Seconds 60
        }
    } else { Say "nothing new to commit" }
}

Say "done"
