# Drive the on-device benchmark one combination per process, for any device.
#
# Supersedes run_device_benchmark.ps1, which hardcoded the Pixel 6 and an adb
# path that no longer exists on this machine. Protocol is unchanged: 10 warm-up
# + 50 measured runs over a fixed image, with the 15 s cool-down the activity
# itself enforces (BenchmarkActivity.COOLDOWN_MS), and load time recorded
# separately by TomatoClassifier.
#
# Process isolation is not optional: the TFLite delegates deadlock
# intermittently inside native code, and a JNI hang cannot be cancelled from
# Kotlin. One combination per process means a hang costs one measurement,
# cleared with `am force-stop`, instead of the whole suite.
param(
    [string[]]$Models = @('c0_fp32.tflite', 'c1_int8_ptq.tflite'),
    [string[]]$Delegates = @('CPU', 'NNAPI', 'GPU'),
    [int]$TimeoutSec = 180,
    # -Canonical enforces the controls Chapter 3 commits to instead of trusting
    # the moment the sweep happens to start: on battery, 40-80%, below 35 C,
    # aeroplane mode on. Without it the sweep runs under whatever conditions
    # obtain and records them, which is what the on-charger pilot did.
    [switch]$Canonical,
    [string]$Label = ''
)

# adb lives in different places depending on how the SDK was installed, and the
# path is resolved here rather than hardcoded: an earlier version of this script
# guessed wrong and every call failed with "not recognized" while still
# marching through the whole sweep.
$adbCandidates = @(
    'C:\Users\USER\Android\Sdk\platform-tools\adb.exe',
    'C:\Users\USER\AppData\Local\Android\Sdk\platform-tools\adb.exe'
)
$adb = $adbCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $adb) { $adb = (Get-Command adb -ErrorAction SilentlyContinue).Source }
if (-not $adb) { throw "adb.exe not found; checked: $($adbCandidates -join ', ')" }
Write-Output "adb $adb"

# A sweep against the wrong device, or none, is worse than no sweep.
$attached = @(& $adb devices | Select-String -Pattern '\sdevice$')
if ($attached.Count -lt 1) { throw "no authorised device attached (check the USB debugging prompt on the phone)" }

$pkg = 'gh.ug.tomatoscan'

$deviceModel = (& $adb shell getprop ro.product.model).Trim()
$dirName = if ($Label) { "$deviceModel`_$Label" } else { $deviceModel }
$outDir = Join-Path 'C:\Users\USER\Desktop\tomato-disease-detection\artifacts\reports\device' $dirName
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# Record the conditions this sweep actually ran under, including any that
# depart from the controls Chapter 3 commits to, so the thesis can state them.
$battery = (& $adb shell dumpsys battery)
$level = (($battery | Select-String -Pattern '^\s+level:') -split ':')[-1].Trim()
$temp = (($battery | Select-String -Pattern '^\s+temperature:') -split ':')[-1].Trim()
$plugged = (($battery | Select-String -Pattern '^\s+(AC|USB) powered:') -join '; ').Trim()
$meta = [ordered]@{
    device_model  = $deviceModel
    manufacturer  = (& $adb shell getprop ro.product.manufacturer).Trim()
    soc_model     = (& $adb shell getprop ro.soc.model).Trim()
    board         = (& $adb shell getprop ro.board.platform).Trim()
    android       = (& $adb shell getprop ro.build.version.release).Trim()
    android_sdk   = (& $adb shell getprop ro.build.version.sdk).Trim()
    abilist       = (& $adb shell getprop ro.product.cpu.abilist).Trim()
    battery_level = $level
    battery_temp_decidegC = $temp
    power_state   = $plugged
    started       = (Get-Date -Format 'o')
    models        = ($Models -join ',')
    delegates     = ($Delegates -join ',')
}
Write-Output "device $deviceModel  battery ${level}%  ${temp} decidegC"
Write-Output "output $outDir"

# Chapter 3's controls, checked rather than assumed. A sweep that silently ran
# outside them is worse than one that refused to start, because the numbers look
# publishable either way.
$airplane = (& $adb shell settings get global airplane_mode_on).Trim()
$tempC = [double]$temp / 10.0
$meta['airplane_mode'] = $airplane
$meta['canonical'] = [bool]$Canonical
if ($Canonical) {
    $problems = @()
    if ($plugged -match 'true') { $problems += "still on charger ($plugged)" }
    if ([int]$level -gt 80) { $problems += "battery ${level}% is above 80" }
    if ([int]$level -lt 40) { $problems += "battery ${level}% is below 40" }
    if ($tempC -ge 35.0) { $problems += "battery ${tempC} C is not below 35" }
    if ($airplane -ne '1') { $problems += "aeroplane mode is off" }
    if ($problems.Count -gt 0) {
        $meta['refused_because'] = ($problems -join '; ')
        $meta | ConvertTo-Json | Set-Content -Path (Join-Path $outDir 'run_conditions_REFUSED.json') -Encoding UTF8
        Write-Output ''
        Write-Output 'REFUSED - the canonical protocol is not satisfied:'
        $problems | ForEach-Object { Write-Output "  - $_" }
        Write-Output ''
        Write-Output 'Fix those and run again. Nothing was measured.'
        exit 1
    }
    Write-Output "canonical conditions met: unplugged, ${level}%, ${tempC} C, aeroplane mode on"
}
$meta | ConvertTo-Json | Set-Content -Path (Join-Path $outDir 'run_conditions.json') -Encoding UTF8

# `svc power stayon true` only keeps the screen awake while charging, so on
# battery the activity would be backgrounded mid-sweep and the suite would stop
# silently. Hold the screen with a long timeout instead, and put it back after.
$priorTimeout = (& $adb shell settings get system screen_off_timeout).Trim()
& $adb shell settings put system screen_off_timeout 1800000 2>&1 | Out-Null
& $adb shell svc power stayon true 2>&1 | Out-Null

foreach ($model in $Models) {
    foreach ($delegate in $Delegates) {
        $stem = $model -replace '\.tflite$', ''
        $tag = "${stem}_${delegate}"
        $expected = "benchmark_$($deviceModel -replace ' ','_')_${tag}.json"
        Write-Output "=== $tag ==="

        & $adb shell am force-stop $pkg 2>&1 | Out-Null
        & $adb shell run-as $pkg rm -f "files/$expected" 2>&1 | Out-Null
        Start-Sleep -Seconds 2

        & $adb shell am start -n "$pkg/.benchmark.BenchmarkActivity" --es model $model --es delegate $delegate 2>&1 | Out-Null

        $done = $false
        $elapsed = 0
        while (-not $done -and $elapsed -lt $TimeoutSec) {
            Start-Sleep -Seconds 5
            $elapsed += 5
            $listing = (& $adb shell run-as $pkg ls files/ 2>$null) -join "`n"
            if ($listing -match [regex]::Escape($expected)) { $done = $true }
        }

        if ($done) {
            # One extra beat so the write completes before it is read.
            Start-Sleep -Seconds 2
            $json = (& $adb exec-out run-as $pkg cat "files/$expected") -join "`n"
            $json | Set-Content -Path (Join-Path $outDir $expected) -Encoding UTF8
            $actual = ($json | Select-String -Pattern '"actual_delegate"\s*:\s*"([^"]*)"').Matches.Groups[1].Value
            $median = ($json | Select-String -Pattern '"median_ms"\s*:\s*"?([0-9.]+)').Matches.Groups[1].Value
            if ($json -match '"error"') {
                Write-Output "    recorded a FAILURE for this combination"
            } else {
                Write-Output "    median ${median} ms, delegate that actually ran: ${actual}"
            }
        } else {
            Write-Output "    TIMEOUT after ${TimeoutSec}s - native hang, recorded as unavailable"
            $stub = [ordered]@{
                device = $deviceModel; model = $model
                requested_delegate = $delegate
                error = "native hang, no result within ${TimeoutSec}s"
                timed_out = $true
            }
            $stub | ConvertTo-Json |
                Set-Content -Path (Join-Path $outDir "benchmark_${deviceModel}_${tag}_TIMEOUT.json") -Encoding UTF8
        }
    }
}

& $adb shell am force-stop $pkg 2>&1 | Out-Null
& $adb shell svc power stayon false 2>&1 | Out-Null
if ($priorTimeout -match '^\d+$') {
    & $adb shell settings put system screen_off_timeout $priorTimeout 2>&1 | Out-Null
}

# The conditions at the end matter as much as at the start: a sweep that began
# cool and ended throttled is a different measurement.
$battery2 = (& $adb shell dumpsys battery)
$level2 = (($battery2 | Select-String -Pattern '^\s+level:') -split ':')[-1].Trim()
$temp2 = (($battery2 | Select-String -Pattern '^\s+temperature:') -split ':')[-1].Trim()
$meta['battery_level_end'] = $level2
$meta['battery_temp_decidegC_end'] = $temp2
$meta['finished'] = (Get-Date -Format 'o')
$meta | ConvertTo-Json | Set-Content -Path (Join-Path $outDir 'run_conditions.json') -Encoding UTF8
Write-Output "ended at battery ${level2}%, $([double]$temp2 / 10.0) C"
Write-Output ''
Write-Output '=== collected ==='
Get-ChildItem $outDir | Select-Object Name, Length
Write-Output 'BENCH_DONE'
