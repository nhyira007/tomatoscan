# Drive the on-device benchmark one combination per process.
#
# The TFLite delegates deadlock intermittently inside native code on this
# device, and a JNI hang cannot be cancelled from Kotlin. Isolating each
# combination in its own process means a hang costs one measurement, cleared
# with `am force-stop`, rather than the entire suite.
#
# Results land in the app's internal storage and are pulled back here.

$adb    = 'C:\Users\USER\Android\Sdk\platform-tools\adb.exe'
$pkg    = 'gh.ug.tomatoscan'
$outDir = 'C:\Users\USER\Desktop\tomato-disease-detection\artifacts\reports\device'
$models = @('c0_fp32.tflite', 'c1_int8_ptq.tflite')
$delegates = @('CPU', 'NNAPI', 'GPU')
$timeoutSec = 150

New-Item -ItemType Directory -Force -Path $outDir | Out-Null
& $adb shell svc power stayon true 2>&1 | Out-Null

foreach ($model in $models) {
    foreach ($delegate in $delegates) {
        $tag = "$($model -replace '\.tflite$','')_$delegate"
        Write-Output "=== $tag ==="

        & $adb shell am force-stop $pkg 2>&1 | Out-Null
        Start-Sleep -Seconds 2

        & $adb shell am start -n "$pkg/.benchmark.BenchmarkActivity" `
            --es model $model --es delegate $delegate 2>&1 | Out-Null

        $remote = "files/benchmark_$($env:DEVICE_MODEL)"  # resolved below
        $done = $false
        $elapsed = 0
        while (-not $done -and $elapsed -lt $timeoutSec) {
            Start-Sleep -Seconds 5
            $elapsed += 5
            $listing = & $adb shell "run-as $pkg ls files/ 2>/dev/null" 2>&1
            if ($listing -match [regex]::Escape($tag)) { $done = $true }
        }

        if ($done) {
            $fname = ($listing -split "`n" | Where-Object { $_ -match [regex]::Escape($tag) } |
                      Select-Object -First 1).Trim()
            & $adb exec-out "run-as $pkg cat files/$fname" |
                Set-Content -Path (Join-Path $outDir $fname) -Encoding UTF8
            Write-Output "    saved $fname"
        } else {
            Write-Output "    TIMEOUT after ${timeoutSec}s - delegate hung, recorded as unavailable"
            "{`"model`":`"$model`",`"requested_delegate`":`"$delegate`",`"error`":`"native hang, no result within ${timeoutSec}s`",`"timed_out`":true}" |
                Set-Content -Path (Join-Path $outDir "benchmark_${tag}_TIMEOUT.json") -Encoding UTF8
        }
    }
}

& $adb shell am force-stop $pkg 2>&1 | Out-Null
Write-Output ''
Write-Output "=== collected ==="
Get-ChildItem $outDir | Select-Object Name, Length
