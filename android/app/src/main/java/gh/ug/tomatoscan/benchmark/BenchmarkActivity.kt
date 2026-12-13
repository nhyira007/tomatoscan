package gh.ug.tomatoscan.benchmark

import android.graphics.BitmapFactory
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.PowerManager
import android.util.Log
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import gh.ug.tomatoscan.domain.TomatoClassifier
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Debug-build benchmark harness for Sec 3.8.2 / 3.8.3.
 *
 * Runs every .tflite asset over a fixed test image, records latency
 * percentiles, peak memory, thermal status and device metadata, and writes one
 * JSON file per device. Retrieve it with:
 *
 *   adb exec-out run-as gh.ug.tomatoscan cat files/benchmark_<device>.json
 *
 * (`adb pull` from /sdcard/Android/data no longer works: since Android 11 that
 * tree is FUSE-mediated and inaccessible to the shell user even via run-as,
 * which is why the primary write target is internal storage.)
 *
 * Keep the screen awake for the duration - the activity has no UI, and if the
 * display sleeps the activity is backgrounded and the suite stops partway:
 *
 *   adb shell svc power stayon true
 *
 * Run each model with the device cool, screen at 50%, airplane mode on,
 * battery between 40 and 80 percent, and record the ambient temperature in your
 * lab notebook - Chapter 3 commits you to those controls.
 */
class BenchmarkActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        lifecycleScope.launch { runSuite() }
    }

    private suspend fun runSuite() = withContext(Dispatchers.Default) {
        val bitmap = assets.open(TEST_IMAGE).use { BitmapFactory.decodeStream(it) }
        val results = JSONArray()

        // Optional intent extras restrict the sweep to a single combination:
        //
        //   adb shell am start -n gh.ug.tomatoscan/.benchmark.BenchmarkActivity \
        //     --es model c1_int8_ptq.tflite --es delegate NNAPI
        //
        // Process isolation is the only reliable guard here. The TFLite
        // delegates have been observed to deadlock inside native code on this
        // device - intermittently, and on different delegates between runs -
        // and a JNI hang cannot be cancelled from Kotlin: withTimeoutOrNull
        // never fires because the blocked thread reaches no suspension point.
        // Running one combination per process means a hang costs that single
        // measurement, recoverable with `am force-stop`, instead of discarding
        // the whole suite and every result collected before it.
        val onlyModel = intent?.getStringExtra("model")
        val onlyDelegate = intent?.getStringExtra("delegate")

        val models = onlyModel?.let { listOf(it) }
            ?: assets.list("")!!.filter { it.endsWith(".tflite") }.sorted()
        val delegates = onlyDelegate
            ?.let { listOf(TomatoClassifier.DelegateType.valueOf(it)) }
            ?: listOf(
                TomatoClassifier.DelegateType.CPU,
                TomatoClassifier.DelegateType.NNAPI,
                TomatoClassifier.DelegateType.GPU
            )

        for (model in models) {
            for (delegate in delegates) {
                Log.i(TAG, "Benchmarking $model on $delegate")

                // Each combination runs under a watchdog. The GPU delegate has
                // been observed to hang indefinitely on this device - the
                // process drops to 0% CPU inside the native call and never
                // returns - which stalls the whole suite and loses every result
                // collected up to that point. A hang inside JNI cannot be
                // cancelled, so the combination is abandoned rather than
                // interrupted, and recorded as a timeout. That is itself a
                // reportable property of the delegate on this hardware.
                val entry = withTimeoutOrNull(PER_RUN_TIMEOUT_MS) {
                    runCatching {
                        TomatoClassifier(
                            this@BenchmarkActivity, model,
                            preferredDelegate = delegate
                        ).use { clf ->
                            System.gc()
                            val before = memoryKb()
                            val stats = clf.benchmark(bitmap, WARMUP, MEASURED)
                            val after = memoryKb()

                            JSONObject(stats.mapValues { it.value.toString() }).apply {
                                put("requested_delegate", delegate.name)
                                put("actual_delegate", clf.runtimeInfo.delegate)
                                put("peak_memory_kb", after)
                                put("memory_delta_kb", after - before)
                                put("thermal_status", thermalStatus())
                            }
                        }
                    }.getOrElse { e ->
                        JSONObject().apply {
                            put("model", model)
                            put("requested_delegate", delegate.name)
                            put("error", e.message ?: e::class.java.simpleName)
                        }
                    }
                } ?: JSONObject().apply {
                    put("model", model)
                    put("requested_delegate", delegate.name)
                    put("error", "timeout after ${PER_RUN_TIMEOUT_MS / 1000}s")
                    put("timed_out", true)
                }

                if (entry.optBoolean("timed_out")) {
                    Log.w(TAG, "TIMEOUT: $model on $delegate")
                }
                results.put(entry)
                delay(COOLDOWN_MS)   // enforced cool-down between runs
            }
        }

        val payload = JSONObject().apply {
            put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            put("soc", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else "unknown")
            put("android_sdk", Build.VERSION.SDK_INT)
            put("abi", Build.SUPPORTED_ABIS.joinToString(","))
            put("total_ram_mb", totalRamMb())
            put("warmup_runs", WARMUP)
            put("measured_runs", MEASURED)
            put("results", results)
        }

        // Single-combination runs get their own file so repeated launches
        // accumulate rather than overwrite; a full sweep keeps the device name.
        val suffix = if (onlyModel != null || onlyDelegate != null) {
            "_${onlyModel?.removeSuffix(".tflite") ?: "all"}_${onlyDelegate ?: "all"}"
        } else ""
        val name = "benchmark_${Build.MODEL.replace(' ', '_')}$suffix.json"

        // Internal storage first. On Android 11+ the external Android/data tree
        // is FUSE-mediated and unreadable by adb even through run-as, so a file
        // written only there cannot be retrieved. filesDir is readable with
        //   adb exec-out run-as gh.ug.tomatoscan cat files/<name>
        val internal = File(filesDir, name)
        internal.writeText(payload.toString(2))
        Log.i(TAG, "Benchmark written to ${internal.absolutePath}")

        // Best-effort copy to external storage for retrieval by file manager.
        runCatching {
            getExternalFilesDir(null)?.let { dir ->
                File(dir, name).writeText(payload.toString(2))
            }
        }.onFailure { Log.w(TAG, "External copy failed: ${it.message}") }

        Log.i(TAG, "BENCHMARK_SUITE_COMPLETE entries=${results.length()}")
    }

    private fun memoryKb(): Int =
        Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }.totalPss

    private fun totalRamMb(): Long {
        val info = android.app.ActivityManager.MemoryInfo()
        (getSystemService(ACTIVITY_SERVICE) as android.app.ActivityManager)
            .getMemoryInfo(info)
        return info.totalMem / (1024 * 1024)
    }

    private fun thermalStatus(): String =
        if (Build.VERSION.SDK_INT >= 29) {
            when ((getSystemService(POWER_SERVICE) as PowerManager).currentThermalStatus) {
                PowerManager.THERMAL_STATUS_NONE -> "none"
                PowerManager.THERMAL_STATUS_LIGHT -> "light"
                PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
                PowerManager.THERMAL_STATUS_SEVERE -> "severe"
                PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
                else -> "emergency/shutdown"
            }
        } else "unavailable"

    companion object {
        private const val TAG = "BenchmarkActivity"
        private const val TEST_IMAGE = "benchmark_leaf.jpg"
        private const val WARMUP = 10
        private const val MEASURED = 50
        private const val COOLDOWN_MS = 15_000L

        /** Generous relative to a working run (~20s); only a hang exceeds it. */
        private const val PER_RUN_TIMEOUT_MS = 120_000L
    }
}
