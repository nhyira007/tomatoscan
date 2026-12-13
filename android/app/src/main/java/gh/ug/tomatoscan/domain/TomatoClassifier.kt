package gh.ug.tomatoscan.domain

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Wraps a LiteRT (TensorFlow Lite) interpreter for tomato leaf disease
 * classification.
 *
 * Design points that correspond to the methodology in Chapter 3:
 *
 *  - Delegate selection is attempted in order (NNAPI -> GPU -> XNNPACK CPU) and
 *    the delegate that actually initialised is RECORDED. Cross-device latency
 *    differences are usually explained by delegate availability rather than raw
 *    compute, and a benchmark that does not record which delegate ran is not
 *    interpretable (Sec 3.7.3).
 *
 *  - Both float and int8 quantized models are handled. The input dtype is read
 *    from the model rather than assumed, so the same class serves all four
 *    experimental configurations.
 *
 *  - Inference is serialised with a lock. The interpreter is not thread-safe,
 *    and concurrent invoke() calls produce silent corruption rather than an
 *    exception.
 */
class TomatoClassifier(
    context: Context,
    private val modelAsset: String,
    labelAsset: String = "labels.txt",
    preferredDelegate: DelegateType = DelegateType.AUTO,
    private val numThreads: Int = 4
) : AutoCloseable {

    enum class DelegateType { AUTO, NNAPI, GPU, CPU }

    data class Prediction(val label: String, val confidence: Float, val index: Int)

    data class Result(
        val predictions: List<Prediction>,
        val inferenceTimeMs: Float,
        val isConfident: Boolean
    )

    /** Everything Chapter 4's benchmark table needs about how this ran. */
    data class RuntimeInfo(
        val modelAsset: String,
        val delegate: String,
        val inputDataType: String,
        val inputShape: List<Int>,
        val isQuantized: Boolean,
        val modelSizeBytes: Long,
        val loadTimeMs: Float,
        val numThreads: Int
    )

    private val lock = ReentrantLock()
    private var interpreter: Interpreter
    private var gpuDelegate: GpuDelegate? = null
    private var nnApiDelegate: NnApiDelegate? = null

    private val labels: List<String> = context.assets.open(labelAsset)
        .bufferedReader().useLines { it.filter(String::isNotBlank).toList() }

    val runtimeInfo: RuntimeInfo

    /** Below this top-1 probability the app abstains rather than guessing (Sec 3.7.4). */
    var confidenceThreshold: Float = DEFAULT_CONFIDENCE_THRESHOLD

    private val inputWidth: Int
    private val inputHeight: Int
    private val isQuantized: Boolean
    private val inputScale: Float
    private val inputZeroPoint: Int
    private val outputScale: Float
    private val outputZeroPoint: Int

    init {
        val loadStart = SystemClock.elapsedRealtimeNanos()
        val modelBuffer = loadModelFile(context, modelAsset)
        val modelSize = modelBuffer.capacity().toLong()

        var delegateUsed = "cpu-xnnpack"
        val options = Interpreter.Options().apply {
            setNumThreads(numThreads)
            setUseXNNPACK(true)
        }

        // --- Delegate selection with explicit fallback -----------------------
        if (preferredDelegate == DelegateType.AUTO || preferredDelegate == DelegateType.NNAPI) {
            runCatching {
                nnApiDelegate = NnApiDelegate()
                options.addDelegate(nnApiDelegate)
                delegateUsed = "nnapi"
            }.onFailure {
                Log.w(TAG, "NNAPI delegate unavailable: ${it.message}")
                nnApiDelegate = null
            }
        }

        if (nnApiDelegate == null &&
            (preferredDelegate == DelegateType.AUTO || preferredDelegate == DelegateType.GPU)
        ) {
            runCatching {
                if (CompatibilityList().isDelegateSupportedOnThisDevice) {
                    gpuDelegate = GpuDelegate(
                        CompatibilityList().bestOptionsForThisDevice
                    )
                    options.addDelegate(gpuDelegate)
                    delegateUsed = "gpu"
                }
            }.onFailure {
                Log.w(TAG, "GPU delegate unavailable: ${it.message}")
                gpuDelegate = null
            }
        }

        interpreter = try {
            Interpreter(modelBuffer, options)
        } catch (e: Exception) {
            // A delegate can accept construction and then fail at graph build
            // time - fall all the way back to plain CPU rather than crashing.
            Log.w(TAG, "Interpreter build failed with delegate; falling back to CPU", e)
            releaseDelegates()
            delegateUsed = "cpu-xnnpack (fallback)"
            Interpreter(modelBuffer, Interpreter.Options().apply {
                setNumThreads(numThreads)
                setUseXNNPACK(true)
            })
        }

        val inputTensor = interpreter.getInputTensor(0)
        val outputTensor = interpreter.getOutputTensor(0)
        val shape = inputTensor.shape()          // [1, H, W, 3]
        inputHeight = shape[1]
        inputWidth = shape[2]
        isQuantized = inputTensor.dataType() == org.tensorflow.lite.DataType.UINT8 ||
                inputTensor.dataType() == org.tensorflow.lite.DataType.INT8

        inputScale = inputTensor.quantizationParams().scale
        inputZeroPoint = inputTensor.quantizationParams().zeroPoint
        outputScale = outputTensor.quantizationParams().scale
        outputZeroPoint = outputTensor.quantizationParams().zeroPoint

        val loadMs = (SystemClock.elapsedRealtimeNanos() - loadStart) / 1_000_000f

        runtimeInfo = RuntimeInfo(
            modelAsset = modelAsset,
            delegate = delegateUsed,
            inputDataType = inputTensor.dataType().name,
            inputShape = shape.toList(),
            isQuantized = isQuantized,
            modelSizeBytes = modelSize,
            loadTimeMs = loadMs,
            numThreads = numThreads
        )

        require(labels.size == outputTensor.shape().last()) {
            "labels.txt has ${labels.size} entries but the model outputs " +
                "${outputTensor.shape().last()} classes. A mismatch here silently " +
                "mislabels every prediction - fix before benchmarking."
        }

        Log.i(TAG, "Loaded $modelAsset via $delegateUsed in ${loadMs}ms " +
            "(quantized=$isQuantized, input=${inputWidth}x$inputHeight)")
    }

    /**
     * Classify a bitmap already cropped to square. Preprocessing must match
     * src/data.py exactly (Sec 3.6) - see ImagePreprocessor.
     */
    fun classify(bitmap: Bitmap, topK: Int = 3): Result = lock.withLock {
        val input = ImagePreprocessor.toModelInput(
            bitmap = bitmap,
            width = inputWidth,
            height = inputHeight,
            quantized = isQuantized,
            scale = inputScale,
            zeroPoint = inputZeroPoint,
            normalization = normalizationFor(modelAsset)
        )

        val outputShape = interpreter.getOutputTensor(0).shape()
        val numClasses = outputShape.last()

        val start = SystemClock.elapsedRealtimeNanos()
        val probs: FloatArray
        if (isQuantized) {
            val raw = Array(1) { ByteArray(numClasses) }
            interpreter.run(input, raw)
            probs = FloatArray(numClasses) { i ->
                outputScale * ((raw[0][i].toInt()) - outputZeroPoint)
            }
        } else {
            val raw = Array(1) { FloatArray(numClasses) }
            interpreter.run(input, raw)
            probs = raw[0]
        }
        val elapsedMs = (SystemClock.elapsedRealtimeNanos() - start) / 1_000_000f

        val predictions = probs
            .mapIndexed { i, p -> Prediction(labels[i], p, i) }
            .sortedByDescending { it.confidence }
            .take(topK)

        Result(
            predictions = predictions,
            inferenceTimeMs = elapsedMs,
            isConfident = predictions.first().confidence >= confidenceThreshold
        )
    }

    /**
     * Benchmark harness for Sec 3.8.2. Returns latency percentiles rather than
     * a mean: a model with a 200ms median and a 900ms p95 feels broken to a
     * user, and a mean conceals that.
     */
    fun benchmark(bitmap: Bitmap, warmupRuns: Int = 10, measuredRuns: Int = 50):
        Map<String, Any> {
        repeat(warmupRuns) { classify(bitmap) }

        val timings = FloatArray(measuredRuns)
        repeat(measuredRuns) { i -> timings[i] = classify(bitmap).inferenceTimeMs }
        timings.sort()

        fun percentile(p: Double) = timings[
            (p * (timings.size - 1)).toInt().coerceIn(0, timings.size - 1)
        ]

        return mapOf(
            "model" to modelAsset,
            "delegate" to runtimeInfo.delegate,
            "quantized" to isQuantized,
            "threads" to numThreads,
            "warmup_runs" to warmupRuns,
            "measured_runs" to measuredRuns,
            "min_ms" to timings.first(),
            "median_ms" to percentile(0.50),
            "p90_ms" to percentile(0.90),
            "p95_ms" to percentile(0.95),
            "max_ms" to timings.last(),
            "mean_ms" to timings.average(),
            "model_size_bytes" to runtimeInfo.modelSizeBytes,
            "load_time_ms" to runtimeInfo.loadTimeMs
        )
    }

    override fun close() = lock.withLock {
        interpreter.close()
        releaseDelegates()
    }

    private fun releaseDelegates() {
        gpuDelegate?.close(); gpuDelegate = null
        nnApiDelegate?.close(); nnApiDelegate = null
    }

    private fun loadModelFile(context: Context, asset: String): MappedByteBuffer {
        context.assets.openFd(asset).use { fd ->
            FileInputStream(fd.fileDescriptor).use { stream ->
                return stream.channel.map(
                    FileChannel.MapMode.READ_ONLY,
                    fd.startOffset,
                    fd.declaredLength
                )
            }
        }
    }

    /**
     * Each backbone must receive the normalisation its ImageNet pretraining
     * used. ResNet50 uses Keras 'caffe' preprocessing (BGR, mean-subtracted);
     * EfficientNet-Lite0, as loaded from the KerasHub preset, uses ImageNet
     * mean/std standardisation; MobileNetV2 uses [-1, 1] scaling. Getting this
     * wrong produces an app that runs perfectly and predicts nonsense.
     *
     * Keyed on the asset filename, so the .tflite files must carry the
     * architecture in their name once more than one architecture ships.
     */
    private fun normalizationFor(asset: String): ImagePreprocessor.Normalization = when {
        asset.contains("resnet", ignoreCase = true) ->
            ImagePreprocessor.Normalization.CAFFE
        asset.contains("efficientnet", ignoreCase = true) ||
            asset.contains("lite0", ignoreCase = true) ->
            ImagePreprocessor.Normalization.IMAGENET
        else ->
            ImagePreprocessor.Normalization.SIGNED_UNIT
    }

    companion object {
        private const val TAG = "TomatoClassifier"
        const val DEFAULT_CONFIDENCE_THRESHOLD = 0.60f
    }
}
