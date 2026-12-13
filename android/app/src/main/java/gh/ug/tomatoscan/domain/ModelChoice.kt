package gh.ug.tomatoscan.domain

import android.content.Context

/**
 * The .tflite variants shipped in assets, and the measured numbers behind them.
 *
 * Exposing the choice at runtime turns the compression study into something
 * demonstrable: switch from INT8 to FP32 in front of an examiner and the model
 * size, the latency readout and the delegate all change on screen. That is a
 * far stronger account of the accuracy-for-size trade than a table.
 *
 * Accuracy figures are from src/evaluate.py on the held-out test split
 * (2,398 images, mobilenetv2 seed 42) - measured on the .tflite artefacts
 * themselves, not on the parent Keras model.
 */
enum class ModelChoice(
    val asset: String,
    val shortName: String,
    val sizeLabel: String,
    val accuracyLabel: String
) {
    INT8(
        asset = "c1_int8_ptq.tflite",
        shortName = "INT8",
        sizeLabel = "2.6 MB",
        accuracyLabel = "95.1%"
    ),
    FP32(
        asset = "c0_fp32.tflite",
        shortName = "FP32",
        sizeLabel = "8.5 MB",
        accuracyLabel = "96.3%"
    );

    companion object {
        private const val PREFS = "tomatoscan"
        private const val KEY = "model_choice"

        fun saved(context: Context): ModelChoice {
            val name = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .getString(KEY, INT8.name)
            return entries.firstOrNull { it.name == name } ?: INT8
        }

        fun save(context: Context, choice: ModelChoice) {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit().putString(KEY, choice.name).apply()
        }

        fun fromAsset(asset: String): ModelChoice =
            entries.firstOrNull { it.asset == asset } ?: INT8
    }
}
