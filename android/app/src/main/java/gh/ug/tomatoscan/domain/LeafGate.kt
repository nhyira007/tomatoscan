package gh.ug.tomatoscan.domain

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.ln

/**
 * Out-of-distribution gate: decides whether a frame plausibly contains foliage
 * BEFORE its classification is shown to the user.
 *
 * Why this exists (Sec 3.7.4). The classifier has ten classes and no "not a
 * leaf" class, so softmax forces all probability mass onto tomato diseases no
 * matter what the camera sees. Pointed at a wall, the deployed model reported
 * "Late Blight, 61%" - above the 0.60 abstention threshold, so the app would
 * have shown a confident diagnosis of a painted wall. For a tool whose output
 * may trigger an agrochemical spray, that is the failure mode that matters.
 *
 * What this is, honestly:
 *   A cheap colour-statistics heuristic, NOT a learned OOD detector. It is a
 *   deployment mitigation, and should be described as one. The principled
 *   fixes are (a) training with a background/negative class, or (b) a proper
 *   OOD score such as energy-based detection or Mahalanobis distance on
 *   penultimate features. Both need work beyond the current training pipeline.
 *
 * Known limitation, stated rather than hidden:
 *   The gate keys on foliage colour, so a severely necrotic, fully-browned leaf
 *   can be rejected as "not a leaf". That biases rejection towards the most
 *   advanced disease cases - the opposite of what you would want - which is
 *   exactly why a learned detector should replace it. Quantify this on the
 *   field set before claiming the gate is safe.
 */
object LeafGate {

    /** Fraction of foliage-coloured pixels below which we refuse to classify. */
    private const val MIN_GREEN_FRACTION = 0.18f

    /** Fallback for yellowed/chlorotic tissue that fails the green-dominance test. */
    private const val MIN_PLANT_HUE_FRACTION = 0.45f

    /** Above this normalised entropy the distribution is too flat to trust. */
    private const val MAX_NORMALISED_ENTROPY = 0.80f

    /** Sample every Nth pixel - full scans are wasted work at 30fps. */
    private const val STRIDE = 4

    data class Assessment(
        val looksLikeFoliage: Boolean,
        val greenFraction: Float,
        val plantHueFraction: Float,
        val meanSaturation: Float
    )

    /**
     * Colour-statistics pass over the bitmap. Runs before inference, so a
     * rejected frame costs no interpreter invocation at all.
     */
    fun assess(bitmap: Bitmap): Assessment {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        var green = 0
        var plantHue = 0
        var satSum = 0f
        var counted = 0

        val hsv = FloatArray(3)
        var i = 0
        while (i < pixels.size) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF

            Color.RGBToHSV(r, g, b, hsv)
            val hue = hsv[0]
            val sat = hsv[1]
            val value = hsv[2]

            satSum += sat
            counted++

            // Green-channel dominance: robust for foliage, fails for the
            // red>green>blue ordering of skin, wood, terracotta and most walls.
            if (g > r && g > b && sat >= 0.15f && value in 0.08f..0.98f) green++

            // Broader plant-tissue hue band, catching chlorotic yellowing.
            if (hue in 20f..170f && sat >= 0.20f && value in 0.10f..0.98f) plantHue++

            i += STRIDE
        }

        if (counted == 0) return Assessment(false, 0f, 0f, 0f)

        val greenFrac = green.toFloat() / counted
        val plantFrac = plantHue.toFloat() / counted
        val meanSat = satSum / counted

        val looks = greenFrac >= MIN_GREEN_FRACTION || plantFrac >= MIN_PLANT_HUE_FRACTION

        return Assessment(looks, greenFrac, plantFrac, meanSat)
    }

    /**
     * Shannon entropy of the softmax output, normalised to [0,1] by log(N).
     *
     * Near 0 means the model committed to one class; near 1 means it spread
     * mass across all ten, which is what genuinely unfamiliar input tends to
     * produce. Used as a second, model-side check alongside the colour gate,
     * because the two fail in different ways.
     */
    fun normalisedEntropy(probs: FloatArray): Float {
        if (probs.isEmpty()) return 1f
        var sum = 0f
        for (p in probs) if (p > 0f) sum += p
        if (sum <= 0f) return 1f

        var entropy = 0.0
        for (p in probs) {
            val q = p / sum
            if (q > 0f) entropy -= q * ln(q.toDouble())
        }
        return (entropy / ln(probs.size.toDouble())).toFloat()
    }

    fun entropyTooHigh(probs: FloatArray): Boolean =
        normalisedEntropy(probs) > MAX_NORMALISED_ENTROPY
}
