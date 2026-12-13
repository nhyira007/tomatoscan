package gh.ug.tomatoscan.domain

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import androidx.exifinterface.media.ExifInterface
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Image preprocessing for on-device inference.
 *
 * This file is the single most likely place for a silent accuracy bug. Every
 * operation here must match src/data.py exactly:
 *
 *   Python:  resize bilinear to 224x224  ->  normalise per architecture
 *   Kotlin:  centre-crop square -> Bitmap.createScaledBitmap(filter=true)
 *            -> same normalisation
 *
 * Sec 3.6 requires that you verify this equivalence numerically before
 * benchmarking, by running the same images through both paths and comparing
 * predictions. Do not skip that step: a normalisation mismatch typically costs
 * 20-40 accuracy points and looks exactly like "the model just doesn't work
 * on phones".
 */
object ImagePreprocessor {

    enum class Normalization {
        /** x / 127.5 - 1.0  -> MobileNetV2 */
        SIGNED_UNIT,

        /** BGR channel order, ImageNet mean subtracted, no scaling -> Keras ResNet50 */
        CAFFE,

        /**
         * (x/255 - mean) / std with ImageNet statistics -> EfficientNet-Lite0.
         *
         * NOT interchangeable with SIGNED_UNIT. The KerasHub checkpoint used
         * for that backbone declares these statistics in its own preprocessor
         * configuration, and src/data.py applies them during training. Using
         * SIGNED_UNIT here would produce an app that runs and misclassifies.
         */
        IMAGENET,

        /** x / 255.0 -> only if you trained with plain rescaling */
        UNIT
    }

    private val CAFFE_MEAN_BGR = floatArrayOf(103.939f, 116.779f, 123.68f)

    // ImageNet channel statistics in 0-255 units, matching IMAGENET_MEAN and
    // IMAGENET_STD in src/data.py.
    private val IMAGENET_MEAN_RGB = floatArrayOf(0.485f * 255f, 0.456f * 255f, 0.406f * 255f)
    private val IMAGENET_STD_RGB = floatArrayOf(0.229f * 255f, 0.224f * 255f, 0.225f * 255f)

    /**
     * Convert a bitmap to the interpreter's expected input buffer.
     *
     * @param quantized true for int8/uint8 models; the float value is then
     *        requantized with the model's own input scale and zero point,
     *        exactly as the TFLite converter defined them.
     */
    fun toModelInput(
        bitmap: Bitmap,
        width: Int,
        height: Int,
        quantized: Boolean,
        scale: Float,
        zeroPoint: Int,
        normalization: Normalization
    ): ByteBuffer {
        val resized = if (bitmap.width != width || bitmap.height != height) {
            Bitmap.createScaledBitmap(bitmap, width, height, /* filter = */ true)
        } else bitmap

        val bytesPerChannel = if (quantized) 1 else 4
        val buffer = ByteBuffer
            .allocateDirect(width * height * 3 * bytesPerChannel)
            .order(ByteOrder.nativeOrder())

        val pixels = IntArray(width * height)
        resized.getPixels(pixels, 0, width, 0, 0, width, height)

        for (pixel in pixels) {
            val r = ((pixel shr 16) and 0xFF).toFloat()
            val g = ((pixel shr 8) and 0xFF).toFloat()
            val b = (pixel and 0xFF).toFloat()

            val values: FloatArray = when (normalization) {
                Normalization.SIGNED_UNIT -> floatArrayOf(
                    r / 127.5f - 1f, g / 127.5f - 1f, b / 127.5f - 1f
                )
                Normalization.UNIT -> floatArrayOf(r / 255f, g / 255f, b / 255f)
                Normalization.IMAGENET -> floatArrayOf(
                    (r - IMAGENET_MEAN_RGB[0]) / IMAGENET_STD_RGB[0],
                    (g - IMAGENET_MEAN_RGB[1]) / IMAGENET_STD_RGB[1],
                    (b - IMAGENET_MEAN_RGB[2]) / IMAGENET_STD_RGB[2]
                )
                Normalization.CAFFE -> floatArrayOf(
                    b - CAFFE_MEAN_BGR[0],   // note: BGR order, deliberately
                    g - CAFFE_MEAN_BGR[1],
                    r - CAFFE_MEAN_BGR[2]
                )
            }

            if (quantized) {
                for (v in values) {
                    val q = Math.round(v / scale) + zeroPoint
                    buffer.put(q.coerceIn(-128, 127).toByte())
                }
            } else {
                for (v in values) buffer.putFloat(v)
            }
        }

        buffer.rewind()
        return buffer
    }

    /** Centre-crop to a square, so resizing does not distort leaf aspect ratio. */
    fun centreCropSquare(bitmap: Bitmap): Bitmap {
        val side = minOf(bitmap.width, bitmap.height)
        val x = (bitmap.width - side) / 2
        val y = (bitmap.height - side) / 2
        return Bitmap.createBitmap(bitmap, x, y, side, side)
    }

    /**
     * Convert a CameraX YUV_420_888 frame to an upright RGB bitmap.
     *
     * Rotation is applied from imageInfo.rotationDegrees. Skipping this is a
     * classic bug: the model then sees every frame rotated 90 degrees, accuracy
     * drops sharply, and nothing in the UI reveals why.
     */
    fun imageProxyToBitmap(image: ImageProxy): Bitmap {
        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer

        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()

        val nv21 = ByteArray(ySize + uSize + vSize)
        yBuffer.get(nv21, 0, ySize)
        vBuffer.get(nv21, ySize, vSize)          // NV21 is Y, then V, then U
        uBuffer.get(nv21, ySize + vSize, uSize)

        val yuv = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
        val out = ByteArrayOutputStream()
        yuv.compressToJpeg(Rect(0, 0, image.width, image.height), 95, out)
        val bytes = out.toByteArray()

        val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        val rotation = image.imageInfo.rotationDegrees
        return if (rotation != 0) rotate(bitmap, rotation.toFloat()) else bitmap
    }

    /** Decode a gallery image, honouring its EXIF orientation tag. */
    fun decodeWithExifOrientation(stream: InputStream, exifStream: InputStream): Bitmap {
        val bitmap = BitmapFactory.decodeStream(stream)
        val exif = ExifInterface(exifStream)
        val degrees = when (
            exif.getAttributeInt(
                ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
            )
        ) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        return if (degrees != 0f) rotate(bitmap, degrees) else bitmap
    }

    private fun rotate(bitmap: Bitmap, degrees: Float): Bitmap {
        val matrix = Matrix().apply { postRotate(degrees) }
        return Bitmap.createBitmap(
            bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
        )
    }
}
