package gh.ug.tomatoscan.domain

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * On-device record of past scans.
 *
 * Why it exists: a single reading tells a farmer what is on one leaf today.
 * A record tells them whether it is spreading, which is the question that
 * actually drives a decision.
 *
 * Storage is a JSON index plus JPEG thumbnails in the app's private directory.
 * Room is in the dependency list and would be the conventional choice, but it
 * needs an annotation processor that this module is not configured for; for a
 * capped, append-mostly list this is fewer moving parts and no build risk.
 *
 * Everything stays in internal storage. Nothing is uploaded - the app holds no
 * INTERNET permission and so is incapable of it.
 */
class ScanHistory(context: Context) {

    data class Scan(
        val id: Long,
        val rawLabel: String,
        val displayName: String,
        val confidence: Float,
        val timestamp: Long,
        val thumbnailPath: String,
        val fromGallery: Boolean
    )

    private val dir = File(context.filesDir, "scans").apply { mkdirs() }
    private val index = File(dir, "index.json")

    fun all(): List<Scan> {
        if (!index.exists()) return emptyList()
        return runCatching {
            val arr = JSONArray(index.readText())
            (0 until arr.length()).map { i ->
                val o = arr.getJSONObject(i)
                Scan(
                    id = o.getLong("id"),
                    rawLabel = o.getString("rawLabel"),
                    displayName = o.getString("displayName"),
                    confidence = o.getDouble("confidence").toFloat(),
                    timestamp = o.getLong("timestamp"),
                    thumbnailPath = o.getString("thumbnailPath"),
                    fromGallery = o.optBoolean("fromGallery", false)
                )
            }.sortedByDescending { it.timestamp }
        }.onFailure { Log.e(TAG, "History index unreadable", it) }
            .getOrDefault(emptyList())
    }

    /**
     * Save a scan. The bitmap is downscaled to a thumbnail first - storing full
     * frames would fill the device after a few hundred scans.
     */
    fun add(
        rawLabel: String,
        displayName: String,
        confidence: Float,
        bitmap: Bitmap,
        fromGallery: Boolean
    ): Scan? = runCatching {
        val id = System.currentTimeMillis()
        val thumb = File(dir, "$id.jpg")
        Bitmap.createScaledBitmap(bitmap, THUMB_PX, THUMB_PX, true).also { scaled ->
            thumb.outputStream().use { scaled.compress(Bitmap.CompressFormat.JPEG, 80, it) }
        }

        val scan = Scan(id, rawLabel, displayName, confidence, id, thumb.absolutePath, fromGallery)
        val kept = (listOf(scan) + all()).take(MAX_ENTRIES)
        writeIndex(kept)
        pruneOrphanThumbnails(kept)
        scan
    }.onFailure { Log.e(TAG, "Could not save scan", it) }.getOrNull()

    fun clear() {
        runCatching {
            dir.listFiles()?.forEach { it.delete() }
            dir.mkdirs()
        }.onFailure { Log.e(TAG, "Could not clear history", it) }
    }

    fun loadThumbnail(path: String): Bitmap? =
        runCatching { BitmapFactory.decodeFile(path) }.getOrNull()

    private fun writeIndex(scans: List<Scan>) {
        val arr = JSONArray()
        scans.forEach { s ->
            arr.put(JSONObject().apply {
                put("id", s.id)
                put("rawLabel", s.rawLabel)
                put("displayName", s.displayName)
                put("confidence", s.confidence.toDouble())
                put("timestamp", s.timestamp)
                put("thumbnailPath", s.thumbnailPath)
                put("fromGallery", s.fromGallery)
            })
        }
        index.writeText(arr.toString())
    }

    /** Drop thumbnails whose entry fell off the end of the capped list. */
    private fun pruneOrphanThumbnails(kept: List<Scan>) {
        val live = kept.map { it.thumbnailPath }.toSet()
        dir.listFiles()
            ?.filter { it.name.endsWith(".jpg") && it.absolutePath !in live }
            ?.forEach { it.delete() }
    }

    private companion object {
        const val TAG = "ScanHistory"
        const val MAX_ENTRIES = 200
        const val THUMB_PX = 160
    }
}
