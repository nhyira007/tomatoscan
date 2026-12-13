package gh.ug.tomatoscan.ui

import android.content.Context
import android.graphics.Color
import android.view.LayoutInflater
import androidx.core.content.ContextCompat
import com.google.android.material.bottomsheet.BottomSheetDialog
import gh.ug.tomatoscan.R
import gh.ug.tomatoscan.databinding.ItemBreakdownBinding
import gh.ug.tomatoscan.databinding.ItemHistoryBinding
import gh.ug.tomatoscan.databinding.SheetDiseaseDetailBinding
import gh.ug.tomatoscan.databinding.SheetHistoryBinding
import gh.ug.tomatoscan.domain.DiseaseInfo
import gh.ug.tomatoscan.domain.ScanHistory
import gh.ug.tomatoscan.domain.TomatoClassifier
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Bottom sheets for disease guidance and scan history.
 *
 * Plain BottomSheetDialog rather than DialogFragment: these are read-only
 * views with no state worth restoring across configuration change, and the
 * simpler form keeps the call sites obvious.
 */
object Sheets {

    fun showDiseaseDetail(
        context: Context,
        rawLabel: String,
        predictions: List<TomatoClassifier.Prediction>,
        displayNameOf: (String) -> String,
        severityColourOf: (String) -> Int
    ) {
        val binding = SheetDiseaseDetailBinding.inflate(LayoutInflater.from(context))
        val info = DiseaseInfo.forLabel(rawLabel)
        val severity = ContextCompat.getColor(context, severityColourOf(rawLabel))

        binding.sheetTitle.text = info.name
        binding.sheetCause.text = info.cause
        binding.sheetSpread.text = info.spreads

        binding.sheetUrgency.text = info.urgency.label.uppercase(Locale.getDefault())
        binding.sheetUrgency.setTextColor(urgencyColour(context, info.urgency))

        binding.sheetSymptoms.text = info.symptoms.joinToString("\n") { "•  $it" }
        binding.sheetActions.text = info.actions.joinToString("\n") { "•  $it" }
        binding.headSymptoms.setTextColor(severity)

        // Full ten-way breakdown: what the model considered, not just its answer.
        binding.breakdownContainer.removeAllViews()
        predictions.forEach { p ->
            val row = ItemBreakdownBinding.inflate(
                LayoutInflater.from(context), binding.breakdownContainer, false
            )
            row.rowName.text = displayNameOf(p.label)
            row.rowBar.progress = (p.confidence * 100).toInt()
            row.rowPct.text = "%.0f%%".format(p.confidence * 100)
            binding.breakdownContainer.addView(row.root)
        }

        BottomSheetDialog(context).apply {
            setContentView(binding.root)
            window?.setBackgroundDrawable(null)
            show()
        }
    }

    fun showHistory(
        context: Context,
        history: ScanHistory,
        severityColourOf: (String) -> Int
    ) {
        val binding = SheetHistoryBinding.inflate(LayoutInflater.from(context))
        val dialog = BottomSheetDialog(context)
        val fmt = SimpleDateFormat("d MMM, HH:mm", Locale.getDefault())

        fun populate() {
            val scans = history.all()
            binding.historyContainer.removeAllViews()
            binding.historyEmpty.visibility =
                if (scans.isEmpty()) android.view.View.VISIBLE else android.view.View.GONE
            binding.historyScroll.visibility =
                if (scans.isEmpty()) android.view.View.GONE else android.view.View.VISIBLE

            scans.forEach { scan ->
                val row = ItemHistoryBinding.inflate(
                    LayoutInflater.from(context), binding.historyContainer, false
                )
                row.histName.text = scan.displayName
                row.histMeta.text = buildString {
                    append(fmt.format(Date(scan.timestamp)))
                    append(" · ")
                    append("%.0f%%".format(scan.confidence * 100))
                    if (scan.fromGallery) append(" · gallery")
                }
                row.histSeverity.setBackgroundColor(
                    ContextCompat.getColor(context, severityColourOf(scan.rawLabel))
                )
                history.loadThumbnail(scan.thumbnailPath)?.let(row.histThumb::setImageBitmap)
                binding.historyContainer.addView(row.root)
            }
        }

        binding.clearHistory.setOnClickListener {
            history.clear()
            populate()
        }

        populate()
        dialog.setContentView(binding.root)
        dialog.window?.setBackgroundDrawable(null)
        dialog.show()
    }

    private fun urgencyColour(context: Context, urgency: DiseaseInfo.Urgency): Int =
        ContextCompat.getColor(
            context,
            when (urgency) {
                DiseaseInfo.Urgency.NONE -> R.color.sev_healthy
                DiseaseInfo.Urgency.MONITOR -> R.color.on_surface_variant
                DiseaseInfo.Urgency.SOON -> R.color.sev_moderate
                DiseaseInfo.Urgency.IMMEDIATE -> R.color.sev_severe
            }
        )

    @Suppress("unused")
    private val transparent = Color.TRANSPARENT
}
