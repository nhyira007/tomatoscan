package gh.ug.tomatoscan.ui

import android.content.res.ColorStateList
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import com.google.android.material.chip.Chip
import gh.ug.tomatoscan.R
import gh.ug.tomatoscan.databinding.FragmentHomeBinding
import gh.ug.tomatoscan.databinding.ItemRecentBinding
import gh.ug.tomatoscan.domain.ModelChoice
import gh.ug.tomatoscan.domain.ScanHistory
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Landing screen.
 *
 * Establishes what the app is before handing the user a live camera, and puts
 * saved scans where they are visible - a single reading says what is on one
 * leaf today, the run of readings says whether it is spreading.
 */
class HomeFragment : Fragment() {

    private var _binding: FragmentHomeBinding? = null
    private val binding get() = _binding!!

    private lateinit var history: ScanHistory

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?, savedInstanceState: Bundle?
    ): View {
        _binding = FragmentHomeBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        history = ScanHistory(requireContext())

        binding.scanCard.setOnClickListener {
            open(CameraFragment.newInstance(false, currentModel().asset))
        }
        binding.uploadCard.setOnClickListener {
            open(CameraFragment.newInstance(true, currentModel().asset))
        }
        binding.historyCard.setOnClickListener {
            Sheets.showHistory(requireContext(), history) { severityColourFor(it) }
        }

        setUpModelToggle()
        populateCoverage()
        animateEntrance()
    }

    private fun currentModel() = ModelChoice.saved(requireContext())

    private fun setUpModelToggle() {
        val current = currentModel()
        binding.modelToggle.check(
            if (current == ModelChoice.INT8) R.id.modelInt8 else R.id.modelFp32
        )
        renderModelInfo(current)

        binding.modelToggle.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            val choice =
                if (checkedId == R.id.modelFp32) ModelChoice.FP32 else ModelChoice.INT8
            ModelChoice.save(requireContext(), choice)
            renderModelInfo(choice)
        }
    }

    private fun renderModelInfo(choice: ModelChoice) {
        binding.modelInfo.text = getString(
            R.string.home_model_body,
            choice.shortName, choice.sizeLabel, choice.accuracyLabel
        )
    }

    /** Staggered rise so the screen assembles rather than appearing at once. */
    private fun animateEntrance() {
        val targets = listOf(
            binding.scanCard, binding.uploadCard, binding.historyCard
        )
        targets.forEachIndexed { i, view ->
            view.alpha = 0f
            view.translationY = 28f
            view.animate()
                .alpha(1f)
                .translationY(0f)
                .setStartDelay(70L * i)
                .setDuration(300)
                .setInterpolator(DecelerateInterpolator())
                .start()
        }
    }

    /**
     * The ten classes, read from the same labels.txt the interpreter loads, so
     * this list cannot drift out of step with what the model actually predicts.
     */
    private fun populateCoverage() {
        val labels = runCatching {
            requireContext().assets.open("labels.txt")
                .bufferedReader().useLines { lines ->
                    lines.filter(String::isNotBlank).toList()
                }
        }.getOrDefault(emptyList())

        binding.coverageGroup.removeAllViews()
        labels.forEach { raw ->
            val chip = Chip(requireContext()).apply {
                text = raw.displayName()
                isClickable = false
                isCheckable = false
                setTextColor(ContextCompat.getColor(requireContext(), R.color.on_surface_variant))
                chipBackgroundColor = ColorStateList.valueOf(
                    ContextCompat.getColor(requireContext(), R.color.surface_card)
                )
                chipStrokeWidth = 1f
                chipStrokeColor = ColorStateList.valueOf(
                    ContextCompat.getColor(requireContext(), severityColourFor(raw))
                )
                textSize = 12f
                chipStartPadding = 10f
                chipEndPadding = 10f
            }
            binding.coverageGroup.addView(chip)
        }
    }

    override fun onResume() {
        super.onResume()
        // Rebuilt on every return so a scan saved moments ago is already here.
        populateRecent()
    }

    private fun populateRecent() {
        val scans = history.all()
        binding.historyCount.text = resources.getQuantityString(
            R.plurals.saved_count, scans.size, scans.size
        )

        val empty = scans.isEmpty()
        binding.recentEmpty.visibility = if (empty) View.VISIBLE else View.GONE
        binding.recentScroll.visibility = if (empty) View.GONE else View.VISIBLE
        binding.recentHead.visibility = if (empty) View.GONE else View.VISIBLE

        binding.recentContainer.removeAllViews()
        val fmt = SimpleDateFormat("d MMM", Locale.getDefault())
        scans.take(12).forEach { scan ->
            val row = ItemRecentBinding.inflate(
                layoutInflater, binding.recentContainer, false
            )
            row.recentName.text = scan.displayName
            row.recentMeta.text = "%s · %.0f%%".format(
                fmt.format(Date(scan.timestamp)), scan.confidence * 100
            )
            row.recentSeverity.setBackgroundColor(
                ContextCompat.getColor(requireContext(), severityColourFor(scan.rawLabel))
            )
            history.loadThumbnail(scan.thumbnailPath)?.let(row.recentThumb::setImageBitmap)
            binding.recentContainer.addView(row.root)
        }
    }

    private fun open(fragment: Fragment) {
        parentFragmentManager.beginTransaction()
            .setCustomAnimations(
                android.R.anim.fade_in, android.R.anim.fade_out,
                android.R.anim.fade_in, android.R.anim.fade_out
            )
            .replace(R.id.fragmentContainer, fragment)
            .addToBackStack(null)
            .commit()
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }
}

/**
 * Shared severity banding. Green / amber / magenta-red stays distinguishable
 * under red-green colour blindness, and the written disease name always carries
 * the same information, so colour is never load-bearing on its own.
 */
internal fun severityColourFor(rawLabel: String): Int = when {
    rawLabel.endsWith("healthy", ignoreCase = true) -> R.color.sev_healthy
    rawLabel.contains("Late_blight") ||
        rawLabel.contains("mosaic_virus") ||
        rawLabel.contains("Yellow_Leaf_Curl") -> R.color.sev_severe
    else -> R.color.sev_moderate
}

/**
 * PlantVillage class directories are verbose ("Tomato___Spider_mites_Two-
 * spotted_spider_mite"). Shorten to what an extension officer would say,
 * keyed on the raw label so a config change surfaces as an unmapped name
 * rather than a silently wrong one.
 */
internal fun String.displayName(): String = when {
    endsWith("healthy", ignoreCase = true) -> "Healthy"
    contains("Bacterial_spot") -> "Bacterial Spot"
    contains("Early_blight") -> "Early Blight"
    contains("Late_blight") -> "Late Blight"
    contains("Leaf_Mold") -> "Leaf Mold"
    contains("Septoria_leaf_spot") -> "Septoria Leaf Spot"
    contains("Spider_mites") -> "Spider Mites"
    contains("Target_Spot") -> "Target Spot"
    contains("mosaic_virus") -> "Mosaic Virus"
    contains("Yellow_Leaf_Curl") -> "Yellow Leaf Curl Virus"
    else -> removePrefix("Tomato___").replace('_', ' ')
}
