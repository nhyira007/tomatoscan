package gh.ug.tomatoscan.ui

import android.Manifest
import android.animation.ObjectAnimator
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.view.HapticFeedbackConstants
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator
import android.widget.Toast
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.ColorRes
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import androidx.fragment.app.viewModels
import androidx.lifecycle.lifecycleScope
import gh.ug.tomatoscan.R
import gh.ug.tomatoscan.databinding.FragmentCameraBinding
import gh.ug.tomatoscan.domain.ImagePreprocessor
import gh.ug.tomatoscan.domain.ModelChoice
import gh.ug.tomatoscan.domain.ScanHistory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Live camera classification, plus a gallery path for photos taken earlier.
 *
 * Backpressure strategy is KEEP_ONLY_LATEST: frames arriving faster than
 * inference completes are DROPPED, not queued. Queuing would produce steadily
 * growing latency and a UI showing results for frames the user has already
 * moved past - the single most common defect in real-time classifier demos.
 */
class CameraFragment : Fragment() {

    private var _binding: FragmentCameraBinding? = null
    private val binding get() = _binding!!

    private val viewModel: ClassificationViewModel by viewModels()
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var history: ScanHistory

    /** Suppresses repeat haptics while the same diagnosis stays on screen. */
    private var lastHapticLabel: String? = null

    /** Last confident reading, kept so the detail sheet and Save can use it. */
    private var lastSuccess: ClassificationViewModel.UiState.Success? = null

    /** Frame behind the current reading, for the history thumbnail. */
    private var lastFrame: Bitmap? = null

    private var cardRevealed = false
    private var reticlePulsing = false

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> if (granted) startCamera() else showPermissionRationale() }

    private val pickImageLauncher = registerForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri -> uri?.let { loadStillImage(it) } }

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?, savedInstanceState: Bundle?
    ): View {
        _binding = FragmentCameraBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        cameraExecutor = Executors.newSingleThreadExecutor()
        history = ScanHistory(requireContext())

        val modelAsset = arguments?.getString(ARG_MODEL) ?: ModelChoice.INT8.asset
        viewModel.initialise(requireContext(), modelAsset)
        binding.modelBadge.text = ModelChoice.fromAsset(modelAsset).shortName

        if (ContextCompat.checkSelfPermission(requireContext(), Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) startCamera() else permissionLauncher.launch(Manifest.permission.CAMERA)

        viewLifecycleOwner.lifecycleScope.launch {
            viewModel.uiState.collectLatest { render(it) }
        }
        viewLifecycleOwner.lifecycleScope.launch {
            viewModel.stillImage.collectLatest { renderStill(it) }
        }

        binding.captureButton.setOnClickListener {
            it.performHapticFeedback(HapticFeedbackConstants.CONTEXT_CLICK)
            viewModel.freezeCurrentResult()
        }
        // Long-press saves, so a passing frame is never written by accident.
        binding.captureButton.setOnLongClickListener {
            it.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            saveCurrentScan()
            true
        }
        binding.galleryButton.setOnClickListener {
            pickImageLauncher.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
            )
        }
        binding.historyButton.setOnClickListener {
            Sheets.showHistory(requireContext(), history) { severityColourFor(it) }
        }
        binding.closeStillButton.setOnClickListener { viewModel.clearStill() }

        // The card is the affordance for guidance - the whole point of the app
        // is what comes after the disease name.
        binding.resultCard.setOnClickListener { openDetailSheet() }

        binding.backButton.setOnClickListener {
            parentFragmentManager.popBackStack()
        }

        // "Upload photo" on Home lands here and goes straight to the chooser.
        if (savedInstanceState == null && arguments?.getBoolean(ARG_OPEN_PICKER) == true) {
            pickImageLauncher.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
            )
        }
    }

    // ----------------------------------------------------------------------- //
    // Camera
    // ----------------------------------------------------------------------- //
    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(requireContext())
        providerFuture.addListener({
            val provider = providerFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.previewView.surfaceProvider)
            }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .build()
                .also { it.setAnalyzer(cameraExecutor, ::analyse) }

            try {
                provider.unbindAll()
                provider.bindToLifecycle(
                    viewLifecycleOwner, CameraSelector.DEFAULT_BACK_CAMERA,
                    preview, analysis
                )
            } catch (e: Exception) {
                Log.e(TAG, "Camera binding failed", e)
            }
        }, ContextCompat.getMainExecutor(requireContext()))
    }

    private fun analyse(proxy: ImageProxy) {
        try {
            // The analyzer keeps running while a gallery photo is under review.
            // Letting it touch lastFrame would mean saving whatever the lens
            // happens to see instead of the image actually being shown.
            if (viewModel.isReviewingStill) return

            val bitmap = ImagePreprocessor.centreCropSquare(
                ImagePreprocessor.imageProxyToBitmap(proxy)
            )
            lastFrame = bitmap
            viewModel.classify(bitmap)
        } catch (e: Exception) {
            Log.e(TAG, "Analysis failed", e)
        } finally {
            proxy.close()      // MUST close, or the pipeline stalls after ~3 frames
        }
    }

    // ----------------------------------------------------------------------- //
    // Gallery
    // ----------------------------------------------------------------------- //
    /**
     * Decode a picked image on the IO dispatcher, honouring its EXIF rotation,
     * then centre-crop square so the gallery path preprocesses identically to
     * the camera path. Any divergence between the two would make their accuracy
     * incomparable.
     */
    private fun loadStillImage(uri: Uri) {
        viewLifecycleOwner.lifecycleScope.launch {
            val bitmap: Bitmap? = withContext(Dispatchers.IO) {
                runCatching {
                    val resolver = requireContext().contentResolver
                    resolver.openInputStream(uri)!!.use { pixels ->
                        resolver.openInputStream(uri)!!.use { exif ->
                            ImagePreprocessor.centreCropSquare(
                                ImagePreprocessor.decodeWithExifOrientation(pixels, exif)
                            )
                        }
                    }
                }.onFailure { Log.e(TAG, "Could not decode picked image", it) }
                 .getOrNull()
            }

            if (bitmap == null) {
                binding.statusText.text = getString(R.string.could_not_open_image)
                binding.statusText.visibility = View.VISIBLE
            } else {
                viewModel.classifyStill(bitmap)
            }
        }
    }

    private fun renderStill(bitmap: Bitmap?) = with(binding) {
        if (bitmap == null) {
            stillImage.setImageDrawable(null)
            stillImage.visibility = View.GONE
            closeStillButton.visibility = View.GONE
            historyButton.visibility = View.VISIBLE
            captureButton.visibility = View.VISIBLE
            sourceBadge.visibility = View.GONE
        } else {
            lastFrame = bitmap
            stillImage.setImageBitmap(bitmap)
            stillImage.visibility = View.VISIBLE
            // Close and history share the same slot; close wins while reviewing.
            closeStillButton.visibility = View.VISIBLE
            historyButton.visibility = View.GONE
            // Freezing is meaningless on a still, but saving still is.
            captureButton.visibility = View.VISIBLE
            sourceBadge.text = getString(R.string.from_gallery)
            sourceBadge.visibility = View.VISIBLE
        }
    }

    /** Opens treatment guidance for the reading currently on screen. */
    private fun openDetailSheet() {
        val success = lastSuccess ?: return
        Sheets.showDiseaseDetail(
            context = requireContext(),
            rawLabel = success.result.predictions.first().label,
            predictions = success.result.predictions,
            displayNameOf = { it.displayName() },
            severityColourOf = { severityColourFor(it) }
        )
    }

    /**
     * Long-press on the shutter writes the current reading to history.
     * Only a confident reading is savable - there is no value in a record of
     * "Not sure", and none at all in a record of a wall.
     */
    private fun saveCurrentScan() {
        val success = lastSuccess
        val frame = lastFrame
        if (success == null || frame == null) return

        val top = success.result.predictions.first()
        history.add(
            rawLabel = top.label,
            displayName = top.label.displayName(),
            confidence = top.confidence,
            bitmap = frame,
            fromGallery = viewModel.isReviewingStill
        )
        Toast.makeText(requireContext(), R.string.saved_toast, Toast.LENGTH_SHORT).show()
    }

    // ----------------------------------------------------------------------- //
    // Rendering
    // ----------------------------------------------------------------------- //
    private fun render(state: ClassificationViewModel.UiState) = with(binding) {
        when (state) {
            is ClassificationViewModel.UiState.Loading -> {
                resultLabel.text = getString(R.string.app_name)
                showDetail(false)
                statusText.text = getString(R.string.loading_model)
                statusText.visibility = View.VISIBLE
                tint(R.color.sev_unknown)
                lastHapticLabel = null
            }

            is ClassificationViewModel.UiState.NoLeaf -> {
                // The model cannot say "not a leaf" - it has no such class - so
                // the gate answers on its behalf and no disease name is shown.
                resultLabel.text = getString(R.string.no_leaf_title)
                showDetail(false)
                statusText.text = getString(R.string.no_leaf_hint)
                statusText.visibility = View.VISIBLE
                tint(R.color.sev_unknown)
                pulseReticle(true)
                lastHapticLabel = null
            }

            is ClassificationViewModel.UiState.Uncertain -> {
                // A confident wrong diagnosis is worse than an admitted
                // uncertainty when the consequence is an agrochemical spray.
                resultLabel.text = getString(R.string.uncertain_result)
                showDetail(false)
                statusText.text = getString(R.string.uncertain_hint)
                statusText.visibility = View.VISIBLE
                tint(R.color.sev_unknown)
                lastHapticLabel = null
            }

            is ClassificationViewModel.UiState.Success -> {
                val top = state.result.predictions.first()
                val severity = colour(severityColourFor(top.label))

                resultLabel.text = top.label.displayName()
                showDetail(true)
                animateConfidence((top.confidence * 100).toInt())
                confidenceBar.progressTintList = ColorStateList.valueOf(severity)
                confidenceText.text = "%.0f%%".format(top.confidence * 100)
                severityBar.setBackgroundColor(severity)
                focusFrame.imageTintList = ColorStateList.valueOf(severity)

                runnerUpText.text = state.result.predictions
                    .drop(1).take(2)
                    .joinToString("\n") {
                        "%s   %.0f%%".format(it.label.displayName(), it.confidence * 100)
                    }

                // H is the normalised entropy of the full 10-class distribution:
                // low means the model committed, high means it hedged.
                latencyText.text = "%.0f ms · %s · H %.2f".format(
                    state.result.inferenceTimeMs, state.delegate, state.entropy
                )

                // Guidance text would contradict a confident reading.
                statusText.visibility = View.GONE

                lastSuccess = state
                adviceHint.visibility = View.VISIBLE
                revealCardOnce()
                pulseReticle(false)

                if (lastHapticLabel != top.label) {
                    root.performHapticFeedback(HapticFeedbackConstants.CONTEXT_CLICK)
                    lastHapticLabel = top.label
                }
            }

            is ClassificationViewModel.UiState.Error -> {
                resultLabel.text = getString(R.string.app_name)
                showDetail(false)
                statusText.text = state.message
                statusText.visibility = View.VISIBLE
                tint(R.color.sev_unknown)
            }
        }
    }

    /** Confidence, runner-ups and timing only make sense on a real diagnosis. */
    private fun showDetail(visible: Boolean) = with(binding) {
        val v = if (visible) View.VISIBLE else View.GONE
        confidenceRow.visibility = v
        runnerUpText.visibility = v
        latencyText.visibility = v
        if (!visible) {
            adviceHint.visibility = View.GONE
            lastSuccess = null
        }
    }

    private fun tint(@ColorRes id: Int) = with(binding) {
        val c = colour(id)
        severityBar.setBackgroundColor(c)
        focusFrame.imageTintList = ColorStateList.valueOf(colour(R.color.focus_frame))
        confidenceBar.progressTintList = ColorStateList.valueOf(c)
    }

    /**
     * Slide the card up the first time a reading lands, then leave it alone -
     * re-animating on every frame at 30fps would be unreadable.
     */
    private fun revealCardOnce() {
        if (cardRevealed) return
        cardRevealed = true
        binding.resultCard.apply {
            alpha = 0f
            translationY = 40f
            animate().alpha(1f).translationY(0f)
                .setDuration(280)
                .setInterpolator(DecelerateInterpolator())
                .start()
        }
    }

    /** Slow breathing pulse while hunting for a leaf; steady once found. */
    private fun pulseReticle(searching: Boolean) {
        val frame = binding.focusFrame
        if (searching == reticlePulsing) return
        reticlePulsing = searching

        frame.animate().cancel()
        if (searching) {
            fun breathe() {
                if (_binding == null || !reticlePulsing) return
                frame.animate().alpha(0.35f).setDuration(900)
                    .withEndAction {
                        if (_binding == null || !reticlePulsing) return@withEndAction
                        frame.animate().alpha(1f).setDuration(900)
                            .withEndAction { breathe() }.start()
                    }.start()
            }
            breathe()
        } else {
            frame.alpha = 1f
        }
    }

    /** Sweep rather than jump, so a changing reading is legible. */
    private fun animateConfidence(target: Int) {
        val bar = binding.confidenceBar
        ObjectAnimator.ofInt(bar, "progress", bar.progress, target).apply {
            duration = 260
            interpolator = DecelerateInterpolator()
        }.start()
    }

    private fun colour(@ColorRes id: Int) = ContextCompat.getColor(requireContext(), id)

    private fun showPermissionRationale() {
        binding.statusText.text = getString(R.string.camera_permission_needed)
        binding.statusText.visibility = View.VISIBLE
    }

    override fun onDestroyView() {
        super.onDestroyView()
        cameraExecutor.shutdown()
        _binding = null
    }

    companion object {
        private const val TAG = "CameraFragment"
        private const val ARG_OPEN_PICKER = "open_picker"
        private const val ARG_MODEL = "model_asset"

        /**
         * @param openPicker launch straight into the gallery chooser, for the
         *   "Upload photo" entry point on Home.
         * @param modelAsset which .tflite in assets/ to load, chosen on Home.
         */
        fun newInstance(openPicker: Boolean, modelAsset: String) = CameraFragment().apply {
            arguments = Bundle().apply {
                putBoolean(ARG_OPEN_PICKER, openPicker)
                putString(ARG_MODEL, modelAsset)
            }
        }
    }
}
