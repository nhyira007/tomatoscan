package gh.ug.tomatoscan.ui

import android.content.Context
import android.graphics.Bitmap
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import gh.ug.tomatoscan.domain.LeafGate
import gh.ug.tomatoscan.domain.TomatoClassifier
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class ClassificationViewModel : ViewModel() {

    sealed interface UiState {
        data object Loading : UiState

        /** Gate rejected the frame: nothing leaf-like in view. */
        data class NoLeaf(val greenFraction: Float) : UiState

        data class Success(
            val result: TomatoClassifier.Result,
            val delegate: String,
            val entropy: Float
        ) : UiState

        data class Uncertain(val topConfidence: Float) : UiState
        data class Error(val message: String) : UiState
    }

    private val _uiState = MutableStateFlow<UiState>(UiState.Loading)
    val uiState: StateFlow<UiState> = _uiState.asStateFlow()

    /** Non-null while a still image from the gallery is being reviewed. */
    private val _stillImage = MutableStateFlow<Bitmap?>(null)
    val stillImage: StateFlow<Bitmap?> = _stillImage.asStateFlow()

    private var classifier: TomatoClassifier? = null
    private var frozen = false

    val isFrozen: Boolean get() = frozen
    val isReviewingStill: Boolean get() = _stillImage.value != null

    fun initialise(context: Context, modelAsset: String) {
        if (classifier != null) return
        viewModelScope.launch(Dispatchers.IO) {
            runCatching {
                TomatoClassifier(context.applicationContext, modelAsset)
            }.onSuccess { classifier = it }
             .onFailure { _uiState.value = UiState.Error("Model load failed: ${it.message}") }
        }
    }

    /** Live camera path. Ignored while frozen or while reviewing a still. */
    fun classify(bitmap: Bitmap) {
        if (frozen || isReviewingStill) return
        val c = classifier ?: return
        viewModelScope.launch {
            _uiState.value = withContext(Dispatchers.Default) { evaluate(c, bitmap) }
        }
    }

    /** Gallery path: classify a picked image and hold it on screen. */
    fun classifyStill(bitmap: Bitmap) {
        val c = classifier ?: return
        _stillImage.value = bitmap
        frozen = false
        viewModelScope.launch {
            _uiState.value = withContext(Dispatchers.Default) { evaluate(c, bitmap) }
        }
    }

    fun clearStill() {
        _stillImage.value = null
        _uiState.value = UiState.NoLeaf(0f)
    }

    /**
     * Gate first, model second.
     *
     * Running the colour check before inference means an obviously non-leaf
     * frame costs no interpreter invocation, and - more importantly - there is
     * no path by which a disease name reaches the screen for input the model
     * was never meant to see.
     */
    private fun evaluate(c: TomatoClassifier, bitmap: Bitmap): UiState {
        val gate = LeafGate.assess(bitmap)
        if (!gate.looksLikeFoliage) return UiState.NoLeaf(gate.greenFraction)

        // Ask for every class, not the default top-3: entropy is only
        // meaningful over the full distribution. The UI trims for display.
        val result = c.classify(bitmap, topK = ALL_CLASSES)
        val probs = result.predictions.map { it.confidence }.toFloatArray()
        val entropy = LeafGate.normalisedEntropy(probs)

        return when {
            !result.isConfident -> UiState.Uncertain(result.predictions.first().confidence)
            LeafGate.entropyTooHigh(probs) ->
                UiState.Uncertain(result.predictions.first().confidence)
            else -> UiState.Success(result, c.runtimeInfo.delegate, entropy)
        }
    }

    fun freezeCurrentResult() { frozen = !frozen }

    private companion object {
        /** Larger than the class count; List.take() clamps to the real size. */
        const val ALL_CLASSES = 100
    }

    override fun onCleared() {
        classifier?.close()
        classifier = null
        super.onCleared()
    }
}
