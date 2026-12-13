package gh.ug.tomatoscan.domain

/**
 * What to do about the thing we just identified.
 *
 * A classifier that names a disease and stops is not a decision aid - the
 * farmer already knew something was wrong with the leaf. The value is in what
 * follows the name, so each class carries symptoms to confirm against, an
 * urgency band, and concrete actions.
 *
 * Provenance of the text:
 *   The symptom descriptions and cultural recommendations were checked against
 *   published extension sources in December 2026.
 *
 * Scope of the advice, deliberately:
 *   Cultural and sanitary practice only - removal, spacing, irrigation, hygiene,
 *   rotation. Chemical advice is limited to a referral: every disease entry ends
 *   by pointing the farmer at the district MoFA extension officer and at
 *   EPA-registered products used according to the label. No product, rate or
 *   schedule is named here. Those depend on local registration, resistance
 *   status, pre-harvest intervals and what the farmer can actually buy, and
 *   getting them wrong causes real harm.
 *
 * Review status, stated plainly:
 *   NOT yet reviewed by an agronomist. The guidance is generic to tomato
 *   agronomy and is not specific to Ghanaian conditions, varieties or seasons.
 *   Before this reaches real users it should be reviewed by an agronomist at
 *   the University of Ghana and adapted - treat the current text as being of
 *   the right shape, not as validated extension material.
 */
object DiseaseInfo {

    enum class Urgency(val label: String) {
        NONE("Healthy"),
        MONITOR("Keep watching"),
        SOON("Act this week"),
        IMMEDIATE("Act now")
    }

    data class Entry(
        val name: String,
        val cause: String,
        val urgency: Urgency,
        val symptoms: List<String>,
        val actions: List<String>,
        val spreads: String
    )

    /**
     * Closing action on every disease entry, and the sole action on the
     * fallback entry.
     *
     * Held as one constant rather than retyped per entry so the nine entries
     * cannot drift apart: this is the only place in the app that touches the
     * subject of pesticides, and two slightly different versions of it would be
     * a licensing and safety problem, not a style problem.
     */
    private const val EXTENSION_REFERRAL =
        "If you think a spray is needed, ask the agricultural extension " +
        "officer at your district MoFA office. Use only pesticides " +
        "registered by the EPA and follow the label."

    private val HEALTHY = Entry(
        name = "Healthy",
        cause = "No disease signs detected in this leaf.",
        urgency = Urgency.NONE,
        symptoms = listOf(
            "Even green colour, no spots or mottling",
            "Leaf lies flat, edges not curled or puckered"
        ),
        actions = listOf(
            "Keep checking the lower, older leaves - most problems start there",
            "Water at the base rather than over the leaves",
            "Space and stake plants so air moves between them"
        ),
        spreads = "Nothing to contain."
    )

    private val ENTRIES: Map<String, Entry> = mapOf(
        "Bacterial_spot" to Entry(
            name = "Bacterial Spot",
            cause = "Xanthomonas bacteria.",
            urgency = Urgency.SOON,
            symptoms = listOf(
                "Small dark spots that look wet or greasy at first",
                "Spots may have a narrow yellow halo",
                "Worst after warm, rainy or very humid spells"
            ),
            actions = listOf(
                "Remove badly spotted leaves and take them off the plot",
                "Stop overhead watering - splashing water carries it plant to plant",
                "Do not handle or harvest while the plants are wet",
                "Use clean, certified seed next season and rotate away from tomato, pepper and eggplant",
                EXTENSION_REFERRAL
            ),
            spreads = "Fast in wet weather, by splashing water and by hands and tools."
        ),

        "Early_blight" to Entry(
            name = "Early Blight",
            cause = "Alternaria fungus.",
            urgency = Urgency.SOON,
            symptoms = listOf(
                "Dark brown spots with rings inside, like a target",
                "Yellowing around the spots",
                "Starts on the oldest, lowest leaves and climbs"
            ),
            actions = listOf(
                "Pick off affected lower leaves and remove them from the plot",
                "Mulch the soil so rain cannot splash spores upward",
                "Stake plants and thin crowded growth to help leaves dry",
                "Rotate out of tomato ground for at least two years",
                EXTENSION_REFERRAL
            ),
            spreads = "Steadily, from soil and old crop debris upward onto the plant."
        ),

        "Late_blight" to Entry(
            name = "Late Blight",
            cause = "Phytophthora infestans - a water mould, not a true fungus.",
            urgency = Urgency.IMMEDIATE,
            symptoms = listOf(
                "Large grey-green blotches that look water-soaked or greasy",
                "White fuzzy growth on the underside in humid weather",
                "Dark streaks on stems; fruit turns firm and brown"
            ),
            actions = listOf(
                "Act today - this is the disease that takes whole fields",
                "Pull out severely affected plants; burn or bury them deeply",
                "Do NOT compost the material and do not leave it at the field edge",
                "Warn neighbouring farmers - it moves between plots on the wind",
                EXTENSION_REFERRAL
            ),
            spreads = "Extremely fast. Cool, wet, humid weather can destroy a crop in days."
        ),

        "Leaf_Mold" to Entry(
            name = "Leaf Mold",
            cause = "Passalora fulva fungus.",
            urgency = Urgency.SOON,
            symptoms = listOf(
                "Pale yellow patches on the upper leaf surface",
                "Velvety olive-green to brown mould on the underside",
                "Common under cover, and wherever humidity stays high"
            ),
            actions = listOf(
                "Open up ventilation - this disease is driven by trapped humid air",
                "Widen spacing and prune lower leaves so air can move",
                "Water in the morning at the base, never in the evening",
                "Remove affected leaves and take them off the plot",
                EXTENSION_REFERRAL
            ),
            spreads = "Wherever humidity stays high, especially in enclosed growing."
        ),

        "Septoria_leaf_spot" to Entry(
            name = "Septoria Leaf Spot",
            cause = "Septoria lycopersici fungus.",
            urgency = Urgency.SOON,
            symptoms = listOf(
                "Many small round spots with dark edges and pale grey centres",
                "Tiny black dots visible in the centre of older spots",
                "Begins on the lowest leaves; heavy attack strips them"
            ),
            actions = listOf(
                "Strip the worst lower leaves and remove them from the field",
                "Mulch to block soil splash",
                "Water at the base only",
                "Clear all crop debris at the end of the season and rotate",
                EXTENSION_REFERRAL
            ),
            spreads = "By splashing water from infected soil and leaf litter."
        ),

        "Spider_mites" to Entry(
            name = "Spider Mites",
            cause = "Two-spotted spider mite - a pest, not a disease.",
            urgency = Urgency.SOON,
            symptoms = listOf(
                "Fine pale speckling or stippling across the leaf",
                "Leaves take on a dull bronze cast",
                "Fine webbing on the underside and between stems",
                "Worst in hot, dry, dusty conditions"
            ),
            actions = listOf(
                "Check leaf undersides - the mites themselves are barely visible",
                "Spray undersides forcefully with plain water to knock them off",
                "Raise humidity and settle dust around the plants",
                "Avoid broad-spectrum insecticides: they kill the predatory mites that control this pest and make outbreaks worse",
                EXTENSION_REFERRAL
            ),
            spreads = "Explosively in hot dry weather; carried on clothing and tools."
        ),

        "Target_Spot" to Entry(
            name = "Target Spot",
            cause = "Corynespora cassiicola fungus.",
            urgency = Urgency.SOON,
            symptoms = listOf(
                "Brown lesions with faint rings, often with a yellow edge",
                "Can reach stems and fruit, not just leaves",
                "Favoured by warm, wet, humid weather"
            ),
            actions = listOf(
                "Remove affected leaves and fruit from the plot",
                "Improve spacing and airflow between plants",
                "Clear crop debris thoroughly after harvest",
                "Rotate away from tomato ground",
                EXTENSION_REFERRAL
            ),
            spreads = "In warm humid weather, from debris and by splash."
        ),

        "mosaic_virus" to Entry(
            name = "Mosaic Virus",
            cause = "Tomato mosaic virus. There is no cure once a plant is infected.",
            urgency = Urgency.IMMEDIATE,
            symptoms = listOf(
                "Light and dark green mottling across the leaf",
                "Leaves narrow, puckered or fern-like",
                "Plant stunted; fruit may be blotchy inside"
            ),
            actions = listOf(
                "Remove infected plants - they will not recover and act as a source",
                "Wash hands and disinfect tools before touching healthy plants",
                "Do not use tobacco near the plot, and wash hands after if you do - the related tobacco virus transmits this way",
                "Choose resistant varieties and clean seed next season",
                EXTENSION_REFERRAL
            ),
            spreads = "By touch: hands, tools, clothing. Extremely stable and long-lived on surfaces."
        ),

        "Yellow_Leaf_Curl" to Entry(
            name = "Yellow Leaf Curl Virus",
            cause = "TYLCV, carried by whitefly. There is no cure once a plant is infected.",
            urgency = Urgency.IMMEDIATE,
            symptoms = listOf(
                "Leaves curl upward and inward, cupping like a spoon",
                "Yellow leaf margins, leaves smaller than normal",
                "Plant badly stunted; flowers drop and fruit does not set"
            ),
            actions = listOf(
                "Remove infected plants - they feed the whitefly that spreads it further",
                "Control whitefly: check leaf undersides, consider yellow sticky traps",
                "Reflective or silver mulch deters whitefly landing",
                "Plant resistant varieties - the most effective long-term control",
                EXTENSION_REFERRAL
            ),
            spreads = "By whitefly. A few whiteflies can spread it quickly through a field."
        )
    )

    /** Look up by RAW model label, so a config change surfaces as a miss. */
    fun forLabel(rawLabel: String): Entry {
        if (rawLabel.endsWith("healthy", ignoreCase = true)) return HEALTHY
        return ENTRIES.entries.firstOrNull { rawLabel.contains(it.key) }?.value
            ?: Entry(
                name = rawLabel.removePrefix("Tomato___").replace('_', ' '),
                cause = "No guidance recorded for this class.",
                urgency = Urgency.MONITOR,
                symptoms = emptyList(),
                actions = listOf(EXTENSION_REFERRAL),
                spreads = "Unknown."
            )
    }
}
