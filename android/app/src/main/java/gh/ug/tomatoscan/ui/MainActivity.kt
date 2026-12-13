package gh.ug.tomatoscan.ui

import android.os.Bundle
import android.os.SystemClock
import android.view.animation.AccelerateInterpolator
import androidx.appcompat.app.AppCompatActivity
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import gh.ug.tomatoscan.R

/**
 * Single-activity host, referenced as `.ui.MainActivity` in AndroidManifest.xml.
 *
 * Home is the entry point rather than the camera: opening straight into a live
 * viewfinder gives the user no idea what the app identifies or what it will do
 * with the answer. Camera is pushed onto the back stack from there, so the
 * system back gesture returns Home without extra handling.
 */
class MainActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        // Must precede super.onCreate: it swaps the launch theme for the app
        // theme, and the framework reads that during attach.
        val splash = installSplashScreen()

        // The icon animation is ~900ms but the process is ready far sooner, so
        // without a hold the splash is gone before it has been seen. Keep the
        // window until the animation has had time to play.
        val start = SystemClock.uptimeMillis()
        splash.setKeepOnScreenCondition {
            SystemClock.uptimeMillis() - start < SPLASH_HOLD_MS
        }

        // Hand off with a rise-and-fade rather than an abrupt cut.
        splash.setOnExitAnimationListener { provider ->
            provider.iconView.animate()
                .alpha(0f)
                .scaleX(1.35f)
                .scaleY(1.35f)
                .setDuration(420)
                .setInterpolator(AccelerateInterpolator())
                .start()

            provider.view.animate()
                .alpha(0f)
                .setDuration(420)
                .withEndAction { provider.remove() }
                .start()
        }

        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        if (savedInstanceState == null) {
            supportFragmentManager.beginTransaction()
                .replace(R.id.fragmentContainer, HomeFragment())
                .commit()
        }
    }

    private companion object {
        /** Long enough for the mark to draw and settle before handing off. */
        const val SPLASH_HOLD_MS = 1150L
    }
}
