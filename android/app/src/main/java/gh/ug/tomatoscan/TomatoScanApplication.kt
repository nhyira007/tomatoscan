package gh.ug.tomatoscan

import android.app.Application

/**
 * Application entry point, referenced as `.TomatoScanApplication` in
 * AndroidManifest.xml.
 *
 * Deliberately minimal: the classifier is owned by ClassificationViewModel so
 * that its lifetime is tied to a screen rather than the process, and the native
 * interpreter plus any hardware delegate are released in onCleared(). Holding a
 * single Interpreter for the whole process lifetime is a common cause of
 * accelerator handles leaking across configuration changes.
 */
class TomatoScanApplication : Application()
