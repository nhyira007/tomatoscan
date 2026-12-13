// app/build.gradle.kts  -- module-level Gradle configuration

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "gh.ug.tomatoscan"
    compileSdk = 34

    defaultConfig {
        applicationId = "gh.ug.tomatoscan"
        minSdk = 24          // covers the low-end devices in the study
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug { isMinifyEnabled = false }
    }

    // CRITICAL: without this, the Android build tool compresses .tflite assets
    // and the interpreter cannot memory-map them. The app then either crashes
    // on load or silently falls back to a slow copy path, corrupting your
    // latency measurements.
    androidResources { noCompress += "tflite" }

    buildFeatures { viewBinding = true }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    // --- LiteRT / TensorFlow Lite -------------------------------------------
    // Check https://ai.google.dev/edge/litert for current coordinates before
    // pinning; the package was rebranded from TensorFlow Lite to LiteRT and
    // artefact names are still settling. Record the exact version you used in
    // Chapter 3 Sec 3.3.2.
    implementation("org.tensorflow:tensorflow-lite:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-gpu:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-gpu-api:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-support:0.4.4")

    // --- CameraX ------------------------------------------------------------
    val camerax = "1.3.4"
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")

    // --- AndroidX -----------------------------------------------------------
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.core:core-splashscreen:1.0.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    // fragment_camera.xml uses ConstraintLayout as its root; without this the
    // layout fails to inflate at build time.
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")
    implementation("androidx.activity:activity-ktx:1.9.1")
    implementation("androidx.fragment:fragment-ktx:1.8.2")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.8.4")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.4")
    implementation("com.google.android.material:material:1.12.0")

    // --- Room (local diagnosis history) -------------------------------------
    implementation("androidx.room:room-runtime:2.6.1")
    implementation("androidx.room:room-ktx:2.6.1")

    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
}
