# Referenced by the release buildType in app/build.gradle.kts.

# TensorFlow Lite / LiteRT uses JNI and reflection for delegates. Without these
# keeps, a minified release build loads the interpreter but silently fails to
# attach GPU/NNAPI delegates - which would make release latency numbers
# incomparable to debug ones.
-keep class org.tensorflow.lite.** { *; }
-keep class org.tensorflow.lite.gpu.** { *; }
-keep class org.tensorflow.lite.nnapi.** { *; }
-dontwarn org.tensorflow.lite.**

# Benchmark results are serialised through org.json
-keep class org.json.** { *; }
