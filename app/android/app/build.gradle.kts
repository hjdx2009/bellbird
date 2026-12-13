import java.io.File
import java.io.FileInputStream
import java.util.Properties

plugins {
    id("com.android.application")
    id("dev.flutter.flutter-gradle-plugin")
}

val keystorePropertiesFile = rootProject.file("key.properties")
val keystoreProperties = Properties()
val hasReleaseKeystore = keystorePropertiesFile.exists()
if (hasReleaseKeystore) {
    FileInputStream(keystorePropertiesFile).use { keystoreProperties.load(it) }
}

android {
    namespace = "io.bellbird.tts"
    compileSdk = 35

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        applicationId = "io.bellbird.tts"
        minSdk = 28
        targetSdk = 35
        versionCode = flutter.versionCode
        versionName = flutter.versionName

        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    androidResources {
        // Store built-in .qtts weights & optional accelerator graphs uncompressed for fast zero-copy/staging access.
        noCompress += listOf("qtts", "onnx", "bin")
    }

    val hasAccelPlugin = file("src/main/jniLibs/arm64-v8a")
        .listFiles()
        ?.any { it.isFile && it.name.startsWith("libvoice_plugin_") && it.name.endsWith(".so") }
        ?: false
    packaging {
        jniLibs {
            // Pure CPU builds stay uncompressed & 16KB page-aligned in APK; any variant bundling
            // one or more `libvoice_plugin_<backend>.so` extracts `.so` to nativeLibraryDir so
            // `dladdr` sibling discovery and vendor runtimes (e.g. FastRPC Skel/Stub) work on disk.
            useLegacyPackaging = hasAccelPlugin
        }
    }

    signingConfigs {
        if (hasReleaseKeystore) {
            create("release") {
                val storeFilePath = keystoreProperties.getProperty("storeFile")
                    ?: error("storeFile missing in key.properties")
                storeFile = File(storeFilePath).let { candidate ->
                    if (candidate.isAbsolute) candidate else rootProject.file(storeFilePath)
                }
                storePassword = keystoreProperties.getProperty("storePassword")
                    ?: error("storePassword missing in key.properties")
                keyAlias = keystoreProperties.getProperty("keyAlias")
                    ?: error("keyAlias missing in key.properties")
                keyPassword = keystoreProperties.getProperty("keyPassword")
                    ?: error("keyPassword missing in key.properties")
            }
        }
    }

    buildTypes {
        release {
            signingConfig = if (hasReleaseKeystore) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
}

flutter {
    source = "../.."
}
