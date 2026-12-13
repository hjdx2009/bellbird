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
        // Store built-in .qtts weights & optional HTP .onnx/.bin graphs uncompressed for fast zero-copy/staging access.
        noCompress += listOf("qtts", "onnx", "bin")
    }

    val hasQnnPlugin = file("src/main/jniLibs/arm64-v8a/libvoice_plugin_qnn.so").exists()
    packaging {
        jniLibs {
            // Standard builds stay uncompressed & 16KB page-aligned in APK; optional QNN HTP plugin
            // builds extract .so to nativeLibraryDir so Hexagon CDSP FastRPC can read Skel/Stub on disk.
            useLegacyPackaging = hasQnnPlugin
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

flutter {
    source = "../.."
}
