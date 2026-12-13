import java.io.File
import java.io.FileInputStream
import java.util.Properties

plugins {
    id("com.android.application")
}

val keyPropertiesFile: File? = run {
    val explicit = System.getenv("DETECT_KEY_PROPERTIES")?.takeIf { it.isNotBlank() }?.let(::File)
    val candidates = listOfNotNull(
        explicit,
        rootProject.file("key.properties"),
        rootProject.file("../../../app/android/key.properties"),
    )
    candidates.firstOrNull { it.isFile }
}
val keystoreProperties = Properties()
val hasReleaseKeystore = keyPropertiesFile != null
if (keyPropertiesFile != null) {
    FileInputStream(keyPropertiesFile).use { keystoreProperties.load(it) }
}
val requireReleaseSigning = System.getenv("REQUIRE_RELEASE_SIGNING") == "1"
if (requireReleaseSigning && !hasReleaseKeystore) {
    error("REQUIRE_RELEASE_SIGNING=1 set, but no release key.properties found.")
}

android {
    namespace = "io.bellbird.detect"
    compileSdk = 35

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        applicationId = "io.bellbird.detect"
        minSdk = 28
        targetSdk = 35
        versionCode = 2
        versionName = "0.2.0"

        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    packaging {
        jniLibs {
            // Keep libbellbird_detect.so uncompressed and 16 KB page-aligned inside the APK.
            useLegacyPackaging = false
        }
    }

    signingConfigs {
        if (hasReleaseKeystore) {
            create("release") {
                val baseDir = keyPropertiesFile!!.parentFile
                val storeFilePath = keystoreProperties.getProperty("storeFile")
                    ?: error("storeFile missing in key.properties")
                storeFile = File(storeFilePath).let { candidate ->
                    if (candidate.isAbsolute) candidate else File(baseDir, storeFilePath)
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
            isMinifyEnabled = false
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
