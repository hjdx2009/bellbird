package io.bellbird.tts

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.IOException
import java.nio.file.Files

class AccelAssetStagingTest {

    private fun newTempDir(prefix: String): File =
        Files.createTempDirectory(prefix).toFile()

    @Test
    fun multiBackendIsolationAndIdempotentSha256CacheHit() {
        val cache = newTempDir("bellbird_accel_multi_")
        try {
            val payloads = mapOf(
                ("qnn" to "voxcpm2.locdit.b1.ctx.onnx") to "QNN_LOCDIT_V79_BYTES".toByteArray(),
                ("qnn" to "accel_bundle_manifest.json") to "{\"schema_version\":1}".toByteArray(),
                ("vulkan" to "voxcpm2.locdit.b1.ctx.onnx") to "VULKAN_SHADER_CACHE_BYTES".toByteArray(),
            )
            var copies = 0
            val ok1 = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "10:1700000000",
                backendAssets = mapOf(
                    "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                    "vulkan" to listOf("voxcpm2.locdit.b1.ctx.onnx"),
                ),
                expectedLength = { b, n -> payloads[b to n]?.size?.toLong() ?: -1L },
                copyAsset = { b, n, tmp ->
                    copies += 1
                    tmp.writeBytes(payloads.getValue(b to n))
                },
            )
            assertTrue(ok1)
            assertEquals(3, copies)

            // Same filename in two backends is cleanly isolated with distinct contents.
            val qnnFile = File(cache, "accel/qnn/voxcpm2.locdit.b1.ctx.onnx")
            val vkFile = File(cache, "accel/vulkan/voxcpm2.locdit.b1.ctx.onnx")
            assertEquals("QNN_LOCDIT_V79_BYTES", qnnFile.readText())
            assertEquals("VULKAN_SHADER_CACHE_BYTES", vkFile.readText())

            // Top-level manifest matches Rust `parse_android_staged_manifest` contract.
            val topLines = File(cache, ".accel_staged_manifest").readLines()
            assertEquals(listOf("10:1700000000", "qnn", "vulkan"), topLines)

            // Second sync with identical stamp + untouched files hits fast path (0 copies).
            val ok2 = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "10:1700000000",
                backendAssets = mapOf(
                    "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                    "vulkan" to listOf("voxcpm2.locdit.b1.ctx.onnx"),
                ),
                expectedLength = { b, n -> payloads[b to n]?.size?.toLong() ?: -1L },
                copyAsset = { _, _, _ -> throw AssertionError("unexpected re-copy on cache hit") },
            )
            assertTrue(ok2)

            // Tampering with staged file bytes (same length!) MUST trigger SHA-256 re-stage.
            qnnFile.writeBytes("XNN_LOCDIT_V79_BYTES".toByteArray())
            var restaged = 0
            val ok3 = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "10:1700000000",
                backendAssets = mapOf(
                    "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                    "vulkan" to listOf("voxcpm2.locdit.b1.ctx.onnx"),
                ),
                expectedLength = { b, n -> payloads[b to n]?.size?.toLong() ?: -1L },
                copyAsset = { b, n, tmp ->
                    restaged += 1
                    tmp.writeBytes(payloads.getValue(b to n))
                },
            )
            assertTrue(ok3)
            assertEquals(2, restaged) // Only `qnn` backend re-staged; `vulkan` stayed cache-hit!
            assertEquals("QNN_LOCDIT_V79_BYTES", qnnFile.readText())
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun legacyRootHtpMigrationAndCorruptedManifestPreserveUserAndRepackFiles() {
        val cache = newTempDir("bellbird_accel_legacy_")
        try {
            // Simulate old manifestless + corrupted-manifest root files alongside user/repack files.
            val legacyKnown = File(cache, "voxcpm2.locdit.b1.ctx.onnx").apply { writeText("OLD_V2") }
            val userOnnx = File(cache, "user_custom_model.onnx").apply { writeText("KEEP_ME") }
            val repackFile = File(cache, "voxcpm2.repack").apply { writeText("KEEP_REPACK") }
            val c2wFile = File(cache, "vocoder.c2wi8").apply { writeText("KEEP_C2W") }
            // Corrupted legacy manifest attempting to inject path traversal / user file deletion.
            File(cache, ".htp_staged_manifest").writeText("1:old\n../evil.onnx\nuser_custom_model.onnx\n")

            val ok = syncHtpAssets(
                cacheDir = cache,
                currentStamp = "20:1700000500",
                htpAssets = listOf("voxcpm2.locdit.b1.ctx.onnx"),
                expectedLength = { 10L },
                copyAsset = { _, tmp -> tmp.writeText("NEW_V3_CTX") },
            )
            assertTrue(ok)
            // Legacy Bellbird root graph and old manifest cleaned up:
            assertFalse(legacyKnown.exists())
            assertFalse(File(cache, ".htp_staged_manifest").exists())
            // User & engine cache files 100% preserved:
            assertEquals("KEEP_ME", userOnnx.readText())
            assertEquals("KEEP_REPACK", repackFile.readText())
            assertEquals("KEEP_C2W", c2wFile.readText())
            // New graph staged cleanly under accel/qnn/:
            assertEquals("NEW_V3_CTX", File(cache, "accel/qnn/voxcpm2.locdit.b1.ctx.onnx").readText())

            // Downgrade to pure CPU APK (empty asset map): removes managed accel dirs & top manifest,
            // while still preserving user & repack files.
            val okCpu = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "21:1700000900",
                backendAssets = emptyMap(),
                expectedLength = { _, _ -> -1L },
                copyAsset = { _, _, _ -> throw AssertionError("CPU APK should not copy") },
            )
            assertTrue(okCpu)
            assertFalse(File(cache, ".accel_staged_manifest").exists())
            assertFalse(File(cache, "accel/qnn/voxcpm2.locdit.b1.ctx.onnx").exists())
            assertEquals("KEEP_ME", userOnnx.readText())
            assertEquals("KEEP_REPACK", repackFile.readText())
            assertEquals("KEEP_C2W", c2wFile.readText())
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun failureInjectionAndSymlinkRejectionFailClosedToCpuFallback() {
        val cache = newTempDir("bellbird_accel_fail_")
        try {
            // Seed a valid previous generation first.
            val seedOk = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "30:100",
                backendAssets = mapOf("qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx")),
                expectedLength = { _, _ -> 8L },
                copyAsset = { _, _, tmp -> tmp.writeText("GOOD_V30") },
            )
            assertTrue(seedOk)
            assertTrue(File(cache, ".accel_staged_manifest").isFile)

            // 1. Copy failure mid-upgrade invalidates top-level manifest and routes to cpu_fallback/.
            val copyFail = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "31:200",
                backendAssets = mapOf("qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx")),
                expectedLength = { _, _ -> 8L },
                copyAsset = { _, _, _ -> throw IOException("simulated ENOSPC") },
            )
            assertFalse(copyFail)
            assertFalse(File(cache, ".accel_staged_manifest").exists())
            val fbDir = resolveEffectiveCacheDir(cache, copyFail)
            assertEquals("cpu_fallback", fbDir.name)
            assertFalse(File(fbDir, ".accel_staged_manifest").exists())

            // 2. Enumeration failure (`null`) fails closed.
            assertFalse(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = "32:300",
                    backendAssets = null,
                    expectedLength = { _, _ -> -1L },
                    copyAsset = { _, _, _ -> },
                ),
            )

            // 3. Unsafe traversal filename fails closed.
            assertFalse(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = "33:400",
                    backendAssets = mapOf("qnn" to listOf("../escape.onnx")),
                    expectedLength = { _, _ -> 4L },
                    copyAsset = { _, _, tmp -> tmp.writeText("1234") },
                ),
            )

            // 4. Symlink accel directory fails closed.
            val target = newTempDir("bellbird_symlink_target_")
            try {
                File(cache, "accel").deleteRecursively()
                Files.createSymbolicLink(File(cache, "accel").toPath(), target.toPath())
                assertFalse(
                    syncAccelAssets(
                        cacheDir = cache,
                        currentStamp = "34:500",
                        backendAssets = mapOf("qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx")),
                        expectedLength = { _, _ -> 4L },
                        copyAsset = { _, _, tmp -> tmp.writeText("1234") },
                    ),
                )
            } finally {
                target.deleteRecursively()
            }
        } finally {
            cache.deleteRecursively()
        }
    }
}
