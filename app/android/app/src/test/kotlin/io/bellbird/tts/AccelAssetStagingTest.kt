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

            // Same filename in two backends is cleanly isolated in generation-scoped directories.
            val gen10 = generationDirName("10:1700000000")
            val qnnFile = File(cache, "accel/qnn/$gen10/voxcpm2.locdit.b1.ctx.onnx")
            val vkFile = File(cache, "accel/vulkan/$gen10/voxcpm2.locdit.b1.ctx.onnx")
            assertEquals("QNN_LOCDIT_V79_BYTES", qnnFile.readText())
            assertEquals("VULKAN_SHADER_CACHE_BYTES", vkFile.readText())

            // Top-level & backend manifests match Rust `parse_android_staged_manifest` contract.
            val topLines = File(cache, ".accel_staged_manifest").readLines()
            assertEquals(listOf("10:1700000000", "qnn", "vulkan"), topLines)
            val qnnManifestLines = File(cache, "accel/qnn/.accel_backend_manifest").readLines()
            assertEquals("10:1700000000", qnnManifestLines[0])
            assertEquals("gen=$gen10", qnnManifestLines[1])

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
            // New graph staged cleanly under generation-isolated accel/qnn/gen_<16hex>/:
            val gen20 = generationDirName("20:1700000500")
            assertEquals("NEW_V3_CTX", File(cache, "accel/qnn/$gen20/voxcpm2.locdit.b1.ctx.onnx").readText())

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
            assertFalse(File(cache, "accel/qnn/$gen20/voxcpm2.locdit.b1.ctx.onnx").exists())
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

                // 5. Symlink cpu_fallback MUST throw IOException and NEVER delete target manifest!
                val victimManifest = File(target, ".accel_staged_manifest").apply { writeText("DO_NOT_DELETE\n") }
                File(cache, "cpu_fallback").deleteRecursively()
                Files.createSymbolicLink(File(cache, "cpu_fallback").toPath(), target.toPath())
                var threw = false
                try {
                    resolveEffectiveCacheDir(cache, syncOk = false)
                } catch (_: IOException) {
                    threw = true
                }
                assertTrue("resolveEffectiveCacheDir must reject symlink cpu_fallback", threw)
                assertTrue("symlink target manifest must remain untouched", victimManifest.exists())
            } finally {
                target.deleteRecursively()
            }
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun corruptedNewManifestAndForgedLegacyManifestNeverDeleteUserFilesAndSupportsOnnxData() {
        val cache = newTempDir("bellbird_accel_corrupt_protect_")
        try {
            // 1. Forged legacy `.htp_staged_manifest` with clean header + user files MUST NOT delete them!
            val rootUserOnnx = File(cache, "user.onnx").apply { writeText("USER_ONNX") }
            val rootUserJson = File(cache, "user.json").apply { writeText("USER_JSON") }
            File(cache, ".htp_staged_manifest").writeText("1:valid\nuser.onnx\nuser.json\n")

            // 2. Corrupted backend manifest listing a user file before a malformed line MUST NOT prune it!
            val qnnDir = File(cache, "accel/qnn").apply { mkdirs() }
            val backendUserFile = File(qnnDir, "user_keep.onnx").apply { writeText("KEEP_IN_BACKEND") }
            val sha = "a".repeat(64)
            File(qnnDir, ".accel_backend_manifest").writeText(
                "9:old\nuser_keep.onnx\t15\t$sha\nMALFORMED_LINE\n",
            )

            val ok = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "40:900",
                backendAssets = mapOf(
                    "qnn" to listOf(
                        "voxcpm2.locdit.b1.ctx.onnx",
                        "voxcpm2.locdit.b1.onnx.data",
                        "accel_bundle_manifest.json",
                    ),
                ),
                expectedLength = { _, n ->
                    when (n) {
                        "voxcpm2.locdit.b1.ctx.onnx" -> 7L
                        "voxcpm2.locdit.b1.onnx.data" -> 9L
                        else -> 2L
                    }
                },
                copyAsset = { _, n, tmp ->
                    when (n) {
                        "voxcpm2.locdit.b1.ctx.onnx" -> tmp.writeText("CTX_V40")
                        "voxcpm2.locdit.b1.onnx.data" -> tmp.writeText("EXT_DATA!")
                        else -> tmp.writeText("{}")
                    }
                },
            )
            assertTrue(ok)
            assertEquals("USER_ONNX", rootUserOnnx.readText())
            assertEquals("USER_JSON", rootUserJson.readText())
            assertEquals("KEEP_IN_BACKEND", backendUserFile.readText())
            val gen40 = generationDirName("40:900")
            assertEquals("EXT_DATA!", File(qnnDir, "$gen40/voxcpm2.locdit.b1.onnx.data").readText())
            // User/stale file in `accel/qnn/` is completely isolated OUTSIDE `gen_<16hex>/`!
            assertFalse(File(qnnDir, "$gen40/user_keep.onnx").exists())

            // 3. Symlinked top-level manifest in empty-asset (CPU) mode MUST fail closed!
            val decoy = File(cache, "decoy_manifest").apply { writeText("DECOY") }
            File(cache, ".accel_staged_manifest").delete()
            Files.createSymbolicLink(File(cache, ".accel_staged_manifest").toPath(), decoy.toPath())
            val emptyRes = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "41:950",
                backendAssets = emptyMap(),
                expectedLength = { _, _ -> -1L },
                copyAsset = { _, _, _ -> },
            )
            assertFalse("symlinked top manifest must fail closed even on empty assets", emptyRes)
            assertTrue("symlink target must not be deleted", decoy.exists())
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun sameNameRootUserFileAndUnownedGenDirSurviveRevocationAndFailedStaging() {
        val cache = newTempDir("bellbird_accel_owner_sep_")
        try {
            val qnnDir = File(cache, "accel/qnn").apply { mkdirs() }
            // User places a file in `accel/qnn/` with the EXACT SAME filename as a managed asset,
            // AND an unowned directory matching `gen_<16hex>`!
            val userSameName = File(qnnDir, "voxcpm2.locdit.b1.ctx.onnx").apply {
                writeText("USER_ROOT_DO_NOT_DELETE")
            }
            val unownedGen = File(qnnDir, "gen_deadbeef01234567").apply { mkdirs() }
            val unownedNote = File(unownedGen, "user_note.txt").apply { writeText("KEEP_ME") }

            // 1. Normal generation sync stages managed asset under owned `gen_<hash>/` without touching root!
            val ok = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "50:1000",
                backendAssets = mapOf(
                    "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                ),
                expectedLength = { _, n -> if (n.endsWith(".onnx")) 7L else 2L },
                copyAsset = { _, n, tmp -> tmp.writeText(if (n.endsWith(".onnx")) "MGD_V50" else "{}") },
            )
            assertTrue(ok)
            val gen50 = generationDirName("50:1000")
            assertEquals("MGD_V50", File(qnnDir, "$gen50/voxcpm2.locdit.b1.ctx.onnx").readText())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())
            assertEquals("KEEP_ME", unownedNote.readText())

            // 2. Failed staging cleanup MUST prune owned `gen50`/`gen51` without touching same-name root file or unowned gen dir!
            val failRes = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "51:1050",
                backendAssets = mapOf(
                    "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                ),
                expectedLength = { _, _ -> -1L },
                copyAsset = { _, _, _ -> throw IOException("simulated disk full") },
            )
            assertFalse(failRes)
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())
            assertEquals("KEEP_ME", unownedNote.readText())
            assertFalse(File(qnnDir, gen50).exists())

            // 3. Re-stage cleanly, then revoke backend completely (empty map): owned gen removed, user files preserved!
            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = "52:1100",
                    backendAssets = mapOf(
                        "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                    ),
                    expectedLength = { _, n -> if (n.endsWith(".onnx")) 7L else 2L },
                    copyAsset = { _, n, tmp -> tmp.writeText(if (n.endsWith(".onnx")) "MGD_V52" else "{}") },
                ),
            )
            val gen52 = generationDirName("52:1100")
            assertTrue(File(qnnDir, "$gen52/voxcpm2.locdit.b1.ctx.onnx").exists())

            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = "53:1200",
                    backendAssets = emptyMap(),
                    expectedLength = { _, _ -> -1L },
                    copyAsset = { _, _, _ -> },
                ),
            )
            assertFalse(File(qnnDir, gen52).exists())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())
            assertEquals("KEEP_ME", unownedNote.readText())

            // 4. Truncated/missing `gen=` line in `.accel_backend_manifest` (forged/corrupted into
            //    legacyFlat shape) MUST NOT delete a root user file whose content/SHA-256 differs!
            val bogusSha = "b".repeat(64)
            File(qnnDir, ".accel_backend_manifest").writeText(
                "54:1250\nvoxcpm2.locdit.b1.ctx.onnx\t23\t$bogusSha\n",
            )
            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = "55:1300",
                    backendAssets = emptyMap(),
                    expectedLength = { _, _ -> -1L },
                    copyAsset = { _, _, _ -> },
                ),
            )
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())

            // 5. Corrupted `.accel_owned_gens` mixing a valid-looking line with a bad line MUST NOT
            //    delete ANY `gen_<16hex>` directory, MUST fail closed & quarantine metadata, AND
            //    subsequent launch MUST recover cleanly instead of wedging permanently on CPU!
            File(qnnDir, ".accel_owned_gens").writeText("gen_deadbeef01234567\tbad_stamp\nCORRUPT\n")
            val corruptSync = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "56:1350",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp -> tmp.writeText("{}") },
            )
            assertFalse("corrupted .accel_owned_gens must fail closed", corruptSync)
            assertEquals("KEEP_ME", unownedNote.readText())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())
            // Next launch after quarantine recovers cleanly!
            val recoveredSync = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "56:1350",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp -> tmp.writeText("{}") },
            )
            assertTrue("launch after quarantining corrupt .accel_owned_gens must recover", recoveredSync)
            assertEquals("KEEP_ME", unownedNote.readText())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())

            // 6. Real upgrade from db935c8 single-column `.accel_owned_gens` (`gen_<16hex>` only) +
            //    intact `.accel_backend_manifest` MUST migrate atomically to stamp-bound v2 format,
            //    succeed immediately AND on subsequent launch/upgrade, while preserving unowned dirs!
            val gen56 = generationDirName("56:1350")
            File(qnnDir, ".accel_owned_gens").writeText("$gen56\n")
            val sameLaunchUpgrade = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "56:1350",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp -> tmp.writeText("{}") },
            )
            assertTrue("upgrade from db935c8 single-column .accel_owned_gens must succeed", sameLaunchUpgrade)
            assertTrue(
                "migrated .accel_owned_gens must now record stamp-bound two-column entry",
                File(qnnDir, ".accel_owned_gens").readText().contains("$gen56\t56:1350"),
            )
            val nextVersionUpgrade = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "57:1400",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp -> tmp.writeText("{}") },
            )
            assertTrue("subsequent APK upgrade after migration must succeed", nextVersionUpgrade)
            assertFalse("migrated old gen56 must be pruned after upgrade to 57:1400", File(qnnDir, gen56).exists())
            assertTrue(File(qnnDir, "${generationDirName("57:1400")}/accel_bundle_manifest.json").exists())
            assertEquals("KEEP_ME", unownedNote.readText())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())

            // 7. Single-column legacy migration rejected because an extra user file exists inside
            //    `prev.genDir` (AND when a managed file's SHA-256 differs): quarantine MUST preserve
            //    that directory AND its user file (never re-infer ownership in failClosed!), and
            //    the next launch with the SAME stamp MUST recover into a non-colliding `gen_*` dir
            //    and hit fast-path cache on the 3rd launch!
            val gen57 = generationDirName("57:1400")
            val userExtraInsideGen57 = File(qnnDir, "$gen57/user_extra.txt").apply {
                writeText("DO_NOT_DELETE_ON_MIGRATION_REJECT")
            }
            File(qnnDir, ".accel_owned_gens").writeText("$gen57\n")
            val rejectMig = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "57:1400",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp -> tmp.writeText("{}") },
            )
            assertFalse("single-col migration with extra user file must fail closed", rejectMig)
            assertEquals(
                "user file inside rejected gen57 MUST survive quarantine + failClosed!",
                "DO_NOT_DELETE_ON_MIGRATION_REJECT",
                userExtraInsideGen57.readText(),
            )
            assertFalse(
                "top-level manifest must be revoked after quarantine",
                File(cache, ".accel_staged_manifest").exists(),
            )

            // Launch 2 with the SAME stamp `57:1400` while orphan `gen57` still exists on disk:
            // MUST preserve `gen57` untouched and stage cleanly into non-colliding `57:1400#1`!
            var copyCount = 0
            val recoverSlot = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "57:1400",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp ->
                    copyCount += 1
                    tmp.writeText("{}")
                },
            )
            assertTrue("launch 2 with same stamp & existing orphan dir must recover cleanly", recoverSlot)
            assertEquals(1, copyCount)
            val gen57Alt = generationDirName("57:1400#1")
            assertTrue(File(qnnDir, "$gen57Alt/accel_bundle_manifest.json").exists())
            assertEquals("DO_NOT_DELETE_ON_MIGRATION_REJECT", userExtraInsideGen57.readText())

            // Launch 3 with the SAME stamp `57:1400`: MUST hit fast-path cache (0 copies) while
            // keeping orphan `gen57` & its user file completely intact!
            val cacheHit = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "57:1400",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, _ -> copyCount += 1 },
            )
            assertTrue("launch 3 must hit fast-path cache on alternate generation slot", cacheHit)
            assertEquals(1, copyCount)
            assertEquals("DO_NOT_DELETE_ON_MIGRATION_REJECT", userExtraInsideGen57.readText())
            assertEquals("KEEP_ME", unownedNote.readText())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())
        } finally {
            cache.deleteRecursively()
        }
    }
}
