package io.bellbird.tts

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CompanionPackDiscoveryTest {

    private val hostCert = "a".repeat(64)
    private val otherCert = "b".repeat(64)
    private val hostSingle = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = false)

    @Test
    fun signatureVerificationAcceptsExactSingleSignerMatchAndRejectsMismatchEmptyOrMultiSigner() {
        // Exact single-signer SHA-256 match accepted
        val sameSingle = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = false)
        assertTrue(isTrustedSameSignature(hostSingle, sameSingle))

        // Different certificate SHA-256 rejected
        val diffSingle = SignatureDigestSet(setOf(otherCert), hasMultipleSigners = false)
        assertFalse(isTrustedSameSignature(hostSingle, diffSingle))

        // Empty digest sets rejected
        val emptySet = SignatureDigestSet(emptySet(), hasMultipleSigners = false)
        assertFalse(isTrustedSameSignature(hostSingle, emptySet))
        assertFalse(isTrustedSameSignature(emptySet, sameSingle))
        assertFalse(isTrustedSameSignature(emptySet, emptySet))

        // Multi-signer digest sets rejected (even when sets are equal!)
        val multiHost = SignatureDigestSet(setOf(hostCert, otherCert), hasMultipleSigners = true)
        val multiCand = SignatureDigestSet(setOf(hostCert, otherCert), hasMultipleSigners = true)
        assertFalse(isTrustedSameSignature(multiHost, multiCand))
        assertFalse(isTrustedSameSignature(hostSingle, multiCand))

        // Single digest with hasMultipleSigners=true flag still rejected
        val flaggedMulti = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = true)
        assertFalse(isTrustedSameSignature(hostSingle, flaggedMulti))
        assertFalse(isTrustedSameSignature(flaggedMulti, sameSingle))

        // Multiple digests with hasMultipleSigners=false still rejected
        val twoDigests = SignatureDigestSet(setOf(hostCert, otherCert), hasMultipleSigners = false)
        assertFalse(isTrustedSameSignature(hostSingle, twoDigests))

        // Non-hex / malformed digest rejected even if equal
        val malformed = SignatureDigestSet(setOf("not_a_sha256"), hasMultipleSigners = false)
        assertFalse(isTrustedSameSignature(malformed, malformed))
    }

    @Test
    fun packageNameValidationEnforcesStrictPrefixAndSafeAsciiSegments() {
        assertTrue(isValidModelPackPackageName("io.bellbird.pack.voxcpm2_npu_v79"))
        assertTrue(isValidModelPackPackageName("io.bellbird.pack.v79"))
        assertTrue(isValidModelPackPackageName("io.bellbird.pack.voxcpm2.v79_full"))

        // Missing prefix or bare prefix
        assertFalse(isValidModelPackPackageName(""))
        assertFalse(isValidModelPackPackageName("io.bellbird.tts"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack."))
        assertFalse(isValidModelPackPackageName("com.evil.pack.voxcpm2"))

        // Path traversal, uppercase, hyphens, spaces, empty segments
        assertFalse(isValidModelPackPackageName("io.bellbird.pack..evil"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.a..b"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.a."))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.VoxCPM2"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.voxcpm2-v79"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.vox/evil"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.vox evil"))

        // Max length 128 enforced
        val maxOk = MODEL_PACK_PACKAGE_PREFIX + "a".repeat(128 - MODEL_PACK_PACKAGE_PREFIX.length)
        val tooLong = MODEL_PACK_PACKAGE_PREFIX + "a".repeat(129 - MODEL_PACK_PACKAGE_PREFIX.length)
        assertTrue(isValidModelPackPackageName(maxOk))
        assertFalse(isValidModelPackPackageName(tooLong))
    }

    @Test
    fun selectOrderedTrustedPacksFiltersDeduplicatesAndOrdersDeterministically() {
        val trusted = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = false)
        val untrusted = SignatureDigestSet(setOf(otherCert), hasMultipleSigners = false)

        val candidates = listOf(
            // Untrusted signer -> excluded
            CompanionPackCandidate("io.bellbird.pack.evil_v99", 99L, 9999L, untrusted),
            // Invalid package name -> excluded
            CompanionPackCandidate("com.other.pack.v99", 99L, 9999L, trusted),
            // Valid lower version
            CompanionPackCandidate("io.bellbird.pack.old_v69", 5L, 5000L, trusted),
            // Duplicate package name with lower version -> deduplicated away
            CompanionPackCandidate("io.bellbird.pack.voxcpm2_npu_v79", 7L, 1000L, trusted),
            // Tie on versionCode (10), higher lastUpdateTime wins
            CompanionPackCandidate("io.bellbird.pack.alpha_v79", 10L, 2000L, trusted),
            CompanionPackCandidate("io.bellbird.pack.beta_v79", 10L, 3000L, trusted),
            // Tie on versionCode (10) AND lastUpdateTime (2000), lexicographically smaller packageName wins
            CompanionPackCandidate("io.bellbird.pack.aardvark_v79", 10L, 2000L, trusted),
            // Duplicate of v79 with higher versionCode -> wins overall
            CompanionPackCandidate("io.bellbird.pack.voxcpm2_npu_v79", 12L, 1500L, trusted),
        )

        val ordered = selectOrderedTrustedPacks(hostSingle, candidates)
        assertEquals(
            listOf(
                "io.bellbird.pack.voxcpm2_npu_v79", // vc=12
                "io.bellbird.pack.beta_v79",        // vc=10, updated=3000
                "io.bellbird.pack.aardvark_v79",    // vc=10, updated=2000, name="...aardvark..."
                "io.bellbird.pack.alpha_v79",       // vc=10, updated=2000, name="...alpha..."
                "io.bellbird.pack.old_v69",         // vc=5
            ),
            ordered.map { it.packageName },
        )
        assertEquals(12L, ordered.first().versionCode)
    }

    @Test
    fun sourcePriorityPrefersLocalApkThenTrustedCompanionThenPrivateAndExternalDirs() {
        val trusted = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = false)
        val untrusted = SignatureDigestSet(setOf(otherCert), hasMultipleSigners = false)

        val discovered = selectOrderedTrustedPacks(
            hostSingle,
            listOf(
                CompanionPackCandidate("io.bellbird.pack.untrusted", 99L, 9999L, untrusted),
                CompanionPackCandidate("io.bellbird.pack.voxcpm2_npu_v79", 8L, 2000L, trusted),
            ),
        )
        assertEquals(listOf("io.bellbird.pack.voxcpm2_npu_v79"), discovered.map { it.packageName })

        val packAssetMap = mapOf(
            "io.bellbird.pack.untrusted" to listOf("evil.qtts"),
            "io.bellbird.pack.voxcpm2_npu_v79" to listOf("voxcpm2.qtts"),
        )
        val trustedAssets = discovered.map { it.packageName to packAssetMap.getValue(it.packageName) }

        // 1. Local APK asset beats companion pack and local dirs.
        val withLocal = resolveOrderedModelCandidates(
            localApkAssets = listOf("local_model.qtts"),
            trustedPackAssets = trustedAssets,
            privateDirFiles = listOf("private.qtts"),
            externalDirFiles = listOf("external.qtts"),
            sortNames = { it.sorted() },
        )
        assertEquals(ModelSourceTier.LOCAL_APK, withLocal.first().tier)
        assertEquals("local_model.qtts", withLocal.first().assetOrFileName)
        assertTrue(withLocal.none { it.assetOrFileName == "evil.qtts" })

        // 2. Empty local APK (Core ~20 MB APK) falls back cleanly to trusted companion pack.
        val coreApk = resolveOrderedModelCandidates(
            localApkAssets = emptyList(),
            trustedPackAssets = trustedAssets,
            privateDirFiles = listOf("private.qtts"),
            externalDirFiles = listOf("external.qtts"),
            sortNames = { it.sorted() },
        )
        assertEquals(
            listOf(
                ModelSourceTier.COMPANION_PACK to "voxcpm2.qtts",
                ModelSourceTier.PRIVATE_FILES_DIR to "private.qtts",
                ModelSourceTier.EXTERNAL_FILES_DIR to "external.qtts",
            ),
            coreApk.map { it.tier to it.assetOrFileName },
        )
        assertEquals("io.bellbird.pack.voxcpm2_npu_v79", coreApk.first().sourceLabel)

        // 3. No local APK asset and no trusted packs falls back to filesDir/models before externalFilesDir/models.
        val localOnly = resolveOrderedModelCandidates(
            localApkAssets = emptyList(),
            trustedPackAssets = emptyList(),
            privateDirFiles = listOf("private.qtts"),
            externalDirFiles = listOf("external.qtts"),
            sortNames = { it.sorted() },
        )
        assertEquals(
            listOf(
                ModelSourceTier.PRIVATE_FILES_DIR to "private.qtts",
                ModelSourceTier.EXTERNAL_FILES_DIR to "external.qtts",
            ),
            localOnly.map { it.tier to it.assetOrFileName },
        )
    }
}
