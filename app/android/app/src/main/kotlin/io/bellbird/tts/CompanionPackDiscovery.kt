package io.bellbird.tts

import android.content.Context
import android.content.Intent
import android.content.pm.PackageInfo
import android.content.pm.PackageManager
import android.content.pm.ResolveInfo
import android.content.res.AssetManager
import android.os.Build
import android.util.Log
import java.security.MessageDigest

const val ACTION_MODEL_PACK = "io.bellbird.tts.action.MODEL_PACK"
const val MODEL_PACK_PACKAGE_PREFIX = "io.bellbird.pack."

private const val MAX_MODEL_PACK_PACKAGE_LENGTH = 128
private const val TAG_COMPANION_PACK = "BellbirdCompanionPack"
private val MODEL_PACK_SEGMENT_REGEX = Regex("^[a-z0-9_]+$")
private val PACK_SHA256_HEX_REGEX = Regex("^[0-9a-f]{64}$")

/**
 * Validates that [pkg] is a strictly well-formed Bellbird Companion Model Pack package name:
 * - Starts with [MODEL_PACK_PACKAGE_PREFIX] (`io.bellbird.pack.`) with a non-empty suffix.
 * - Length `<= 128` characters.
 * - Suffix consists solely of dot-separated ASCII lowercase/digits/underscore segments (no `..`,
 *   no empty segments, no uppercase, no path separators or whitespace).
 */
internal fun isValidModelPackPackageName(pkg: String): Boolean {
    if (pkg.length > MAX_MODEL_PACK_PACKAGE_LENGTH || !pkg.startsWith(MODEL_PACK_PACKAGE_PREFIX)) {
        return false
    }
    val suffix = pkg.removePrefix(MODEL_PACK_PACKAGE_PREFIX)
    if (suffix.isEmpty() || suffix.contains("..")) {
        return false
    }
    val segments = suffix.split('.')
    if (segments.isEmpty()) {
        return false
    }
    return segments.all { seg -> seg.isNotEmpty() && MODEL_PACK_SEGMENT_REGEX.matches(seg) }
}

internal data class SignatureDigestSet(
    val sha256Digests: Set<String>,
    val hasMultipleSigners: Boolean,
)

/**
 * Hard security invariant for Companion Model Pack trust:
 * - Both host and candidate MUST be single-signer APKs (`!hasMultipleSigners`, exact size 1).
 * - The single SHA-256 certificate digest MUST be a valid 64-char lowercase hex string and match
 *   identically between host and candidate.
 */
internal fun isTrustedSameSignature(
    host: SignatureDigestSet,
    candidate: SignatureDigestSet,
): Boolean {
    if (host.hasMultipleSigners || candidate.hasMultipleSigners) {
        return false
    }
    if (host.sha256Digests.size != 1 || candidate.sha256Digests.size != 1) {
        return false
    }
    val hostDigest = host.sha256Digests.first()
    val candidateDigest = candidate.sha256Digests.first()
    return PACK_SHA256_HEX_REGEX.matches(hostDigest) && hostDigest == candidateDigest
}

internal data class CompanionPackCandidate(
    val packageName: String,
    val versionCode: Long,
    val lastUpdateTime: Long,
    val signatures: SignatureDigestSet,
)

/**
 * Filter candidate companion packs to valid `io.bellbird.pack.*` package names signed by the exact
 * same single signing certificate as the host, deduplicate by [CompanionPackCandidate.packageName],
 * and order deterministically by `versionCode DESC, lastUpdateTime DESC, packageName ASC`.
 */
internal fun selectOrderedTrustedPacks(
    hostSignatures: SignatureDigestSet,
    candidates: List<CompanionPackCandidate>,
): List<CompanionPackCandidate> {
    return candidates
        .asSequence()
        .filter { isValidModelPackPackageName(it.packageName) }
        .filter { isTrustedSameSignature(hostSignatures, it.signatures) }
        .sortedWith(
            compareByDescending<CompanionPackCandidate> { it.versionCode }
                .thenByDescending { it.lastUpdateTime }
                .thenBy { it.packageName },
        )
        .distinctBy { it.packageName }
        .toList()
}

internal enum class ModelSourceTier {
    LOCAL_APK,
    COMPANION_PACK,
    PRIVATE_FILES_DIR,
    EXTERNAL_FILES_DIR,
}

internal data class ResolvedModelCandidate(
    val tier: ModelSourceTier,
    val sourceLabel: String,
    val assetOrFileName: String,
)

/**
 * Pure 3-tier model candidate priority resolver:
 * 1. Local APK / Split / AAB uncompressed `.qtts` assets under `assets/`
 * 2. Trusted same-signature Companion Model Pack APKs (`io.bellbird.pack.*`) in deterministic order
 * 3. App-private local storage (`filesDir/models/` `.qtts`, then `getExternalFilesDir("models")/` `.qtts`)
 */
internal fun resolveOrderedModelCandidates(
    localApkAssets: List<String>,
    trustedPackAssets: List<Pair<String, List<String>>>,
    privateDirFiles: List<String>,
    externalDirFiles: List<String>,
    sortNames: (List<String>) -> List<String>,
): List<ResolvedModelCandidate> {
    val out = mutableListOf<ResolvedModelCandidate>()
    for (name in sortNames(localApkAssets)) {
        out.add(ResolvedModelCandidate(ModelSourceTier.LOCAL_APK, "APK asset", name))
    }
    for ((pkg, names) in trustedPackAssets) {
        for (name in sortNames(names)) {
            out.add(ResolvedModelCandidate(ModelSourceTier.COMPANION_PACK, pkg, name))
        }
    }
    for (name in sortNames(privateDirFiles)) {
        out.add(ResolvedModelCandidate(ModelSourceTier.PRIVATE_FILES_DIR, "filesDir/models", name))
    }
    for (name in sortNames(externalDirFiles)) {
        out.add(ResolvedModelCandidate(ModelSourceTier.EXTERNAL_FILES_DIR, "externalFilesDir/models", name))
    }
    return out
}

/**
 * Resolved trusted companion model pack whose read-only [assets] are backed by [packageContext]
 * (`createPackageContext(packageName, 0)` — zero code execution, zero staging copy).
 */
internal data class TrustedModelPack(
    val packageName: String,
    val versionCode: Long,
    val lastUpdateTime: Long,
    val packageContext: Context,
) {
    val assets: AssetManager get() = packageContext.assets
}

private fun sha256CertHex(certBytes: ByteArray): String {
    val md = MessageDigest.getInstance("SHA-256")
    return md.digest(certBytes).joinToString("") { "%02x".format(it) }
}

private fun extractSignatureDigestSet(pkgInfo: PackageInfo): SignatureDigestSet {
    val signingInfo = pkgInfo.signingInfo ?: return SignatureDigestSet(emptySet(), hasMultipleSigners = false)
    val hasMultiple = signingInfo.hasMultipleSigners()
    val signers = signingInfo.apkContentsSigners
    if (signers.isNullOrEmpty()) {
        return SignatureDigestSet(emptySet(), hasMultipleSigners = hasMultiple)
    }
    val digests = signers.map { sha256CertHex(it.toByteArray()) }.toSet()
    return SignatureDigestSet(sha256Digests = digests, hasMultipleSigners = hasMultiple)
}

@Suppress("DEPRECATION")
private fun getPackageInfoWithSigningCerts(pm: PackageManager, pkg: String): PackageInfo? {
    return try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            pm.getPackageInfo(
                pkg,
                PackageManager.PackageInfoFlags.of(PackageManager.GET_SIGNING_CERTIFICATES.toLong()),
            )
        } else {
            pm.getPackageInfo(pkg, PackageManager.GET_SIGNING_CERTIFICATES)
        }
    } catch (_: Exception) {
        null
    }
}

@Suppress("DEPRECATION")
private fun queryModelPackServices(pm: PackageManager): List<ResolveInfo> {
    val intent = Intent(ACTION_MODEL_PACK)
    return try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            pm.queryIntentServices(
                intent,
                PackageManager.ResolveInfoFlags.of(PackageManager.MATCH_DISABLED_COMPONENTS.toLong()),
            )
        } else {
            pm.queryIntentServices(intent, PackageManager.MATCH_DISABLED_COMPONENTS)
        }
    } catch (e: Exception) {
        Log.w(TAG_COMPANION_PACK, "Failed to query companion model packs: ${e.message}")
        emptyList()
    }
}

/**
 * Discover installed Companion Model Pack APKs (`io.bellbird.pack.*`) exposing the disabled marker
 * service [ACTION_MODEL_PACK], verify exact single-signer SHA-256 match against the host APK, and
 * open read-only [AssetManager] handles via `createPackageContext(pkg, 0)`.
 */
internal fun discoverTrustedModelPacks(context: Context): List<TrustedModelPack> {
    val appCtx = context.applicationContext
    val pm = appCtx.packageManager
    val hostPkgInfo = getPackageInfoWithSigningCerts(pm, appCtx.packageName) ?: run {
        Log.w(TAG_COMPANION_PACK, "Unable to read host signing certificates; skipping companion pack discovery")
        return emptyList()
    }
    val hostSigs = extractSignatureDigestSet(hostPkgInfo)
    if (hostSigs.hasMultipleSigners || hostSigs.sha256Digests.size != 1) {
        Log.w(TAG_COMPANION_PACK, "Host APK does not have a single verified signer; skipping companion pack discovery")
        return emptyList()
    }

    val resolved = queryModelPackServices(pm)
    if (resolved.isEmpty()) {
        return emptyList()
    }

    val candidatePkgs = resolved
        .mapNotNull { it.serviceInfo?.packageName }
        .distinct()
        .filter(::isValidModelPackPackageName)

    val candidates = mutableListOf<CompanionPackCandidate>()
    for (pkg in candidatePkgs) {
        val pkgInfo = getPackageInfoWithSigningCerts(pm, pkg) ?: continue
        val candSigs = extractSignatureDigestSet(pkgInfo)
        val candidate = CompanionPackCandidate(
            packageName = pkg,
            versionCode = pkgInfo.longVersionCode,
            lastUpdateTime = pkgInfo.lastUpdateTime,
            signatures = candSigs,
        )
        if (!isTrustedSameSignature(hostSigs, candSigs)) {
            Log.w(TAG_COMPANION_PACK, "Rejected untrusted companion model pack (signature mismatch): $pkg")
            continue
        }
        candidates.add(candidate)
    }

    val ordered = selectOrderedTrustedPacks(hostSigs, candidates)
    val result = mutableListOf<TrustedModelPack>()
    for (cand in ordered) {
        try {
            val packCtx = appCtx.createPackageContext(cand.packageName, 0)
            result.add(
                TrustedModelPack(
                    packageName = cand.packageName,
                    versionCode = cand.versionCode,
                    lastUpdateTime = cand.lastUpdateTime,
                    packageContext = packCtx,
                ),
            )
            Log.i(
                TAG_COMPANION_PACK,
                "Discovered trusted companion model pack: ${cand.packageName} (versionCode=${cand.versionCode})",
            )
        } catch (e: Exception) {
            Log.w(TAG_COMPANION_PACK, "Failed to open companion model pack ${cand.packageName}: ${e.message}")
        }
    }
    return result
}
