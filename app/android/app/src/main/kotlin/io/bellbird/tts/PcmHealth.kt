package io.bellbird.tts

import kotlin.math.abs
import kotlin.math.log10

internal data class PcmHealth(
    val peakAbs: Int,
    val clipCount: Long,
    val hardJumpCount: Long,
    val bodyDb: Double?,
    val tailDb: Double,
    val tailHfRatio: Double?,
)

/**
 * One owner per synth stream. Consume existing little-endian PCM16 buffers synchronously.
 * Twelve 10 ms energy bins include the current partial bin (110–120 ms at EOF).
 * Only the running totals, never the bins or the differentiator state, leave this object.
 */
internal class PcmMeter {
    private companion object {
        const val BIN = EngineBridge.SAMPLE_RATE / 100
        const val BINS = 12
    }

    private val energy = LongArray(BINS)
    private val differences = LongArray(BINS)
    private val boundary = LongArray(BINS)
    private var index = 0
    private var used = 0
    private var total = 0L
    private var bodyEnergy = 0L
    private var previous = 0
    private var peak = 0
    private var clips = 0L
    private var jumps = 0L

    fun add(bytes: ByteArray, length: Int) {
        var offset = 0
        val limit = minOf(bytes.size, length)
        while (offset + 1 < limit) {
            if (used == BIN) {
                index = (index + 1) % BINS
                bodyEnergy += energy[index]
                energy[index] = 0
                differences[index] = 0
                used = 0
            }
            val x = (bytes[offset].toInt() and 255) or (bytes[offset + 1].toInt() shl 8)
            offset += 2
            peak = maxOf(peak, abs(x))
            if (x == -32768 || x == 32767) clips++
            val delta = if (total == 0L) 0 else x - previous
            if (abs(delta) >= 16384) jumps++
            // Keep cross-bin differences separate so a body -> tail step cannot
            // masquerade as high-frequency energy inside a quiet tail.
            val square = delta.toLong() * delta
            if (used == 0) boundary[index] = square else differences[index] += square
            energy[index] += x.toLong() * x
            previous = x
            total++
            used++
        }
    }

    fun finish(): PcmHealth? {
        previous = 0
        if (total == 0L) return null
        val tail = minOf(total, ((BINS - 1) * BIN + used).toLong())
        val power = energy.sum()
        val diff = differences.sum() + boundary.sum() - boundary[(index + 1) % BINS]
        return PcmHealth(
            peak, clips, jumps,
            if (total > tail) db(bodyEnergy, total - tail) else null,
            db(power, tail),
            if (power == 0L || tail < 2) null else diff / (4.0 * power),
        )
    }

    private fun db(sum: Long, samples: Long): Double =
        if (sum == 0L) -120.0 else maxOf(-120.0, 10 * log10(sum.toDouble() / samples / 1073741824.0))
}
