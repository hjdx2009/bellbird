package io.bellbird.tts

import org.junit.Assert.*
import org.junit.Test

class PreviewSamplesTest {
    @Test fun longClipUsesBoundedWritesWithoutSkippingPartialBuffers() {
        val end = 120 + 30 * 192000
        var cursor = 120
        var busy = true
        assertTrue(streamPreviewSamples(cursor, end, { false }) { offset, count ->
            assertEquals(cursor, offset)
            assertTrue(count <= 4096 && offset + count <= end)
            if (busy) {
                busy = false
                0
            } else {
                minOf(count, 2011).also { cursor += it }
            }
        })
        assertEquals(end, cursor)
    }

    @Test fun cancellationStopsBeforeAnotherWrite() {
        var writes = 0
        assertFalse(streamPreviewSamples(0, 1440000, { writes > 0 }) { _, count ->
            writes++
            count
        })
        assertEquals(1, writes)
    }

    @Test(expected = IllegalStateException::class)
    fun failedWriteIsNotCompletion() {
        streamPreviewSamples(0, 100, { false }) { _, _ -> -1 }
    }
}
