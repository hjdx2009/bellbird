package io.bellbird.tts

/** Write only [first, end), tolerating partial writes and a full output queue. */
internal fun streamPreviewSamples(
    first: Int,
    end: Int,
    cancelled: () -> Boolean,
    write: (offset: Int, length: Int) -> Int,
): Boolean {
    var cursor = first
    var stalls = 0
    while (cursor < end && !cancelled()) {
        val length = minOf(4096, end - cursor)
        val written = write(cursor, length)
        check(written in 0..length) { "AudioTrack write failed: $written" }
        if (written == 0) {
            check(++stalls <= 500) { "AudioTrack stalled" }
            Thread.sleep(8)
        } else {
            stalls = 0
            cursor += written
        }
    }
    return cursor == end && !cancelled()
}
