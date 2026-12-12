package io.bellbird.tts

import android.os.Bundle
import android.os.Looper
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import java.lang.reflect.Proxy

// Run with app_process and the mock voice engine. No audio playback or model required.
fun main() {
    @Suppress("DEPRECATION")
    if (Looper.getMainLooper() == null) Looper.prepareMainLooper()

    // An empty speech copy must finish without initializing or calling the engine.
    val calls = mutableListOf<String>()
    val callback = Proxy.newProxyInstance(
        SynthesisCallback::class.java.classLoader, arrayOf(SynthesisCallback::class.java)
    ) { _, method, _ -> calls.add(method.name); 0 } as SynthesisCallback
    val service = BellbirdTtsService()
    val synthesize = service.javaClass.getDeclaredMethod(
        "onSynthesizeText", SynthesisRequest::class.java, SynthesisCallback::class.java
    ).apply { isAccessible = true }
    synthesize.invoke(service, SynthesisRequest("🌙👩🏽‍💻", Bundle()), callback)
    check(calls == listOf("start", "done")) { calls }

    fun status(text: String): Int {
        val result = intArrayOf(-1)
        val handle = EngineBridge.nativeSynthesizeStream(text, "zh_narrator_calm", 1f, 0L, result)
        if (handle != 0L) EngineBridge.nativeStreamFree(handle)
        return result[0]
    }
    check(EngineBridge.nativeInitFromPath("mock.qtts", ".") == EngineBridge.STATUS_OK)
    println("Unfiltered JNI status for emoji and supplementary Han: ${status("甲🌙乙")}, ${status("甲𠮷乙")}")
    val cases = listOf(
        "甲🌙乙" to "甲乙",
        "hello🌍world" to "hello world",
        "❤️☺❤" to "",
        "🔥\n🎉" to "",
        "❤︎" to "❤︎",
        "A👩🏽‍💻B" to "A B",
        "👨‍👩‍👧‍👦🇨🇳🏳️‍🌈❤️👍🏿" to "",
        "1️⃣ 2⃣ #️⃣ *️⃣" to "",
        "第12章，37.5℃，10:30，#3 * 2" to "第12章，37.5℃，10:30，#3 * 2",
        "© 2026 ™ ® ↔" to "© 2026 ™ ® ↔",
        "早上☀️好！\n下一行😃" to "早上好！\n下一行",
        "𠮷野家🌸" to "𠮷野家",
        "3👍5" to "3 5",
        "普通中文，没有表情。" to "普通中文，没有表情。",
    )
    for ((text, expected) in cases) {
        val actual = spokenText(text)
        check(actual == expected) { "Expected [$expected], got [$actual]" }
        if (actual.isNotEmpty()) check(status(actual) == EngineBridge.STATUS_OK) { "JNI rejected [$actual]" }
    }
    val sample = "前👩🏽‍💻后"
    for (offset in 1 until sample.lastIndex) check(spokenText(sample, offset) == "后")
    check(spokenText("前𠮷后", 1) == "𠮷后")
    check(spokenText("前𠮷后", 2) == "后")
    check(spokenText("前文🌙", 2).isEmpty())
    println("PASS speech filtering, original offsets and JNI")
}
