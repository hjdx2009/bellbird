import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.Executors

class AudioTrack {
    fun pause() {}
    fun flush() {}
}

object EngineBridge {
    @Volatile var freed = false
    lateinit var entered: CountDownLatch
    lateinit var resume: CountDownLatch
    fun nativeCancel(token: Long) {
        check(token == 1L && !freed)
        entered.countDown()
        check(resume.await(2, TimeUnit.SECONDS))
        check(!freed) { "freed during cancel" }
    }
}

fun main() {
    val pool = Executors.newFixedThreadPool(2)
    fun race(stop: () -> Unit, finish: () -> Unit) {
        EngineBridge.freed = false
        EngineBridge.entered = CountDownLatch(1)
        EngineBridge.resume = CountDownLatch(1)
        val stopping = pool.submit { stop() }
        check(EngineBridge.entered.await(2, TimeUnit.SECONDS))
        val worker = java.util.concurrent.CompletableFuture<Thread>()
        val closing = pool.submit {
            worker.complete(Thread.currentThread())
            finish()
        }
        val thread = worker.get(2, TimeUnit.SECONDS)
        val start = System.nanoTime()
        while (!closing.isDone && thread.state != Thread.State.BLOCKED) {
            check(System.nanoTime() - start < 1_000_000_000L)
            Thread.yield()
        }
        EngineBridge.resume.countDown()
        stopping.get()
        closing.get()
        check(EngineBridge.freed)
        stop()
    }
    try {
        repeat(1000) {
            onStopCase().run { race(::stopNow, ::finish) }
            stopCase().run { race(::stopNow, ::finish) }
        }
        println("PASS service 1000 + preview 1000, JVM fake JNI")
    } finally {
        pool.shutdownNow()
    }
}
