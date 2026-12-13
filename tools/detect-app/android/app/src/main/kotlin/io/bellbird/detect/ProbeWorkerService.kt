package io.bellbird.detect

import android.app.Service
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Message
import android.os.Messenger
import android.os.RemoteException

/**
 * Same-UID, non-exported worker service running in `android:process=":probe"`.
 *
 * Isolates risky OEM driver probes (`dlopen(libcdsprpc.so)`, `ANeuralNetworks`, Vulkan Compute,
 * and the 2-second KleidiAI microbenchmark) so a native driver crash or hang can never kill or
 * ANR the main UI process.
 */
class ProbeWorkerService : Service() {
    companion object {
        const val MSG_RUN_STAGE = 100
        const val MSG_STAGE_RESULT = 101
        const val KEY_STAGE_ID = "stage_id"
        const val KEY_PAYLOAD = "payload"
        const val KEY_BENCH_MS = "bench_ms"
    }

    private lateinit var workerThread: HandlerThread
    private lateinit var messenger: Messenger

    override fun onCreate() {
        super.onCreate()
        workerThread = HandlerThread("bellbird-probe-worker").apply { start() }
        val handler = object : Handler(workerThread.looper) {
            override fun handleMessage(msg: Message) {
                if (msg.what != MSG_RUN_STAGE) return
                val stageId = msg.arg1
                val benchMs = msg.data.getInt(KEY_BENCH_MS, 2000)
                val replyTo = msg.replyTo ?: return

                val payload = try {
                    when (stageId) {
                        NativeProbe.STAGE_BENCH -> NativeProbe.probeKleidiBench(benchMs)
                        NativeProbe.STAGE_FASTRPC -> NativeProbe.probeFastRpc()
                        NativeProbe.STAGE_NNAPI -> NativeProbe.probeNnapi(Build.VERSION.SDK_INT)
                        NativeProbe.STAGE_VULKAN -> NativeProbe.probeVulkan()
                        else -> NativeProbe.fallbackStage(stageId, "unknown_stage")
                    }
                } catch (_: Throwable) {
                    NativeProbe.fallbackStage(stageId, "exception")
                }

                val reply = Message.obtain(null, MSG_STAGE_RESULT, stageId, 0)
                reply.data = Bundle().apply {
                    putInt(KEY_STAGE_ID, stageId)
                    putString(KEY_PAYLOAD, payload)
                }
                try {
                    replyTo.send(reply)
                } catch (_: RemoteException) {
                    // Caller unbound or timed out.
                }
            }
        }
        messenger = Messenger(handler)
    }

    override fun onBind(intent: Intent?): IBinder = messenger.binder

    override fun onDestroy() {
        workerThread.quitSafely()
        super.onDestroy()
    }
}
