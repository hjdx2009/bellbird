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
import android.os.Process
import android.os.RemoteException
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Same-UID, non-exported worker service running in `android:process=":probe"`.
 *
 * Enforces an in-process kill watchdog for every native probe stage: if a buggy OEM driver
 * hangs inside JNI, `:probe` self-terminates via `Process.killProcess(Process.myPid())` so
 * the main UI process observes `onServiceDisconnected`, records `"timeout"` / `"crashed"`,
 * and continues cleanly with zero zombie JNI threads.
 */
class ProbeWorkerService : Service() {
    companion object {
        const val MSG_RUN_STAGE = 100
        const val MSG_STAGE_RESULT = 101
        const val KEY_RUN_ID = "run_id"
        const val KEY_STAGE_TOKEN = "stage_token"
        const val KEY_STAGE_ID = "stage_id"
        const val KEY_PAYLOAD = "payload"
        const val KEY_BENCH_MS = "bench_ms"
        const val KEY_WATCHDOG_MS = "watchdog_ms"
    }

    private lateinit var workerThread: HandlerThread
    private lateinit var watchdogThread: HandlerThread
    private lateinit var watchdogHandler: Handler
    private lateinit var messenger: Messenger
    private val inFlightJni = AtomicBoolean(false)

    override fun onCreate() {
        super.onCreate()
        workerThread = HandlerThread("bellbird-probe-worker").apply { start() }
        watchdogThread = HandlerThread("bellbird-probe-watchdog").apply { start() }
        watchdogHandler = Handler(watchdogThread.looper)

        val handler = object : Handler(workerThread.looper) {
            override fun handleMessage(msg: Message) {
                if (msg.what != MSG_RUN_STAGE) return
                val stageId = msg.arg1
                val runId = msg.data.getInt(KEY_RUN_ID, 0)
                val stageToken = msg.data.getInt(KEY_STAGE_TOKEN, 0)
                val benchMs = msg.data.getInt(KEY_BENCH_MS, 2000).coerceIn(200, 2000)
                val watchdogMs = msg.data.getLong(KEY_WATCHDOG_MS, 3500L).coerceIn(500L, 6000L)
                val replyTo = msg.replyTo ?: return

                val killer = Runnable {
                    // Terminate only this isolated `:probe` process if JNI hung past watchdog.
                    Process.killProcess(Process.myPid())
                }
                inFlightJni.set(true)
                watchdogHandler.postDelayed(killer, watchdogMs)

                val payload = try {
                    when (stageId) {
                        NativeProbe.STAGE_BENCH -> NativeProbe.probeKleidiBench(benchMs)
                        NativeProbe.STAGE_FASTRPC_DLOPEN -> NativeProbe.probeFastRpcDlopen()
                        NativeProbe.STAGE_NNAPI -> NativeProbe.probeNnapi(Build.VERSION.SDK_INT)
                        NativeProbe.STAGE_VULKAN -> NativeProbe.probeVulkan()
                        else -> NativeProbe.fallbackStage(stageId, "unknown_stage")
                    }
                } catch (_: Throwable) {
                    NativeProbe.fallbackStage(stageId, "exception")
                } finally {
                    inFlightJni.set(false)
                    watchdogHandler.removeCallbacks(killer)
                }

                val reply = Message.obtain(null, MSG_STAGE_RESULT, stageId, 0)
                reply.data = Bundle().apply {
                    putInt(KEY_RUN_ID, runId)
                    putInt(KEY_STAGE_TOKEN, stageToken)
                    putInt(KEY_STAGE_ID, stageId)
                    putString(KEY_PAYLOAD, payload)
                }
                try {
                    replyTo.send(reply)
                } catch (_: RemoteException) {
                    // Caller unbound or moved on.
                }
            }
        }
        messenger = Messenger(handler)
    }

    override fun onBind(intent: Intent?): IBinder = messenger.binder

    override fun onDestroy() {
        // If a native JNI call is still hung in-flight when the UI unbinds (e.g. rotation or
        // client timeout), keep the watchdog killer armed so `:probe` still terminates cleanly!
        if (!inFlightJni.get()) {
            watchdogHandler.removeCallbacksAndMessages(null)
            watchdogThread.quitSafely()
        }
        workerThread.quitSafely()
        super.onDestroy()
    }
}
