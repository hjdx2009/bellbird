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

/**
 * Same-UID, non-exported worker service running in `android:process=":probe"`.
 *
 * Enforces a serialized in-process kill watchdog for every native probe stage: if a buggy OEM
 * driver hangs inside JNI, `:probe` first emits a token-stamped `MSG_STAGE_TIMEOUT` to distinguish
 * timeout self-termination from a driver crash, then calls `Process.killProcess(Process.myPid())`
 * so the main UI process never accumulates zombie JNI threads.
 */
class ProbeWorkerService : Service() {
    companion object {
        const val MSG_RUN_STAGE = 100
        const val MSG_STAGE_RESULT = 101
        const val MSG_STAGE_TIMEOUT = 102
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
    private val lifecycleLock = Any()
    private var destroyed = false
    private var inFlightJni = false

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

                var stageResolved = false
                val killer = Runnable {
                    // Single terminal decision under lifecycleLock: if JNI already completed
                    // normally, do NOT emit timeout or kill `:probe`.
                    val wonTimeout = synchronized(lifecycleLock) {
                        if (stageResolved) {
                            false
                        } else {
                            stageResolved = true
                            true
                        }
                    }
                    if (!wonTimeout) return@Runnable

                    // Best-effort token-stamped timeout notice before terminating `:probe`,
                    // distinguishing watchdog self-kill from a driver SIGSEGV/SIGABRT crash.
                    val timeoutNotice = Message.obtain(null, MSG_STAGE_TIMEOUT, stageId, 0).apply {
                        data = Bundle().apply {
                            putInt(KEY_RUN_ID, runId)
                            putInt(KEY_STAGE_TOKEN, stageToken)
                            putInt(KEY_STAGE_ID, stageId)
                        }
                    }
                    try {
                        replyTo.send(timeoutNotice)
                    } catch (_: RemoteException) {
                        // Caller unbound or already timed out.
                    }
                    try {
                        // Brief grace window so the main process receives MSG_STAGE_TIMEOUT
                        // before Binder death fires onServiceDisconnected.
                        Thread.sleep(25L)
                    } catch (_: InterruptedException) {
                        // Proceed directly to termination.
                    }
                    Process.killProcess(Process.myPid())
                }

                // Serialize shutdown vs JNI entry and require the watchdog timer to arm first.
                val armed = synchronized(lifecycleLock) {
                    if (destroyed) {
                        false
                    } else if (watchdogHandler.postDelayed(killer, watchdogMs)) {
                        inFlightJni = true
                        true
                    } else {
                        false
                    }
                }
                if (!armed) {
                    val reply = Message.obtain(null, MSG_STAGE_RESULT, stageId, 0).apply {
                        data = Bundle().apply {
                            putInt(KEY_RUN_ID, runId)
                            putInt(KEY_STAGE_TOKEN, stageToken)
                            putInt(KEY_STAGE_ID, stageId)
                            putString(KEY_PAYLOAD, NativeProbe.fallbackStage(stageId, "watchdog_unavailable"))
                        }
                    }
                    try {
                        replyTo.send(reply)
                    } catch (_: RemoteException) {
                        // Caller unbound.
                    }
                    return
                }

                var wonNormalCompletion = false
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
                    synchronized(lifecycleLock) {
                        inFlightJni = false
                        if (!stageResolved) {
                            stageResolved = true
                            wonNormalCompletion = true
                            watchdogHandler.removeCallbacks(killer)
                            if (destroyed) {
                                watchdogHandler.removeCallbacksAndMessages(null)
                                watchdogThread.quitSafely()
                            }
                        }
                    }
                }

                if (!wonNormalCompletion) {
                    // Timeout killer won the single-terminal race and is terminating `:probe`.
                    return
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
        // Serialize destruction with JNI entry: if JNI is currently in-flight, keep the watchdog
        // killer armed; if JNI returns normally afterward, its finally block will quit watchdogThread.
        synchronized(lifecycleLock) {
            destroyed = true
            if (!inFlightJni) {
                watchdogHandler.removeCallbacksAndMessages(null)
                watchdogThread.quitSafely()
            }
        }
        workerThread.quitSafely()
        super.onDestroy()
    }
}
