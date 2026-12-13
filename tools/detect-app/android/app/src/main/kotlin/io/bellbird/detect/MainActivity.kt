package io.bellbird.detect

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.res.Configuration
import android.graphics.Typeface
import android.media.AudioManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Message
import android.os.Messenger
import android.os.RemoteException
import android.util.TypedValue
import android.view.Gravity
import android.view.Window
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast

class MainActivity : Activity() {
    companion object {
        private const val REQ_EXPORT_JSON = 4201
        private const val APP_VERSION = "0.2.0"
        private const val BENCH_BUDGET_MS = 2000
        // Client watchdog slightly exceeds `:probe` in-process kill timer so `:probe` terminates first.
        private const val WORKER_WATCHDOG_BENCH_MS = 3000L
        private const val CLIENT_WATCHDOG_BENCH_MS = 4000L
        private const val WORKER_WATCHDOG_DRIVER_MS = 3000L
        private const val CLIENT_WATCHDOG_DRIVER_MS = 4000L
    }

    private val stageOrder = listOf(
        NativeProbe.STAGE_BENCH to R.string.stage_bench,
        NativeProbe.STAGE_FASTRPC_DLOPEN to R.string.stage_fastrpc,
        NativeProbe.STAGE_NNAPI to R.string.stage_nnapi,
        NativeProbe.STAGE_VULKAN to R.string.stage_vulkan,
    )

    private val mainHandler = Handler(Looper.getMainLooper())
    private val stageResults = mutableMapOf<Int, StagePayload>()
    private var runId = 0
    private var stageToken = 0
    private var connectionGen = 0
    private var timedOutStageToken = -1
    private var currentStageIdx = -1
    private var running = false
    private var activeServiceConn: ServiceConnection? = null
    private var serviceConnected = false
    private var serviceMessenger: Messenger? = null
    private var watchdogRunnable: Runnable? = null

    private var reportJson: String? = null
    private var reportMarkdown: String? = null
    private var showJsonPreview = false

    private lateinit var statusText: TextView
    private lateinit var previewText: TextView
    private lateinit var detectBtn: Button
    private lateinit var togglePreviewBtn: Button
    private lateinit var copyMdBtn: Button
    private lateinit var shareBtn: Button
    private lateinit var exportJsonBtn: Button

    private val replyMessenger = Messenger(object : Handler(Looper.getMainLooper()) {
        override fun handleMessage(msg: Message) {
            if (!running) return
            val msgRunId = msg.data.getInt(ProbeWorkerService.KEY_RUN_ID, -1)
            val msgToken = msg.data.getInt(ProbeWorkerService.KEY_STAGE_TOKEN, -1)
            val expected = stageOrder.getOrNull(currentStageIdx)?.first ?: return
            if (msgRunId != runId || msgToken != stageToken || msg.arg1 != expected) {
                return
            }
            when (msg.what) {
                ProbeWorkerService.MSG_STAGE_RESULT -> {
                    if (timedOutStageToken == stageToken) return
                    cancelWatchdog()
                    val payloadStr = msg.data.getString(ProbeWorkerService.KEY_PAYLOAD)
                        ?: NativeProbe.fallbackStage(expected, "empty_reply")
                    stageResults[expected] = NativeProbe.unpackStage(payloadStr)
                    advanceStage()
                }
                ProbeWorkerService.MSG_STAGE_TIMEOUT -> {
                    // `:probe` watchdog fired and is self-terminating: record that this stage
                    // timed out, then wait for the dying Binder's `onServiceDisconnected` (or the
                    // client watchdog backstop) before re-binding for the next stage so we never
                    // rebind onto the dying `:probe` process.
                    timedOutStageToken = stageToken
                }
            }
        }
    })

    private fun createServiceConnection(expectedGen: Int): ServiceConnection =
        object : ServiceConnection {
            override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
                if (expectedGen != connectionGen) return
                serviceConnected = true
                serviceMessenger = Messenger(service)
                if (running && currentStageIdx in stageOrder.indices) {
                    dispatchCurrentStage()
                }
            }

            override fun onServiceDisconnected(name: ComponentName?) {
                if (expectedGen != connectionGen) return
                serviceConnected = false
                serviceMessenger = null
                if (running && currentStageIdx in stageOrder.indices) {
                    // Old `:probe` process is now dead: report `"timeout"` if its watchdog emitted
                    // `MSG_STAGE_TIMEOUT`, otherwise `"crashed"` (SIGSEGV/SIGABRT).
                    val status = if (timedOutStageToken == stageToken) "timeout" else "crashed"
                    failCurrentStageAndAdvance(status)
                }
            }

            override fun onBindingDied(name: ComponentName?) {
                if (expectedGen != connectionGen) return
                serviceConnected = false
                serviceMessenger = null
                if (running && currentStageIdx in stageOrder.indices) {
                    val status = if (timedOutStageToken == stageToken) "timeout" else "binding_died"
                    failCurrentStageAndAdvance(status)
                }
            }

            override fun onNullBinding(name: ComponentName?) {
                if (expectedGen != connectionGen) return
                serviceConnected = false
                serviceMessenger = null
                if (running && currentStageIdx in stageOrder.indices) {
                    failCurrentStageAndAdvance("null_binding")
                }
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        requestWindowFeature(Window.FEATURE_NO_TITLE)
        super.onCreate(savedInstanceState)
        buildUi()
        configureSystemBarAppearance()
    }

    override fun onDestroy() {
        runId += 1
        stageToken += 1
        running = false
        cancelWatchdog()
        unbindWorker()
        super.onDestroy()
    }

    private fun dp(value: Int): Int = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP,
        value.toFloat(),
        resources.displayMetrics,
    ).toInt()

    private fun buildUi() {
        val padH = dp(16)
        val padV = dp(16)
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(padH, padV, padH, padV)
            setOnApplyWindowInsetsListener { view, insets ->
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    val bars = insets.getInsets(
                        WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout(),
                    )
                    view.setPadding(
                        padH + bars.left,
                        padV + bars.top,
                        padH + bars.right,
                        padV + bars.bottom,
                    )
                } else {
                    @Suppress("DEPRECATION")
                    view.setPadding(
                        padH + insets.systemWindowInsetLeft,
                        padV + insets.systemWindowInsetTop,
                        padH + insets.systemWindowInsetRight,
                        padV + insets.systemWindowInsetBottom,
                    )
                }
                insets
            }
        }

        val title = TextView(this).apply {
            text = getString(R.string.app_name)
            textSize = 22f
            setTypeface(Typeface.DEFAULT_BOLD)
        }
        val subtitle = TextView(this).apply {
            text = getString(R.string.subtitle)
            textSize = 12f
            setPadding(0, dp(4), 0, dp(12))
        }

        detectBtn = Button(this).apply {
            text = getString(R.string.btn_run_detect)
            isAllCaps = false
            setOnClickListener { startDetection() }
        }

        statusText = TextView(this).apply {
            text = getString(R.string.status_idle)
            textSize = 13f
            setPadding(0, dp(10), 0, dp(8))
        }

        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val btnPadH = dp(4)
        val btnPadV = dp(8)
        val makeActionParams = { weight: Float, endMargin: Boolean ->
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, weight).apply {
                if (endMargin) marginEnd = dp(4)
            }
        }
        copyMdBtn = Button(this).apply {
            text = getString(R.string.btn_copy_md)
            textSize = 12f
            isSingleLine = true
            isAllCaps = false
            setPadding(btnPadH, btnPadV, btnPadH, btnPadV)
            isEnabled = false
            layoutParams = makeActionParams(1.0f, true)
            setOnClickListener { copyMarkdown() }
        }
        shareBtn = Button(this).apply {
            text = getString(R.string.btn_share)
            textSize = 12f
            isSingleLine = true
            isAllCaps = false
            setPadding(btnPadH, btnPadV, btnPadH, btnPadV)
            isEnabled = false
            layoutParams = makeActionParams(0.85f, true)
            setOnClickListener { shareReport() }
        }
        exportJsonBtn = Button(this).apply {
            text = getString(R.string.btn_save_json)
            textSize = 12f
            isSingleLine = true
            isAllCaps = false
            setPadding(btnPadH, btnPadV, btnPadH, btnPadV)
            isEnabled = false
            layoutParams = makeActionParams(1.1f, true)
            setOnClickListener { exportJsonViaSaf() }
        }
        togglePreviewBtn = Button(this).apply {
            text = getString(R.string.btn_toggle_json)
            textSize = 12f
            isSingleLine = true
            isAllCaps = false
            setPadding(btnPadH, btnPadV, btnPadH, btnPadV)
            isEnabled = false
            layoutParams = makeActionParams(0.85f, false)
            setOnClickListener {
                showJsonPreview = !showJsonPreview
                togglePreviewBtn.text = getString(
                    if (showJsonPreview) R.string.btn_toggle_md else R.string.btn_toggle_json,
                )
                refreshPreview()
            }
        }
        actionRow.addView(copyMdBtn)
        actionRow.addView(shareBtn)
        actionRow.addView(exportJsonBtn)
        actionRow.addView(togglePreviewBtn)

        previewText = TextView(this).apply {
            text = ""
            textSize = 11.5f
            typeface = Typeface.MONOSPACE
            setTextIsSelectable(true)
            setPadding(dp(8), dp(10), dp(8), dp(16))
        }
        val scroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f,
            )
            addView(previewText)
        }

        root.addView(title)
        root.addView(subtitle)
        root.addView(detectBtn)
        root.addView(statusText)
        root.addView(actionRow)
        root.addView(scroll)
        setContentView(root)
        root.requestApplyInsets()
    }

    private fun configureSystemBarAppearance() {
        val isNight = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val mask = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            val appearance = if (isNight) 0 else mask
            window.insetsController?.setSystemBarsAppearance(appearance, mask)
        }
    }

    private fun startDetection() {
        if (running) return
        runId += 1
        stageToken += 1
        running = true
        stageResults.clear()
        reportJson = null
        reportMarkdown = null
        currentStageIdx = 0
        setActionButtonsEnabled(false)
        detectBtn.isEnabled = false
        previewText.text = ""
        startCurrentStage()
    }

    private fun startCurrentStage() {
        val (stageId, _) = stageOrder[currentStageIdx]
        stageToken += 1
        val expectedRun = runId
        val expectedToken = stageToken
        updateProgressLabel()

        // Arm client watchdog BEFORE bindService so bind hangs / silent drops never wedge UI.
        cancelWatchdog()
        val clientTimeoutMs = if (stageId == NativeProbe.STAGE_BENCH) {
            CLIENT_WATCHDOG_BENCH_MS
        } else {
            CLIENT_WATCHDOG_DRIVER_MS
        }
        val wd = Runnable {
            if (!running || runId != expectedRun || stageToken != expectedToken) return@Runnable
            failCurrentStageAndAdvance("timeout")
        }
        watchdogRunnable = wd
        mainHandler.postDelayed(wd, clientTimeoutMs)

        if (serviceConnected && serviceMessenger != null) {
            dispatchCurrentStage()
            return
        }
        if (activeServiceConn != null) {
            unbindWorker()
        }
        val intent = Intent(this, ProbeWorkerService::class.java)
        connectionGen += 1
        val conn = createServiceConnection(connectionGen)
        activeServiceConn = conn
        val ok = bindService(intent, conn, Context.BIND_AUTO_CREATE)
        if (!ok) {
            activeServiceConn = null
            connectionGen += 1
            failCurrentStageAndAdvance("bind_failed")
        }
    }

    private fun dispatchCurrentStage() {
        val (stageId, _) = stageOrder.getOrNull(currentStageIdx) ?: return
        val target = serviceMessenger ?: return
        val workerTimeoutMs = if (stageId == NativeProbe.STAGE_BENCH) {
            WORKER_WATCHDOG_BENCH_MS
        } else {
            WORKER_WATCHDOG_DRIVER_MS
        }
        val msg = Message.obtain(null, ProbeWorkerService.MSG_RUN_STAGE, stageId, 0).apply {
            replyTo = replyMessenger
            data = Bundle().apply {
                putInt(ProbeWorkerService.KEY_RUN_ID, runId)
                putInt(ProbeWorkerService.KEY_STAGE_TOKEN, stageToken)
                putInt(ProbeWorkerService.KEY_BENCH_MS, BENCH_BUDGET_MS)
                putLong(ProbeWorkerService.KEY_WATCHDOG_MS, workerTimeoutMs)
            }
        }
        try {
            target.send(msg)
        } catch (_: RemoteException) {
            failCurrentStageAndAdvance("ipc_error")
        }
    }

    private fun failCurrentStageAndAdvance(status: String) {
        cancelWatchdog()
        unbindWorker()
        val failedStage = stageOrder.getOrNull(currentStageIdx)?.first ?: return
        stageResults[failedStage] = NativeProbe.unpackStage(
            NativeProbe.fallbackStage(failedStage, status),
        )
        advanceStage()
    }

    private fun advanceStage() {
        currentStageIdx += 1
        if (currentStageIdx >= stageOrder.size) {
            finishDetection()
        } else {
            startCurrentStage()
        }
    }

    private fun finishDetection() {
        cancelWatchdog()
        unbindWorker()
        running = false

        val bench = stageResults[NativeProbe.STAGE_BENCH]
            ?: NativeProbe.unpackStage(NativeProbe.fallbackStage(NativeProbe.STAGE_BENCH, "skipped"))
        val fastrpcDl = stageResults[NativeProbe.STAGE_FASTRPC_DLOPEN]
            ?: StagePayload("skipped", "")
        val nnapi = stageResults[NativeProbe.STAGE_NNAPI]
            ?: NativeProbe.unpackStage(NativeProbe.fallbackStage(NativeProbe.STAGE_NNAPI, "skipped"))
        val vulkan = stageResults[NativeProbe.STAGE_VULKAN]
            ?: NativeProbe.unpackStage(NativeProbe.fallbackStage(NativeProbe.STAGE_VULKAN, "skipped"))

        val audioMgr = getSystemService(Context.AUDIO_SERVICE) as? AudioManager
        val audioSampleRateHz = audioMgr
            ?.getProperty(AudioManager.PROPERTY_OUTPUT_SAMPLE_RATE)
            ?.toIntOrNull()
            ?.takeIf { it in 8000..384000 }
            ?: 0
        val audioFramesPerBuffer = audioMgr
            ?.getProperty(AudioManager.PROPERTY_OUTPUT_FRAMES_PER_BUFFER)
            ?.toIntOrNull()
            ?.takeIf { it in 16..65536 }
            ?: 0

        val assembled = NativeProbe.assembleReport(
            APP_VERSION,
            bench.first,
            bench.second,
            fastrpcDl.first,
            fastrpcDl.second,
            nnapi.first,
            nnapi.second,
            vulkan.first,
            vulkan.second,
            audioSampleRateHz,
            audioFramesPerBuffer,
        )
        val (json, md) = NativeProbe.unpackReport(assembled)
        reportJson = json
        reportMarkdown = md

        statusText.text = getString(R.string.status_done)
        detectBtn.isEnabled = true
        setActionButtonsEnabled(true)
        refreshPreview()
    }

    private fun updateProgressLabel() {
        val labelRes = stageOrder.getOrNull(currentStageIdx)?.second ?: R.string.stage_finalizing
        statusText.text = getString(
            R.string.status_probing,
            currentStageIdx + 1,
            stageOrder.size,
            getString(labelRes),
        )
    }

    private fun refreshPreview() {
        previewText.text = if (showJsonPreview) {
            reportJson.orEmpty()
        } else {
            reportMarkdown.orEmpty()
        }
    }

    private fun setActionButtonsEnabled(enabled: Boolean) {
        copyMdBtn.isEnabled = enabled
        shareBtn.isEnabled = enabled
        exportJsonBtn.isEnabled = enabled
        togglePreviewBtn.isEnabled = enabled
    }

    private fun cancelWatchdog() {
        watchdogRunnable?.let { mainHandler.removeCallbacks(it) }
        watchdogRunnable = null
    }

    private fun unbindWorker() {
        connectionGen += 1
        activeServiceConn?.let { conn ->
            try {
                unbindService(conn)
            } catch (_: IllegalArgumentException) {
                // Already unbound.
            }
            activeServiceConn = null
        }
        serviceConnected = false
        serviceMessenger = null
    }

    private fun buildIssueMarkdownWithJson(): String? {
        val md = reportMarkdown ?: return null
        val json = reportJson?.trim().orEmpty()
        if (json.isEmpty()) return md
        return buildString(md.length + json.length + 128) {
            append(md.trimEnd())
            append("\n\n<details>\n<summary>Raw JSON (schema v1, sanitized — for maintainer scripts)</summary>\n\n```json\n")
            append(json)
            append("\n```\n\n</details>\n")
        }
    }

    private fun copyMarkdown() {
        val md = buildIssueMarkdownWithJson() ?: return
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText(getString(R.string.share_subject), md))
        Toast.makeText(
            this,
            getString(R.string.toast_copied),
            Toast.LENGTH_LONG,
        ).show()
    }

    private fun shareReport() {
        val text = if (showJsonPreview) reportJson else buildIssueMarkdownWithJson()
        if (text.isNullOrEmpty()) return
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, getString(R.string.share_subject))
            putExtra(Intent.EXTRA_TEXT, text)
        }
        startActivity(Intent.createChooser(send, getString(R.string.share_chooser)))
    }

    private fun exportJsonViaSaf() {
        if (reportJson.isNullOrEmpty()) return
        val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "application/json"
            putExtra(Intent.EXTRA_TITLE, "bellbird-device-report.json")
        }
        startActivityForResult(intent, REQ_EXPORT_JSON)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_EXPORT_JSON && resultCode == RESULT_OK) {
            val uri: Uri = data?.data ?: return
            val json = reportJson ?: return
            try {
                contentResolver.openOutputStream(uri)?.use { out ->
                    out.write(json.toByteArray(Charsets.UTF_8))
                }
                Toast.makeText(this, getString(R.string.toast_saved_json), Toast.LENGTH_SHORT).show()
            } catch (_: Exception) {
                Toast.makeText(this, getString(R.string.toast_save_failed), Toast.LENGTH_SHORT).show()
            }
        }
    }
}
