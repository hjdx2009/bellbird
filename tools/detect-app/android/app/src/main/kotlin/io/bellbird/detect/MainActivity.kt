package io.bellbird.detect

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Message
import android.os.Messenger
import android.os.RemoteException
import android.util.TypedValue
import android.view.Gravity
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast

class MainActivity : Activity() {
    companion object {
        private const val REQ_EXPORT_JSON = 4201
        private const val APP_VERSION = "0.1.0"
        private const val STAGE_WATCHDOG_BENCH_MS = 6000L
        private const val STAGE_WATCHDOG_DRIVER_MS = 4500L
    }

    private val stageOrder = listOf(
        NativeProbe.STAGE_BENCH to "KleidiAI 2s Bench",
        NativeProbe.STAGE_FASTRPC to "Qualcomm FastRPC & Public Libs",
        NativeProbe.STAGE_NNAPI to "ANeuralNetworks",
        NativeProbe.STAGE_VULKAN to "Vulkan Compute",
    )

    private val mainHandler = Handler(Looper.getMainLooper())
    private val stageResults = mutableMapOf<Int, StagePayload>()
    private var currentStageIdx = -1
    private var running = false
    private var bound = false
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
            if (msg.what != ProbeWorkerService.MSG_STAGE_RESULT || !running) return
            val expected = stageOrder.getOrNull(currentStageIdx)?.first ?: return
            if (msg.arg1 != expected) return
            cancelWatchdog()
            val payloadStr = msg.data.getString(ProbeWorkerService.KEY_PAYLOAD)
                ?: NativeProbe.fallbackStage(expected, "empty_reply")
            stageResults[expected] = NativeProbe.unpackStage(payloadStr)
            advanceStage()
        }
    })

    private val serviceConn = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            serviceMessenger = Messenger(service)
            bound = true
            if (running && currentStageIdx in stageOrder.indices) {
                dispatchCurrentStage()
            }
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            serviceMessenger = null
            bound = false
            if (running && currentStageIdx in stageOrder.indices) {
                // Worker process died (e.g. OEM driver SIGSEGV/SIGABRT): record crash, do not retry.
                cancelWatchdog()
                val failedStage = stageOrder[currentStageIdx].first
                stageResults[failedStage] = NativeProbe.unpackStage(
                    NativeProbe.fallbackStage(failedStage, "crashed"),
                )
                advanceStage()
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
    }

    override fun onDestroy() {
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
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(16), dp(16), dp(16))
        }

        val title = TextView(this).apply {
            text = "Bellbird Detect"
            textSize = 22f
            setTypeface(Typeface.DEFAULT_BOLD)
        }
        val subtitle = TextView(this).apply {
            text = "0 Network Permissions · Zero PII · Isolated :probe Sandbox"
            textSize = 12f
            setPadding(0, dp(4), 0, dp(12))
        }

        detectBtn = Button(this).apply {
            text = "Run Hardware Detect"
            setOnClickListener { startDetection() }
        }

        statusText = TextView(this).apply {
            text = "Tap 'Run Hardware Detect' to collect a sanitized device capability report."
            textSize = 13f
            setPadding(0, dp(10), 0, dp(8))
        }

        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val btnParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginEnd = dp(4)
        }
        copyMdBtn = Button(this).apply {
            text = "Copy MD"
            isEnabled = false
            layoutParams = btnParams
            setOnClickListener { copyMarkdown() }
        }
        shareBtn = Button(this).apply {
            text = "Share"
            isEnabled = false
            layoutParams = btnParams
            setOnClickListener { shareReport() }
        }
        exportJsonBtn = Button(this).apply {
            text = "Save JSON"
            isEnabled = false
            layoutParams = btnParams
            setOnClickListener { exportJsonViaSaf() }
        }
        togglePreviewBtn = Button(this).apply {
            text = "JSON"
            isEnabled = false
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 0.7f)
            setOnClickListener {
                showJsonPreview = !showJsonPreview
                togglePreviewBtn.text = if (showJsonPreview) "MD" else "JSON"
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
    }

    private fun startDetection() {
        if (running) return
        running = true
        stageResults.clear()
        reportJson = null
        reportMarkdown = null
        currentStageIdx = 0
        setActionButtonsEnabled(false)
        detectBtn.isEnabled = false
        previewText.text = ""
        updateProgressLabel()
        bindAndRunStage()
    }

    private fun bindAndRunStage() {
        if (bound && serviceMessenger != null) {
            dispatchCurrentStage()
            return
        }
        val intent = Intent(this, ProbeWorkerService::class.java)
        val ok = bindService(intent, serviceConn, Context.BIND_AUTO_CREATE)
        if (!ok) {
            val stageId = stageOrder[currentStageIdx].first
            stageResults[stageId] = NativeProbe.unpackStage(
                NativeProbe.fallbackStage(stageId, "bind_failed"),
            )
            advanceStage()
        }
    }

    private fun dispatchCurrentStage() {
        val (stageId, _) = stageOrder[currentStageIdx]
        val target = serviceMessenger
        if (target == null) {
            bindAndRunStage()
            return
        }
        updateProgressLabel()
        val timeoutMs = if (stageId == NativeProbe.STAGE_BENCH) {
            STAGE_WATCHDOG_BENCH_MS
        } else {
            STAGE_WATCHDOG_DRIVER_MS
        }
        val wd = Runnable {
            if (!running) return@Runnable
            if (stageOrder.getOrNull(currentStageIdx)?.first != stageId) return@Runnable
            unbindWorker()
            stageResults[stageId] = NativeProbe.unpackStage(
                NativeProbe.fallbackStage(stageId, "timeout"),
            )
            advanceStage()
        }
        watchdogRunnable = wd
        mainHandler.postDelayed(wd, timeoutMs)

        val msg = Message.obtain(null, ProbeWorkerService.MSG_RUN_STAGE, stageId, 0).apply {
            replyTo = replyMessenger
            data = Bundle().apply {
                putInt(ProbeWorkerService.KEY_BENCH_MS, 2000)
            }
        }
        try {
            target.send(msg)
        } catch (_: RemoteException) {
            cancelWatchdog()
            unbindWorker()
            stageResults[stageId] = NativeProbe.unpackStage(
                NativeProbe.fallbackStage(stageId, "ipc_error"),
            )
            advanceStage()
        }
    }

    private fun advanceStage() {
        currentStageIdx += 1
        if (currentStageIdx >= stageOrder.size) {
            finishDetection()
        } else {
            bindAndRunStage()
        }
    }

    private fun finishDetection() {
        cancelWatchdog()
        unbindWorker()
        running = false

        val bench = stageResults[NativeProbe.STAGE_BENCH]
            ?: NativeProbe.unpackStage(NativeProbe.fallbackStage(NativeProbe.STAGE_BENCH, "skipped"))
        val fastrpc = stageResults[NativeProbe.STAGE_FASTRPC]
            ?: NativeProbe.unpackStage(NativeProbe.fallbackStage(NativeProbe.STAGE_FASTRPC, "skipped"))
        val nnapi = stageResults[NativeProbe.STAGE_NNAPI]
            ?: NativeProbe.unpackStage(NativeProbe.fallbackStage(NativeProbe.STAGE_NNAPI, "skipped"))
        val vulkan = stageResults[NativeProbe.STAGE_VULKAN]
            ?: NativeProbe.unpackStage(NativeProbe.fallbackStage(NativeProbe.STAGE_VULKAN, "skipped"))

        val assembled = NativeProbe.assembleReport(
            APP_VERSION,
            bench.json,
            bench.mdPrimary,
            fastrpc.json,
            fastrpc.mdPrimary,
            fastrpc.mdSecondary,
            nnapi.json,
            nnapi.mdPrimary,
            vulkan.json,
            vulkan.mdPrimary,
        )
        val (json, md) = NativeProbe.unpackReport(assembled)
        reportJson = json
        reportMarkdown = md

        statusText.text = "Done. Review sanitized report below before copying or exporting."
        detectBtn.isEnabled = true
        setActionButtonsEnabled(true)
        refreshPreview()
    }

    private fun updateProgressLabel() {
        val label = stageOrder.getOrNull(currentStageIdx)?.second ?: "Finalizing"
        statusText.text = "Probing [${currentStageIdx + 1}/${stageOrder.size}]: $label..."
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
        if (bound) {
            try {
                unbindService(serviceConn)
            } catch (_: IllegalArgumentException) {
                // Already unbound.
            }
            bound = false
        }
        serviceMessenger = null
    }

    private fun copyMarkdown() {
        val md = reportMarkdown ?: return
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("Bellbird Device Report", md))
        Toast.makeText(this, "Markdown report copied", Toast.LENGTH_SHORT).show()
    }

    private fun shareReport() {
        val text = if (showJsonPreview) reportJson else reportMarkdown
        if (text.isNullOrEmpty()) return
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, "Bellbird Device Hardware Report")
            putExtra(Intent.EXTRA_TEXT, text)
        }
        startActivity(Intent.createChooser(send, "Share Bellbird Device Report"))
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
                Toast.makeText(this, "Saved bellbird-device-report.json", Toast.LENGTH_SHORT).show()
            } catch (_: Exception) {
                Toast.makeText(this, "Failed to save JSON", Toast.LENGTH_SHORT).show()
            }
        }
    }
}
