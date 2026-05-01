// app/src/main/java/com/example/myapplication/smarthelmet/StreamActivity.kt
package com.example.myapplication.smarthelmet

import android.content.SharedPreferences
import android.graphics.*
import android.os.Bundle
import android.os.SystemClock
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.ImageView
import android.widget.Toast
import android.view.Gravity
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.edit
import androidx.lifecycle.lifecycleScope
import com.example.myapplication.R
import com.example.myapplication.databinding.ActivityStreamBinding
import com.example.myapplication.smarthelmet.ui.RearDetectionOverlayView
import com.google.android.material.bottomsheet.BottomSheetDialog
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import com.example.myapplication.smarthelmet.accident.SagoStatusPoller
import com.example.myapplication.smarthelmet.accident.AccidentAlertController
import com.example.myapplication.smarthelmet.record.RearCamDetectionEngine
import com.example.myapplication.smarthelmet.processing.LaneProcessorClassic
import org.opencv.android.OpenCVLoader
import com.example.myapplication.smarthelmet.MjpegReader
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class StreamActivity : AppCompatActivity() {

    private lateinit var vb: ActivityStreamBinding
    private var reader: MjpegReader? = null
    private lateinit var prefs: SharedPreferences

    private var lastUrl: String? = null
    private var lastIpOnly: String? = null

    private enum class Cam { FRONT, REAR, USB_OTHER }
    private var currentCam: Cam? = null
    private var currentUsbDev: Int? = null

    private var frontSwap: Int
        get() = prefs.getInt("front_swap", 0)
        set(v) { prefs.edit { putInt("front_swap", if (v != 0) 1 else 0) } }

    // ───── 차선 관련 (기존 유지) ─────
    private var lastProcMs: Long = 0L
    private val PROC_INTERVAL_MS = 160L
    private var laneEnabled: Boolean = false
    private var laneProcessingJob: Job? = null
    private var openCvReady = false
    private var laneProcessor: LaneProcessorClassic? = null
    private var lastGoodLane: Bitmap? = null
    private var lastGoodTs: Long = 0L
    private var lastGoodDir: String = "Straight"
    private val HOLD_MS = 450L
    private var laneGapEmaBuf: IntArray? = null
    private var laneGapEmaW: Int = 0
    private var laneGapEmaH: Int = 0
    private val GAP_EMA_KEEP = 0.10f
    private val LANE_BLEND_PREV = 0.35f // 미사용

    // ───── 객체 인식 (기존 유지) ─────
    private var rearOverlay: RearDetectionOverlayView? = null
    private var rearEngine: RearCamDetectionEngine? = null
    private var rearInferJob: Job? = null
    private var lastInferMs: Long = 0L
    private var lastUiUpdateMs: Long = 0L
    private val rearInferIntervalMs = 1000L / RearCamDetectionEngine.Defaults.INFER_FPS
    private val rearUiIntervalMs = 330L
    private var rearBgReader: MjpegReader? = null

    // 인식 신뢰도 하한
    private val OBJ_MIN_SCORE = 0.25f

    // 퍼시스턴스 & 스무딩
    private val PERSON_HOLD_MS  = 4500L
    private val BICYCLE_HOLD_MS = 900L
    private val BOX_EMA = 0.55f
    private val IOU_KEEP_TH = 0.05f

    private var lastPersonBox: RectF? = null
    private var lastPersonScore: Float = 0f
    private var lastPersonSeenMs: Long = 0L
    private var lastBicycleBox: RectF? = null
    private var lastBicycleScore: Float = 0f
    private var lastBicycleSeenMs: Long = 0L

    // 위험 인물(접근) 판정 트래커
    private var personTracker: PersonRiskTracker? = null

    // "너무 가까운 사람" 처리용
    private val CLOSE_BOTTOM_FRAC = 0.96f
    private val CLOSE_AREA_FRAC   = 0.30f
    private val CLOSE_POPUP_COOLDOWN_MS = 8000L
    private var lastPersonClosePopupMs: Long = 0L

    // 사고 알림
    private var sagoPoller: SagoStatusPoller? = null
    private var alertController: AccidentAlertController? = null
    private val SAGO_COOLDOWN_MS = 3_000L
    private val PREF_LAST_SAGO_TS = "last_sago_ts"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        vb = ActivityStreamBinding.inflate(layoutInflater)
        setContentView(vb.root)

        rearOverlay = findViewById(R.id.rearDetectionOverlay)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        prefs = getSharedPreferences("stream_prefs", MODE_PRIVATE)

        vb.toolbar.setNavigationOnClickListener { finish() }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() { finish() }
        })
        vb.toolbar.setOnMenuItemClickListener {
            when (it.itemId) {
                R.id.action_options -> { showOptionsSheet(); true }
                else -> false
            }
        }

        alertController = AccidentAlertController(
            lifecycleOwner = this,
            context = this,
            autoReportDelayMs = 30_000L,
            onRequirePause = { sagoPoller?.pause() },
            onAllowResume  = { sagoPoller?.resume() },
            onHandled      = { ts -> recordSagoHandled(ts) }
        )

        if (OpenCVLoader.initDebug()) {
            openCvReady = true
            laneProcessor = LaneProcessorClassic(
                rotate180 = false,
                env = LaneProcessorClassic.EnvironmentMode.CLOUD,
                procScale = 0.60
            )
            val ip = intent.getStringExtra("PI_IP") ?: prefs.getString("pi_ip", null).orEmpty()
            if (ip.isNotBlank()) startFront(ip, frontSwap)
            else { vb.tvStatus.text = "IP 필요"; showOptionsSheet(autoFocusIp = true) }
        } else {
            openCvReady = false
            vb.tvStatus.text = "OpenCV 초기화 실패"
            showOptionsSheet(autoFocusIp = true)
        }
    }

    override fun onStart() {
        super.onStart()
        alertController?.reset()

        val baseUrlSago = "http://10.42.0.1:5001"
        sagoPoller = SagoStatusPoller(
            scope = lifecycleScope,
            baseUrl = baseUrlSago,
            intervalMs = 1000L,
            minIntervalMs = SAGO_COOLDOWN_MS
        ).also { poller ->
            poller.setBaseline(loadLastSagoTs())
            poller.start(
                onNewSago   = { ts -> alertController?.onAccident(ts) },
                onError     = { it.printStackTrace() },
                onSuppressed= { ts -> recordSagoHandled(ts) }
            )
        }
    }

    override fun onStop() {
        reader?.stop(); reader = null
        rearInferJob?.cancel(); rearInferJob = null
        rearEngine?.close(); rearEngine = null
        stopRearBackgroundDetection()
        sagoPoller?.stop(); sagoPoller = null
        alertController?.dispose()
        clearLaneOverlay()
        clearRearOverlay()
        lastGoodLane?.recycle(); lastGoodLane = null
        resetLaneGapEma()
        super.onStop()
    }

    override fun onDestroy() {
        reader?.stop()
        alertController?.dispose()
        alertController = null
        super.onDestroy()
    }

    // ────────────────────────────── 모드 전환 ──────────────────────────────
    private fun startFront(ip: String, swap: Int) {
        val s = if (swap != 0) 1 else 0
        val url = "http://$ip:5000/front?swap=$s"
        setSubtitle("전면 ($ip) · swap=$s")

        lastIpOnly = ip
        currentCam = Cam.FRONT
        currentUsbDev = null
        PiEndpoint.saveHost(this, ip)
        prefs.edit { putString("pi_ip", ip) }
        frontSwap = s

        laneEnabled = true
        if (rearEngine == null) rearEngine = RearCamDetectionEngine(applicationContext.assets)

        clearRearOverlay()
        clearLaneOverlay()
        resetLaneGapEma()
        resetObjectPersistence()
        personTracker = null

        startRearBackgroundDetection(ip)
        startStream(url)
    }

    private fun startRear(ip: String) {
        val url = "http://$ip:5000/usb_feed?dev=0"
        setSubtitle("후면 dev=0 ($ip)")

        lastIpOnly = ip
        currentCam = Cam.REAR
        currentUsbDev = 0
        PiEndpoint.saveHost(this, ip)
        prefs.edit { putString("pi_ip", ip) }

        laneEnabled = false
        clearLaneOverlay()
        lastGoodLane?.recycle(); lastGoodLane = null
        resetLaneGapEma()
        resetObjectPersistence()
        personTracker = null

        if (rearEngine == null) rearEngine = RearCamDetectionEngine(applicationContext.assets)
        stopRearBackgroundDetection()
        clearRearOverlay()
        startStream(url)
    }

    private fun startUsb(ip: String, dev: Int) {
        val url = "http://$ip:5000/usb_feed?dev=$dev"
        val isRear = (dev == 0)
        setSubtitle(if (isRear) "후면 dev=0 ($ip)" else "USB dev=$dev ($ip)")

        lastIpOnly = ip
        currentCam = if (isRear) Cam.REAR else Cam.USB_OTHER
        currentUsbDev = dev
        PiEndpoint.saveHost(this, ip)
        prefs.edit { putString("pi_ip", ip) }

        laneEnabled = false
        clearLaneOverlay()
        lastGoodLane?.recycle(); lastGoodLane = null
        resetLaneGapEma()
        resetObjectPersistence()
        personTracker = null

        if (rearEngine == null) rearEngine = RearCamDetectionEngine(applicationContext.assets)
        if (!isRear) stopRearBackgroundDetection()

        clearRearOverlay()
        startStream(url)
    }

    // ─────────── 숨은 후방 스트림(텍스트 갱신) ───────────
    private fun startRearBackgroundDetection(ip: String) {
        if (rearBgReader != null) return
        if (rearEngine == null) rearEngine = RearCamDetectionEngine(applicationContext.assets)

        val url = "http://$ip:5000/usb_feed?dev=0"
        val hiddenTarget = ImageView(this).apply { visibility = View.GONE }

        rearBgReader = MjpegReader(
            url = url,
            target = hiddenTarget,
            scope = lifecycleScope,
            fpsCap = 30,
            autoReconnect = true,
            onFrame = { rawBmp ->
                val oriented = prepareFrameForLane(rawBmp)
                rawBmp.recycle()
                scheduleDetectionIfPossible(oriented)
                oriented.recycle()
            },
            onStatus = { /* noop */ }
        ).also { it.start() }
    }

    private fun stopRearBackgroundDetection() {
        rearBgReader?.stop()
        rearBgReader = null
    }

    // ─────────── 객체 인식 스케줄 ───────────
    private fun scheduleDetectionIfPossible(oriented: Bitmap) {
        val engine = rearEngine ?: return
        val nowMs = SystemClock.elapsedRealtime()
        if (nowMs - lastInferMs < rearInferIntervalMs) return
        if (rearInferJob != null) return

        lastInferMs = nowMs
        val detectBmp = oriented.copy(Bitmap.Config.ARGB_8888, false)

        rearInferJob = lifecycleScope.launch(Dispatchers.Default) {
            val result = try {
                engine.detectBitmapFrame(detectBmp)
            } catch (_: Throwable) {
                null
            } finally {
                detectBmp.recycle()
            }

            if (result != null) {
                val nowUi = SystemClock.elapsedRealtime()
                if (nowUi - lastUiUpdateMs >= rearUiIntervalMs) {
                    lastUiUpdateMs = nowUi
                    withContext(Dispatchers.Main) { applyDetectionsToUi(result) }
                }
            }
            rearInferJob = null
        }
    }

    private fun applyDetectionsToUi(result: RearCamDetectionEngine.RearDetectionResult) {
        // 1) 사람/자전거 + 점수 하한
        val filtered = result.detections.filter {
            (it.label == RearCamDetectionEngine.Defaults.LABEL_PERSON ||
                    it.label == RearCamDetectionEngine.Defaults.LABEL_BICYCLE) &&
                    it.score >= OBJ_MIN_SCORE
        }

        // 2) top-1
        val topPerson  = filtered.filter { it.label == RearCamDetectionEngine.Defaults.LABEL_PERSON }
            .maxByOrNull { it.score }
        val topBicycle = filtered.filter { it.label == RearCamDetectionEngine.Defaults.LABEL_BICYCLE }
            .maxByOrNull { it.score }

        // 3) 퍼시스턴스 + EMA
        val showPersonRaw  = persistAndSmooth("person",  topPerson,  PERSON_HOLD_MS)
        val showBicycle    = persistAndSmooth("bicycle", topBicycle, BICYCLE_HOLD_MS)

        // 3-1) 위험/무해 판정
        if (personTracker == null) {
            personTracker = PersonRiskTracker(result.frameWidth, result.frameHeight)
        }
        val riskResult = personTracker?.update(showPersonRaw?.box, SystemClock.elapsedRealtime())

        // 3-2) 라벨/표시 결정
        var showPerson: RearCamDetectionEngine.RearDetection? = null
        if (showPersonRaw != null && riskResult != null) {
            when (riskResult.risk) {
                RiskLevel.IDLE -> { showPerson = null }
                RiskLevel.WATCH -> { showPerson = showPersonRaw.copy(label = "사람") }
                RiskLevel.DANGER -> { showPerson = showPersonRaw.copy(label = "사람(접근중)") }
            }
        } else {
            showPerson = showPersonRaw
        }

        // 3-3) "너무 가까운 사람" 처리
        if (showPerson != null && riskResult != null && riskResult.risk == RiskLevel.DANGER) {
            val b = showPerson.box
            val areaFrac = (b.width() * b.height()).coerceIn(0f, 1f)
            val isCloseNow =
                (b.bottom >= CLOSE_BOTTOM_FRAC) || (areaFrac >= CLOSE_AREA_FRAC)

            if (isCloseNow) {
                val now = SystemClock.elapsedRealtime()
                if (now - lastPersonClosePopupMs >= CLOSE_POPUP_COOLDOWN_MS) {
                    lastPersonClosePopupMs = now
                    showPersonCloseAlert()
                }
                // 너무 가까워졌으면, 더 이상 박스를 그리지 않음
                showPerson = null
            }
        }

        // 4) 텍스트
        val sb = StringBuilder()
        if (showPerson != null)  { if (sb.isNotEmpty()) sb.append('\n'); sb.append("사람이 있습니다.") }
        if (showBicycle != null) { if (sb.isNotEmpty()) sb.append('\n'); sb.append("자전거가 있습니다.") }
        if (sb.isNotEmpty()) {
            vb.textNotice.text = sb.toString()
            vb.textNotice.visibility = View.VISIBLE
        } else {
            vb.textNotice.visibility = View.GONE
        }

        // 5) 오버레이
        val showOverlayNow =
            (currentCam == Cam.FRONT) || (currentCam == Cam.REAR && currentUsbDev == 0)

        if (showOverlayNow) {
            val dets = listOfNotNull(showPerson, showBicycle)
            val pruned = RearCamDetectionEngine.RearDetectionResult(
                frameWidth  = result.frameWidth,
                frameHeight = result.frameHeight,
                detections  = dets
            )
            rearOverlay?.submit(pruned)
            rearOverlay?.visibility = if (dets.isEmpty()) View.INVISIBLE else View.VISIBLE
        } else {
            rearOverlay?.submit(null)
            rearOverlay?.visibility = View.GONE
        }
    }

    // ─────────── 퍼시스턴스/스무딩 ───────────
    private fun persistAndSmooth(
        label: String,
        det: RearCamDetectionEngine.RearDetection?,
        holdMs: Long
    ): RearCamDetectionEngine.RearDetection? {
        val now = SystemClock.elapsedRealtime()
        return when (label) {
            RearCamDetectionEngine.Defaults.LABEL_PERSON -> {
                if (det != null) {
                    val box = smoothWithPrev(lastPersonBox, det.box)
                    lastPersonBox = box
                    lastPersonScore = det.score
                    lastPersonSeenMs = now
                    det.copy(box = box, score = det.score)
                } else {
                    if (now - lastPersonSeenMs <= holdMs && lastPersonBox != null) {
                        RearCamDetectionEngine.RearDetection(
                            id = 1,
                            label = RearCamDetectionEngine.Defaults.LABEL_PERSON,
                            score = (lastPersonScore * 0.98f).coerceAtMost(0.99f),
                            box = lastPersonBox!!
                        )
                    } else {
                        lastPersonBox = null
                        null
                    }
                }
            }
            RearCamDetectionEngine.Defaults.LABEL_BICYCLE -> {
                if (det != null) {
                    val box = smoothWithPrev(lastBicycleBox, det.box)
                    lastBicycleBox = box
                    lastBicycleScore = det.score
                    lastBicycleSeenMs = now
                    det.copy(box = box, score = det.score)
                } else {
                    if (now - lastBicycleSeenMs <= holdMs && lastBicycleBox != null) {
                        RearCamDetectionEngine.RearDetection(
                            id = 2,
                            label = RearCamDetectionEngine.Defaults.LABEL_BICYCLE,
                            score = (lastBicycleScore * 0.98f).coerceAtMost(0.99f),
                            box = lastBicycleBox!!
                        )
                    } else {
                        lastBicycleBox = null
                        null
                    }
                }
            }
            else -> null
        }
    }

    private fun smoothWithPrev(prev: RectF?, curr: RectF): RectF {
        if (prev == null) return RectF(curr)
        val iou = iou01(prev, curr)
        return if (iou >= IOU_KEEP_TH) {
            RectF(
                lerp(prev.left,   curr.left,   BOX_EMA),
                lerp(prev.top,    curr.top,    BOX_EMA),
                lerp(prev.right,  curr.right,  BOX_EMA),
                lerp(prev.bottom, curr.bottom, BOX_EMA)
            )
        } else RectF(curr)
    }

    private fun iou01(a: RectF, b: RectF): Float {
        val ix1 = maxOf(a.left, b.left)
        val iy1 = maxOf(a.top, b.top)
        val ix2 = minOf(a.right, b.right)
        val iy2 = minOf(a.bottom, b.bottom)
        val iw = maxOf(0f, ix2 - ix1)
        val ih = maxOf(0f, iy2 - iy1)
        val inter = iw * ih
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union <= 0f) 0f else inter / union
    }

    private fun lerp(a: Float, b: Float, t: Float) = a + (b - a) * t

    private fun resetObjectPersistence() {
        lastPersonBox = null
        lastPersonScore = 0f
        lastPersonSeenMs = 0L
        lastBicycleBox = null
        lastBicycleScore = 0f
        lastBicycleSeenMs = 0L
    }

    // ─────────── 메인 스트림(차선 파이프라인 그대로) ───────────
    private fun startStream(url: String) {
        if (lastUrl == url && reader != null) return
        reader?.stop()
        lastUrl = url
        vb.tvStatus.text = "연결 준비: $url"
        lastProcMs = 0L

        reader = MjpegReader(
            url = url,
            target = ImageView(this).apply { visibility = View.GONE },
            scope = lifecycleScope,
            fpsCap = 30,
            autoReconnect = true,
            onFrame = { rawBmp ->
                val oriented = prepareFrameForLane(rawBmp)
                rawBmp.recycle()
                val nowMs = SystemClock.elapsedRealtime()

                when (currentCam) {
                    Cam.FRONT -> {
                        val shouldProcessLane = laneEnabled && openCvReady && laneProcessor != null
                        if (shouldProcessLane) {
                            if (nowMs - lastProcMs < PROC_INTERVAL_MS) {
                                val holdOk = lastGoodLane != null && nowMs - lastGoodTs <= HOLD_MS
                                vb.ivStream.post {
                                    vb.ivStream.setImageBitmap(if (holdOk) lastGoodLane else oriented)
                                }
                            } else {
                                lastProcMs = nowMs
                                val tmpCopy = oriented.copy(Bitmap.Config.ARGB_8888, false)
                                val sample = Bitmap.createScaledBitmap(
                                    tmpCopy,
                                    (tmpCopy.width * 0.8f).toInt(),
                                    (tmpCopy.height * 0.8f).toInt(),
                                    true
                                )
                                tmpCopy.recycle()

                                laneProcessingJob?.cancel()
                                laneProcessingJob = lifecycleScope.launch(Dispatchers.Default) {
                                    try {
                                        val processedFrame = laneProcessor!!.processToBitmap(sample)
                                        withContext(Dispatchers.Main) {
                                            lastGoodLane?.recycle()
                                            lastGoodLane = processedFrame
                                            lastGoodTs = SystemClock.elapsedRealtime()
                                            lastGoodDir = "Straight"
                                            vb.ivStream.setImageBitmap(lastGoodLane)
                                        }
                                    } catch (_: CancellationException) {
                                        withContext(Dispatchers.Main) { vb.ivStream.setImageBitmap(oriented) }
                                    } catch (_: Throwable) {
                                        withContext(Dispatchers.Main) { vb.ivStream.setImageBitmap(oriented) }
                                    } finally {
                                        sample.recycle()
                                        if (laneProcessingJob === this@launch) laneProcessingJob = null
                                    }
                                }
                            }
                        } else {
                            vb.ivStream.post { vb.ivStream.setImageBitmap(oriented) }
                        }
                        rearOverlay?.post { rearOverlay?.updateSourceSize(oriented.width, oriented.height) }
                        scheduleDetectionIfPossible(oriented)
                    }
                    Cam.REAR, Cam.USB_OTHER -> {
                        vb.ivStream.post { vb.ivStream.setImageBitmap(oriented) }
                        vb.overlay.post {
                            vb.overlay.submit(null)
                            vb.overlay.visibility = View.GONE
                        }
                        rearOverlay?.post { rearOverlay?.updateSourceSize(oriented.width, oriented.height) }
                        scheduleDetectionIfPossible(oriented)
                    }
                    else -> {
                        vb.ivStream.post { vb.ivStream.setImageBitmap(oriented) }
                        scheduleDetectionIfPossible(oriented)
                    }
                }
            },
            onStatus = { s -> vb.tvStatus.post { vb.tvStatus.text = s } }
        ).also { it.start() }
    }

    private fun clearLaneOverlay() {
        laneProcessingJob?.cancel(); laneProcessingJob = null
        vb.overlay.submit(null)
        vb.overlay.visibility = View.GONE
    }

    private fun clearRearOverlay() {
        rearOverlay?.submit(null)
        rearOverlay?.visibility = View.GONE
    }

    private fun setSubtitle(text: String) {
        vb.toolbar.subtitle = text
    }

    private fun recordSagoHandled(ts: String) {
        saveLastSagoTs(ts)
        sagoPoller?.setBaseline(ts)
    }

    private fun loadLastSagoTs(): String? = prefs.getString(PREF_LAST_SAGO_TS, null)
    private fun saveLastSagoTs(ts: String) { prefs.edit { putString(PREF_LAST_SAGO_TS, ts) } }

    private fun showOptionsSheet(autoFocusIp: Boolean = false) {
        val dlg = BottomSheetDialog(this)
        val view = layoutInflater.inflate(R.layout.bs_stream_options, null)
        dlg.setContentView(view)

        val etIp   = view.findViewById<android.widget.EditText>(R.id.etIp)
        val rg     = view.findViewById<android.widget.RadioGroup>(R.id.rgSource)
        val rbFront= view.findViewById<android.widget.RadioButton>(R.id.rbFront)
        val rbUsb  = view.findViewById<android.widget.RadioButton>(R.id.rbUsb)
        val spUsb  = view.findViewById<android.widget.Spinner>(R.id.spUsbDev)
        val spSwap = view.findViewById<android.widget.Spinner>(R.id.spSwap)
        val btnOk  = view.findViewById<android.widget.Button>(R.id.btnApply)
        val btnNo  = view.findViewById<android.widget.Button>(R.id.btnCancel)

        spUsb.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, listOf(0, 1, 2))
        spUsb.setSelection(0)
        spSwap.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, listOf(0, 1))
        spSwap.setSelection(frontSwap)

        etIp.setText(prefs.getString("pi_ip", "") ?: "")
        if (autoFocusIp) etIp.post { etIp.requestFocus() }

        fun updateEnables() {
            spUsb.isEnabled = rbUsb.isChecked
            spSwap.isEnabled = rbFront.isChecked
        }
        rg.setOnCheckedChangeListener { _, _ -> updateEnables() }
        updateEnables()

        btnOk.setOnClickListener {
            val ip = etIp.text?.toString()?.trim().orEmpty()
            if (ip.isBlank()) { dlg.dismiss(); return@setOnClickListener }
            if (rbFront.isChecked) {
                val swap = spSwap.selectedItem as Int
                if (openCvReady) startFront(ip, swap)
            } else {
                val dev = spUsb.selectedItem as Int
                if (dev == 0) startRear(ip) else startUsb(ip, dev)
            }
            dlg.dismiss()
        }
        btnNo.setOnClickListener { dlg.dismiss() }
        dlg.show()
    }

    private fun prepareFrameForLane(src: Bitmap): Bitmap = rotateBitmap180(src)
    private fun rotateBitmap180(src: Bitmap): Bitmap {
        val m = Matrix().apply { postRotate(180f, src.width / 2f, src.height / 2f) }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
    }

    private fun rotateDetections180(
        result: RearCamDetectionEngine.RearDetectionResult
    ): RearCamDetectionEngine.RearDetectionResult {
        val rotated = result.detections.map { det ->
            val box = det.box
            val rotatedBox = RectF(
                1f - box.right,
                1f - box.bottom,
                1f - box.left,
                1f - box.top,
            )
            det.copy(box = rotatedBox)
        }
        return result.copy(detections = rotated)
    }

    private fun gapFillWithEMA(current: Bitmap): Bitmap {
        if (current.isRecycled) return Bitmap.createBitmap(1, 1, Bitmap.Config.ARGB_8888)
        val w = current.width
        val h = current.height
        val size = w * h
        val cur = IntArray(size)
        try {
            current.getPixels(cur, 0, w, 0, 0, w, h)
        } catch (_: Throwable) {
            return try { current.copy(Bitmap.Config.ARGB_8888, false) }
            catch (_: Throwable) { Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888) }
        }
        val ema = laneGapEmaBuf
        if (ema == null || laneGapEmaW != w || laneGapEmaH != h) {
            val outBmp = try { current.copy(Bitmap.Config.ARGB_8888, false) }
            catch (_: Throwable) { Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888) }
            laneGapEmaBuf = cur.copyOf()
            laneGapEmaW = w
            laneGapEmaH = h
            return outBmp
        }
        val keep = GAP_EMA_KEEP
        val now = 1f - keep
        val out = IntArray(size)
        for (i in 0 until size) {
            val c = cur[i]
            val e = ema[i]
            val ca = (c ushr 24) and 0xFF
            val cr = (c ushr 16) and 0xFF
            val cg = (c ushr 8)  and 0xFF
            val cb =  c         and 0xFF
            val er = (e ushr 16) and 0xFF
            val eg = (e ushr 8)  and 0xFF
            val eb =  e         and 0xFF
            val r = (cr * now + er * keep).toInt()
            val g = (cg * now + eg * keep).toInt()
            val b = (cb * now + eb * keep).toInt()
            out[i] = (ca shl 24) or (r shl 16) or (g shl 8) or b
        }
        laneGapEmaBuf = out
        laneGapEmaW = w
        laneGapEmaH = h
        return try {
            Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
                setPixels(out, 0, w, 0, 0, w, h)
            }
        } catch (_: Throwable) {
            try { current.copy(Bitmap.Config.ARGB_8888, false) }
            catch (_: Throwable) { Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888) }
        }
    }

    private fun resetLaneGapEma() {
        laneGapEmaBuf = null
        laneGapEmaW = 0
        laneGapEmaH = 0
    }

    private fun blendBitmapsSameSize(prev: Bitmap, curr: Bitmap, alphaPrev: Float): Bitmap {
        if (prev.isRecycled || curr.isRecycled) return curr
        if (prev.width != curr.width || prev.height != curr.height) return curr
        val w = curr.width
        val h = curr.height
        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val paintPrev = Paint().apply { alpha = (alphaPrev * 255).toInt().coerceIn(0,255) }
        val paintCurr = Paint().apply { alpha = (255 - paintPrev.alpha) }
        canvas.drawBitmap(prev, 0f, 0f, paintPrev)
        canvas.drawBitmap(curr, 0f, 0f, paintCurr)
        return out
    }

    // ─────────── "사람이 아주 가까이에 있습니다" 팝업 (토스트, 자동으로 사라짐) ───────────
    private fun showPersonCloseAlert() {
        if (isFinishing) return
        val t = Toast.makeText(this, "사람이 아주 가까이에 있습니다.", Toast.LENGTH_SHORT)
        // 오른쪽 상단에 작게 표시
        t.setGravity(Gravity.TOP or Gravity.END, 40, 120)
        t.show()
    }

    // ─────────── 위험 인물 트래커 ───────────
    private enum class RiskLevel { IDLE, WATCH, DANGER }
    private data class RiskResult(
        val risk: RiskLevel,
        val areaGrowthPerSec: Float,
        val bottomSpeedPerSec: Float,
        val deltaBottom05: Float,
        val ageSec: Float
    )

    private class PersonRiskTracker(
        private val frameW: Int,
        private val frameH: Int
    ) {
        // 접근중 민감도 ↑
        private val EMA_ALPHA = 0.60f
        private val DANGER_AREA_GROWTH_PER_SEC = 0.16f
        private val DANGER_BOTTOM_DELTA_0P5S   = 0.05f

        // 정지 인물 숨김 완화
        private val IDLE_AREA_GROWTH_PER_SEC   = 0.05f
        private val IDLE_BOTTOM_SPEED_PER_SEC  = 0.05f
        private val MIN_AGE_FOR_IDLE_SEC       = 5.0f

        private var firstTsMs: Long = 0L
        private var lastTsMs: Long = 0L
        private var emaArea: Float = 0f
        private var emaBottom: Float = 0f
        private var emaCx: Float = 0f
        private var areaSpeed: Float = 0f
        private var bottomSpeed: Float = 0f
        private var cxSpeed: Float = 0f
        private val bottomHist = ArrayDeque<Pair<Long, Float>>() // (ts, bottom_frac)

        fun update(boxNorm: RectF?, nowMs: Long): RiskResult {
            if (boxNorm == null) {
                val age = if (firstTsMs == 0L) 0f else (lastTsMs - firstTsMs).coerceAtLeast(0) / 1000f
                return RiskResult(RiskLevel.WATCH, 0f, 0f, 0f, age)
            }
            val areaFracNew = (boxNorm.width() * boxNorm.height()).coerceIn(0f, 1f)
            val bottomFracNew = boxNorm.bottom.coerceIn(0f, 1f)
            val cxFracNew = ((boxNorm.left + boxNorm.right) * 0.5f).coerceIn(0f, 1f)

            if (firstTsMs == 0L) {
                firstTsMs = nowMs
                lastTsMs = nowMs
                emaArea = areaFracNew
                emaBottom = bottomFracNew
                emaCx = cxFracNew
                bottomHist.clear()
                bottomHist.addLast(nowMs to bottomFracNew)
                return RiskResult(RiskLevel.WATCH, 0f, 0f, 0f, 0f)
            }

            val dtSec = ((nowMs - lastTsMs).coerceAtLeast(1)).toFloat() / 1000f
            lastTsMs = nowMs

            emaArea = ema(emaArea, areaFracNew, EMA_ALPHA)
            emaBottom = ema(emaBottom, bottomFracNew, EMA_ALPHA)
            emaCx = ema(emaCx, cxFracNew, EMA_ALPHA)

            areaSpeed = (areaFracNew - emaArea) / dtSec
            bottomSpeed = (bottomFracNew - emaBottom) / dtSec
            cxSpeed = (cxFracNew - emaCx) / dtSec

            bottomHist.addLast(nowMs to bottomFracNew)
            val cutoff = nowMs - 800
            while (bottomHist.isNotEmpty() && bottomHist.first().first < cutoff) bottomHist.removeFirst()

            val windowStart = nowMs - 500
            var earliest: Float? = null
            var latest: Float? = null
            for ((ts, v) in bottomHist) {
                if (ts <= windowStart) earliest = v
                if (ts >= windowStart) latest = v
            }
            val deltaBottom05 = if (earliest != null && latest != null) latest!! - earliest!! else 0f
            val ageSec = ((nowMs - firstTsMs).coerceAtLeast(0)).toFloat() / 1000f

            val isDanger = (areaSpeed >= DANGER_AREA_GROWTH_PER_SEC && ageSec <= 2.0f) ||
                    (deltaBottom05 >= DANGER_BOTTOM_DELTA_0P5S)
            val isIdle = (ageSec >= MIN_AGE_FOR_IDLE_SEC &&
                    abs(areaSpeed) <= IDLE_AREA_GROWTH_PER_SEC &&
                    abs(bottomSpeed) <= IDLE_BOTTOM_SPEED_PER_SEC)

            val risk = when {
                isDanger -> RiskLevel.DANGER
                isIdle   -> RiskLevel.IDLE
                else     -> RiskLevel.WATCH
            }
            return RiskResult(risk, areaSpeed, bottomSpeed, deltaBottom05, ageSec)
        }

        private fun ema(prev: Float, cur: Float, a: Float) = a * cur + (1f - a) * prev
    }
}
