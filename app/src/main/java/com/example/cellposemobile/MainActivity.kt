package com.example.cellposemobile

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.view.MotionEvent
import android.widget.Button
import android.widget.ImageView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import org.opencv.android.OpenCVLoader
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.io.InputStream
import java.nio.FloatBuffer
import java.util.Collections

class MainActivity : AppCompatActivity() {

    private lateinit var cellpose: CellposeNet
    private lateinit var imageView: ImageView
    private var isOpenCVReady = false

    private var currentBitmap: Bitmap? = null
    private var currentOriginalWidth: Int = 0
    private var currentOriginalHeight: Int = 0

    private lateinit var ortEnv: ai.onnxruntime.OrtEnvironment
    private lateinit var milSession: ai.onnxruntime.OrtSession
    private var currentMalignantProb: Float = 0.0f
    private var currentSliderThreshold: Float = 0.5f

    private var lastMaskData: FloatArray? = null
    private var lastFinalLabels: IntArray? = null
    private var lastNumLabels: Int = 0
    private var lastLabelColors: IntArray? = null
    private var lastColorMask: Bitmap? = null
    private var lastOverlayMask: Bitmap? = null // 模式B：原图衬底+半透明高亮胞
    private var currentViewMode = 0             // 0: 黑底, 1: 融合高亮

    private val pickImageLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        uri?.let {
            val inputStream: InputStream? = contentResolver.openInputStream(uri)
            val bitmap = BitmapFactory.decodeStream(inputStream)
            inputStream?.close()

            if (bitmap != null) {
                currentBitmap = bitmap
                currentOriginalWidth = bitmap.width
                currentOriginalHeight = bitmap.height
                imageView.setImageBitmap(bitmap)

                lastColorMask = null
                lastOverlayMask = null
                lastFinalLabels = null // 顺便清空标签数组，防止换图后点击报错
                currentViewMode = 0    // 重置为默认的黑底掩码状态

                // 🌟 【新增：按钮文字重置】
                // 恢复为你 XML 里自定义的名字“视图切换”（或者你自己定的名字）
                findViewById<Button>(R.id.btnToggleView)?.text = "视图切换"

                findViewById<TextView>(R.id.tvTotalCount)?.text = "总数: --"
                findViewById<TextView>(R.id.tvAvgArea)?.text = "均面积: -- px"
                findViewById<TextView>(R.id.tvCancerRisk)?.text = "初筛综合评估: 等待推理..."
                findViewById<TextView>(R.id.tvCellDetail)?.text = "选中信息: 点击下方细胞查看详细指标"
                val tvAlertBanner = findViewById<TextView>(R.id.tvAlertBanner)
                tvAlertBanner?.text = "状态: 图片载入成功，等待推理"
                tvAlertBanner?.setBackgroundColor(Color.parseColor("#EEEEEE"))
                tvAlertBanner?.setTextColor(Color.parseColor("#555555"))

                Toast.makeText(this, "图片载入成功，分辨率: ${bitmap.width}x${bitmap.height}", Toast.LENGTH_SHORT).show()
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        if (OpenCVLoader.initDebug()) {
            isOpenCVReady = true
        } else {
            Toast.makeText(this, "OpenCV 初始化失败", Toast.LENGTH_LONG).show()
        }

        try {
            cellpose = CellposeNet(this)
            ortEnv = ai.onnxruntime.OrtEnvironment.getEnvironment()
            val options = ai.onnxruntime.OrtSession.SessionOptions()
            val modelBytes = assets.open("mil_breast_cancer_model.onnx").readBytes()
            milSession = ortEnv.createSession(modelBytes, options)
        } catch (e: Exception) {
            Toast.makeText(this, "模型群加载失败: ${e.message}", Toast.LENGTH_LONG).show()
        }

        imageView = findViewById(R.id.cellImageView)

        val btnSelect = findViewById<Button>(R.id.btnSelect)
        val btnInference = findViewById<Button>(R.id.btnInference)
        val sbThreshold = findViewById<SeekBar>(R.id.sbThreshold)

        btnSelect.setOnClickListener {
            pickImageLauncher.launch("image/*")
        }

        btnInference.setOnClickListener {
            val bitmapToProcess = currentBitmap
            if (bitmapToProcess != null) {
                if (isOpenCVReady) {
                    runInference(bitmapToProcess)
                } else {
                    Toast.makeText(this, "OpenCV 还没准备好", Toast.LENGTH_SHORT).show()
                }
            } else {
                Toast.makeText(this, "请先选择一张细胞图片", Toast.LENGTH_SHORT).show()
            }
        }
        // 🌟 绑定切换视图按钮
        // 🌟 重新绑定的视图切换按钮逻辑
        val btnToggleView = findViewById<Button>(R.id.btnToggleView)
        btnToggleView?.setOnClickListener {
            // 1. 核心拦截：检查全局变量是否有图，如果为 null 说明推理确实没跑完
            if (lastColorMask == null || lastOverlayMask == null) {
                Toast.makeText(this, "请点击开始推理，等待推理完成后再切换视图", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            // 2. 状态翻转：0 变 1，1 变 0
            currentViewMode = 1 - currentViewMode

            // 3. 根据状态数字极速切换画布，并更新按钮文字
            if (currentViewMode == 0) {
                imageView.setImageBitmap(lastColorMask)
                btnToggleView.text = "黑底掩码" // 动态改变文字提示用户
                Toast.makeText(this, "已切换至：纯色细胞实例掩码", Toast.LENGTH_SHORT).show()
            } else {
                imageView.setImageBitmap(lastOverlayMask)
                btnToggleView.text = "原图融合" // 动态改变文字提示用户
                Toast.makeText(this, "已切换至：原图衬底+半透明荧光", Toast.LENGTH_SHORT).show()
            }
        }
        sbThreshold?.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                currentSliderThreshold = progress / 100.0f
                updateAlertBanner()
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        imageView.setOnTouchListener { v, event ->
            if (event.action == MotionEvent.ACTION_DOWN) {
                v.performClick()
                val labels = lastFinalLabels ?: return@setOnTouchListener false

                val matrix = FloatArray(9)
                imageView.imageMatrix.getValues(matrix)
                val transX = matrix[Matrix.MTRANS_X]
                val transY = matrix[Matrix.MTRANS_Y]
                val scaleX = matrix[Matrix.MSCALE_X]
                val scaleY = matrix[Matrix.MSCALE_Y]

                val realImgX = ((event.x - transX) / scaleX).toInt()
                val realImgY = ((event.y - transY) / scaleY).toInt()

                if (currentOriginalWidth > 0 && currentOriginalHeight > 0) {
                    val imgX = (realImgX * (256.0 / currentOriginalWidth)).toInt()
                    val imgY = (realImgY * (256.0 / currentOriginalHeight)).toInt()

                    if (imgX in 0..255 && imgY in 0..255) {
                        var labelId = labels[imgY * 256 + imgX]

                        if (labelId == 0) {
                            labelId = findNearestLabel(labels, imgX, imgY, 256, 256)
                        }

                        if (labelId > 0) {
                            calculateDetailedMetrics(labelId)
                        } else {
                            val resetBmp = if (currentViewMode == 1) lastOverlayMask else lastColorMask
                            resetBmp?.let { imageView.setImageBitmap(it) }

                            findViewById<TextView>(R.id.tvCellDetail)?.text = "选中信息: 点击下方细胞查看详细指标"
                        }
                    }
                }
            }
            true
        }
    }

    private fun updateAlertBanner() {
        val tvAlertBanner = findViewById<TextView>(R.id.tvAlertBanner) ?: return
        if (lastFinalLabels == null) return

        if (currentMalignantProb >= currentSliderThreshold) {
            tvAlertBanner.text = "🚨【高风险警告】：当前切片疑似恶性异型细胞聚集！"
            tvAlertBanner.setBackgroundColor(Color.parseColor("#D32F2F"))
            tvAlertBanner.setTextColor(Color.WHITE)
        } else {
            tvAlertBanner.text = "✅【提示】：当前切片在安全设定阈值内"
            tvAlertBanner.setBackgroundColor(Color.parseColor("#388E3C"))
            tvAlertBanner.setTextColor(Color.WHITE)
        }
    }

    private fun findNearestLabel(labels: IntArray, x: Int, y: Int, w: Int, h: Int): Int {
        val radius = 3
        for (r in 1..radius) {
            for (dy in -r..r) {
                for (dx in -r..r) {
                    val ny = (y + dy).coerceIn(0, h - 1)
                    val nx = (x + dx).coerceIn(0, w - 1)
                    val id = labels[ny * w + nx]
                    if (id > 0) return id
                }
            }
        }
        return 0
    }

    private fun runInference(bitmap: Bitmap) {
        try {
            Toast.makeText(this, "AI 矩阵并行推理中...", Toast.LENGTH_SHORT).show()

            val scaledBitmap = Bitmap.createScaledBitmap(bitmap, 256, 256, true)
            val maskData = cellpose.predict(scaledBitmap)
            this.lastMaskData = maskData

            val colorResult256 = processWithCellposeFullLogic(maskData, bitmap)

            val finalColorMask = Bitmap.createScaledBitmap(colorResult256, currentOriginalWidth, currentOriginalHeight, false)
            this.lastColorMask = finalColorMask

            imageView.setImageBitmap(finalColorMask)
            Toast.makeText(this, "系统一体化初筛演进完成！", Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            Toast.makeText(this, "推理失败: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun processWithCellposeFullLogic(threeChannelData: FloatArray, originalBitmap: Bitmap): Bitmap {
        val h = 256; val w = 256; val size = h * w

        val dy = FloatArray(size)
        val dx = FloatArray(size)
        val prob = FloatArray(size)
        val startTime = System.currentTimeMillis()
        var tPre: Long = 0; var tInference: Long = 0; var tPost: Long = 0
        System.arraycopy(threeChannelData, 0 * size, dy, 0, size)
        System.arraycopy(threeChannelData, 1 * size, dx, 0, size)
        System.arraycopy(threeChannelData, 2 * size, prob, 0, size)

        for (i in 0 until size) {
            val mag = Math.sqrt((dx[i] * dx[i] + dy[i] * dy[i]).toDouble()).toFloat()
            if (mag > 1e-4f) {
                dx[i] /= mag
                dy[i] /= mag
            }
        }

        val iters = 60
        val step = 0.5f
        val currentX = FloatArray(size) { (it % w).toFloat() }
        val currentY = FloatArray(size) { (it / w).toFloat() }

        for (n in 0 until iters) {
            for (i in 0 until size) {
                if (prob[i] > 0.3f) {
                    val iy = currentY[i].toInt().coerceIn(0, h - 1)
                    val ix = currentX[i].toInt().coerceIn(0, w - 1)
                    currentY[i] += dy[iy * w + ix] * step
                    currentX[i] += dx[iy * w + ix] * step
                }
            }
        }
        tPre = System.currentTimeMillis() - startTime
        val startInference = System.currentTimeMillis()
        val heatmap = IntArray(size)
        var maxHeat = 0
        for (i in 0 until size) {
            if (prob[i] > 0.5f) {
                val fy = currentY[i].toInt().coerceIn(0, h - 1)
                val fx = currentX[i].toInt().coerceIn(0, w - 1)
                heatmap[fy * w + fx]++
                if (heatmap[fy * w + fx] > maxHeat) maxHeat = heatmap[fy * w + fx]
            }
        }

        val dynamicThreshold = (maxHeat * 0.3).toInt().coerceIn(2, 10)
        val seedMat = Mat(h, w, CvType.CV_8UC1)
        val seedData = ByteArray(size)
        for (i in 0 until size) {
            seedData[i] = if (heatmap[i] >= dynamicThreshold) 255.toByte() else 0.toByte()
        }
        seedMat.put(0, 0, seedData)

        val labelsMat = Mat()
        val numLabels = Imgproc.connectedComponents(seedMat, labelsMat)
        val seedLabels = IntArray(size)
        labelsMat.get(0, 0, seedLabels)

        val tempLabels = IntArray(size)
        for (i in 0 until size) {
            val fy = currentY[i].toInt().coerceIn(0, h - 1)
            val fx = currentX[i].toInt().coerceIn(0, w - 1)
            tempLabels[i] = seedLabels[fy * w + fx]
        }

        for (iter in 0 until 5) {
            var changed = false
            for (i in 0 until size) {
                if (prob[i] > 0.2f && tempLabels[i] == 0) {
                    val y = i / w; val x = i % w
                    search@for (oy in -1..1) {
                        for (ox in -1..1) {
                            val ny = (y + oy).coerceIn(0, h - 1)
                            val nx = (x + ox).coerceIn(0, w - 1)
                            val lid = tempLabels[ny * w + nx]
                            if (lid > 0) {
                                tempLabels[i] = lid
                                changed = true
                                break@search
                            }
                        }
                    }
                }
            }
            if (!changed) break
        }

        val totalCells = numLabels - 1
        var totalPixels = 0
        for (lid in tempLabels) { if (lid > 0) totalPixels++ }
        val avgArea = if (totalCells > 0) totalPixels.toDouble() / totalCells else 0.0

        // =====================================================================
        // 🌟 重构：精准无损 NCHW 序列化对齐
        // =====================================================================
        try {
            if (totalCells >= 5) {
                val patchChannels = 3
                val patchSize = 32
                val singlePatchElements = patchChannels * patchSize * patchSize
                val milFlattenedInput = FloatArray(totalCells * singlePatchElements)

                val originalMat = Mat()
                org.opencv.android.Utils.bitmapToMat(originalBitmap, originalMat)
                Imgproc.cvtColor(originalMat, originalMat, Imgproc.COLOR_RGBA2RGB)
                val scaleW = originalBitmap.width.toDouble() / 256.0
                val scaleH = originalBitmap.height.toDouble() / 256.0

                for (cellId in 1 until numLabels) {
                    val cellIdx = cellId - 1
                    val offset = cellIdx * singlePatchElements

                    val cellCoordinates = mutableListOf<Point>()
                    for (i in 0 until size) {
                        if (tempLabels[i] == cellId) {
                            val y256 = i / w
                            val x256 = i % w
                            cellCoordinates.add(Point(x256 * scaleW, y256 * scaleH))
                        }
                    }

                    if (cellCoordinates.isNotEmpty()) {
                        val matOfPoint = MatOfPoint().apply { fromList(cellCoordinates) }
                        val rect = Imgproc.boundingRect(matOfPoint)
                        matOfPoint.release()

                        rect.x = rect.x.coerceIn(0, originalMat.cols() - 1)
                        rect.y = rect.y.coerceIn(0, originalMat.rows() - 1)
                        rect.width = rect.width.coerceIn(1, originalMat.cols() - rect.x)
                        rect.height = rect.height.coerceIn(1, originalMat.rows() - rect.y)

                        val cellRoi = Mat(originalMat, rect)
                        val resizedCell = Mat()
                        Imgproc.resize(cellRoi, resizedCell, Size(32.0, 32.0))

                        for (row in 0 until 32) {
                            for (col in 0 until 32) {
                                val pixelData = resizedCell.get(row, col)
                                val r = pixelData[0].toFloat() / 255.0f
                                val g = pixelData[1].toFloat() / 255.0f
                                val b = pixelData[2].toFloat() / 255.0f

                                val rDest = offset + 0 * 1024 + row * 32 + col
                                val gDest = offset + 1 * 1024 + row * 32 + col
                                val bDest = offset + 2 * 1024 + row * 32 + col

                                milFlattenedInput[rDest] = r
                                milFlattenedInput[gDest] = g
                                milFlattenedInput[bDest] = b
                            }
                        }
                        cellRoi.release()
                        resizedCell.release()
                    }
                }
                originalMat.release()

                val floatBuffer = FloatBuffer.wrap(milFlattenedInput)
                val inputShape = longArrayOf(totalCells.toLong(), 3L, 32L, 32L)
                val inputTensor = ai.onnxruntime.OnnxTensor.createTensor(ortEnv, floatBuffer, inputShape)

                val inputs = Collections.singletonMap("input_features", inputTensor)
                milSession.run(inputs).use { results ->
                    val logits = results.get(0).value as Array<FloatArray>
                    val expBenign = Math.exp(logits[0][0].toDouble())
                    val expMalignant = Math.exp(logits[0][1].toDouble())

                    currentMalignantProb = (expMalignant / (expBenign + expMalignant)).toFloat()
                }
                inputTensor.close()
            } else {
                currentMalignantProb = 0.0f
            }
        } catch (e: Exception) {
            android.util.Log.e("MIL_ONNX_ERR", "多示例推理崩溃: ${e.message}")
            e.printStackTrace()
        }
        tInference = System.currentTimeMillis() - startInference
        val startPost = System.currentTimeMillis()
        runOnUiThread {
            findViewById<TextView>(R.id.tvTotalCount)?.text = "总数: $totalCells"
            findViewById<TextView>(R.id.tvAvgArea)?.text = "均面积: ${String.format("%.1f", avgArea)} px"
            findViewById<TextView>(R.id.tvCancerRisk)?.text = "初筛综合评估: 多示例计算恶性概率为 ${String.format(java.util.Locale.US, "%.1f%%", currentMalignantProb * 100)}"
            updateAlertBanner()
        }

        val labelColors = IntArray(numLabels)
        labelColors[0] = Color.BLACK
        for (i in 1 until numLabels) {
            labelColors[i] = Color.rgb((100..255).random(), (100..255).random(), (100..255).random())
        }

        val finalPixels = IntArray(size)
        for (i in 0 until size) {
            val lid = tempLabels[i]
            finalPixels[i] = if (lid > 0) labelColors[lid] else Color.BLACK
        }

        val colorBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        colorBmp.setPixels(finalPixels, 0, w, 0, 0, w, h)

        // =====================================================================
        // 🌟 核心新增：无损双视图生成与内存全局挂载 🌟
        // =====================================================================
        var maskMatBig: Mat? = null
        var originalMat: Mat? = null
        var blendedMat: Mat? = null
        try {
            // 【模式 A】 放大生成纯黑底彩色掩码大图
            val finalColorMask = Bitmap.createScaledBitmap(colorBmp, currentOriginalWidth, currentOriginalHeight, false)

            // 【模式 B】 基于 OpenCV 快速进行原图衬底 + 40% 有色半透明图融合
            maskMatBig = Mat()
            originalMat = Mat()
            blendedMat = Mat()

            org.opencv.android.Utils.bitmapToMat(finalColorMask, maskMatBig)
            org.opencv.android.Utils.bitmapToMat(originalBitmap, originalMat)

            Imgproc.cvtColor(maskMatBig, maskMatBig, Imgproc.COLOR_RGBA2RGB)
            Imgproc.cvtColor(originalMat, originalMat, Imgproc.COLOR_RGBA2RGB)

            // 密集代数运算：Blended = Original * 1.0 + Mask * 0.4
            Core.addWeighted(originalMat, 1.0, maskMatBig, 0.4, 0.0, blendedMat)

            val overlayBmp = Bitmap.createBitmap(currentOriginalWidth, currentOriginalHeight, Bitmap.Config.ARGB_8888)
            org.opencv.android.Utils.matToBitmap(blendedMat, overlayBmp)

            // 🌟 将局部图锁入全局共享变量（防止按钮点击被拦截）
            this.lastColorMask = finalColorMask
            this.lastOverlayMask = overlayBmp

        } catch (e: Exception) {
            android.util.Log.e("VIEW_MODE_ERR", "双视图矩阵融合失败: ${e.message}")
        } finally {
            // 严格释放大图 Native 内存，防止 C++ 堆崩溃
            maskMatBig?.release()
            originalMat?.release()
            blendedMat?.release()
        }

        this.lastFinalLabels = tempLabels
        this.lastNumLabels = numLabels
        this.lastLabelColors = labelColors
        seedMat.release()
        labelsMat.release()

        // 🌟 根据当前用户的选择动态展示对应视图
        runOnUiThread {
            imageView.setImageBitmap(if (currentViewMode == 0) this.lastColorMask else this.lastOverlayMask)
        }
        tPost = System.currentTimeMillis() - startPost
        val totalTime = System.currentTimeMillis() - startTime
        android.util.Log.d("PerfTest", "前处理:${tPre}ms, 推理:${tInference}ms, 后处理:${tPost}ms, 全链路:${totalTime}ms")
        return colorBmp
    }

    private fun calculateDetailedMetrics(targetId: Int) {
        val labels = lastFinalLabels ?: return
        val w = 256
        val h = 256
        val size = w * h

        // =====================================================================
        // 🌟 核心视觉重构：自适应当前视图进行点击高亮
        // =====================================================================
        try {
            // 1. 决定基底图像：如果当前是原图模式(1)就用 lastOverlayMask，否则用黑底掩码(0)
            val baseBitmap = if (currentViewMode == 1) lastOverlayMask else lastColorMask

            if (baseBitmap != null) {
                val baseMat = Mat()
                org.opencv.android.Utils.bitmapToMat(baseBitmap, baseMat)

                // 2. 在 256x256 尺度下寻找目标细胞的像素
                val cellMaskSmall = Mat.zeros(Size(w.toDouble(), h.toDouble()), CvType.CV_8UC1)
                val maskDataSmall = ByteArray(size)
                for (i in labels.indices) {
                    if (labels[i] == targetId) maskDataSmall[i] = 255.toByte()
                }
                cellMaskSmall.put(0, 0, maskDataSmall)

                // 3. 将单细胞掩码无损放大到当前手机显示的大图尺寸
                val cellMaskBig = Mat()
                Imgproc.resize(cellMaskSmall, cellMaskBig, Size(currentOriginalWidth.toDouble(), currentOriginalHeight.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)

                // 4. 将选中的细胞区域直接染成红色 (R=255, G=0, B=0, A=255)
                // baseMat.setTo 配合掩码，只会修改 cellMaskBig 里面值为 255（即选中细胞）的像素，其余全图完全不动！
                baseMat.setTo(Scalar(255.0, 0.0, 0.0, 255.0), cellMaskBig)

                // 5. 导出并刷新界面
                val highlightBmp = Bitmap.createBitmap(currentOriginalWidth, currentOriginalHeight, Bitmap.Config.ARGB_8888)
                org.opencv.android.Utils.matToBitmap(baseMat, highlightBmp)

                runOnUiThread {
                    imageView.setImageBitmap(highlightBmp)
                }

                // 释放临时大矩阵，防 Native 溢出
                baseMat.release()
                cellMaskSmall.release()
                cellMaskBig.release()
            }
        } catch (e: Exception) {
            android.util.Log.e("HIGHLIGHT_ERR", "点击高亮融合失败: ${e.message}")
        }

        // =====================================================================
        // 📐 以下保留你原本的 OpenCV 几何形态学指标计算（凸度、圆度、面积）
        // =====================================================================
        val cellMask = Mat.zeros(Size(w.toDouble(), h.toDouble()), CvType.CV_8UC1)
        val maskData = ByteArray(w * h)
        for (i in labels.indices) {
            if (labels[i] == targetId) maskData[i] = 255.toByte()
        }
        cellMask.put(0, 0, maskData)

        val bigMask = Mat()
        val scale = 4.0
        val newSize = Size(w * scale, h * scale)
        Imgproc.resize(cellMask, bigMask, newSize, 0.0, 0.0, Imgproc.INTER_LINEAR)
        Imgproc.threshold(bigMask, bigMask, 100.0, 255.0, Imgproc.THRESH_BINARY)

        val contours = mutableListOf<MatOfPoint>()
        val hierarchy = Mat()
        Imgproc.findContours(bigMask, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_TC89_L1)

        if (contours.isNotEmpty()) {
            val mainContour = contours.maxByOrNull { Imgproc.contourArea(it) } ?: contours[0]
            val area = Imgproc.contourArea(mainContour)
            val mat2f = MatOfPoint2f(*mainContour.toArray())
            val perimeter = Imgproc.arcLength(mat2f, true)

            val hullInt = MatOfInt()
            Imgproc.convexHull(mainContour, hullInt)
            val hullPoints = hullInt.toList().map { mainContour.toArray()[it] }
            val hullMat = MatOfPoint().apply { fromList(hullPoints) }
            val hullArea = Imgproc.contourArea(hullMat)

            val solidity = if (hullArea > 0) area / hullArea else 1.0
            val circularity = if (perimeter > 0) (4 * Math.PI * area) / (perimeter * perimeter) else 1.0

            runOnUiThread {
                val realArea = area / (scale * scale)
                val infoText = """
                ID:$targetId | 面积:${realArea.toInt()}px
                凸度:${String.format(java.util.Locale.US, "%.2f", Math.min(1.0, solidity))} | 圆度:${String.format(java.util.Locale.US, "%.2f", Math.min(1.0, circularity))}
            """.trimIndent()
                findViewById<TextView>(R.id.tvCellDetail)?.text = infoText
            }
            mat2f.release()
            hullMat.release()
        }
        cellMask.release()
        bigMask.release()
        hierarchy.release()
    }
}