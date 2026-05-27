    package com.example.cellposemobile

    import android.content.Context
    import android.graphics.Bitmap
    import android.graphics.Color
    import ai.onnxruntime.OnnxTensor
    import ai.onnxruntime.OrtEnvironment
    import ai.onnxruntime.OrtSession
    import java.nio.FloatBuffer
    import java.util.Collections
    import java.io.File
    import java.io.FileOutputStream

    class CellposeNet(context: Context) {
        private val env = OrtEnvironment.getEnvironment()
        private lateinit var session: OrtSession

        init {
            try {
                // 1. 确定文件路径
                val modelFile = File(context.filesDir, "cellpose_int8.onnx")

                // 2. 搬运模型：只有不存在时才搬运
                if (!modelFile.exists()) {
                    android.util.Log.d("CellposeNet", "检测到模型不存在，开始从 assets 搬运...")
                    context.assets.open("cellpose_int8.onnx").use { input ->
                        FileOutputStream(modelFile).use { output ->
                            input.copyTo(output)
                            output.flush()
                            output.fd.sync() // 确保数据物理落盘
                        }
                    }
                    modelFile.setReadable(true, false) // 赋予读取权限
                    android.util.Log.d("CellposeNet", "模型搬运完成！")
                    Thread.sleep(500) // 稳一手，给系统同步时间
                }

                // 3. 核心加载：这里只加载一次！
                if (modelFile.exists() && modelFile.canRead()) {
                    android.util.Log.d("CellposeNet", "准备创建 ONNX Session...")
                    session = env.createSession(modelFile.absolutePath)
                    android.util.Log.d("CellposeNet", "恭喜！ONNX Session 加载成功！")
                } else {
                    android.util.Log.e("CellposeNet", "错误：模型文件不可读或不存在")
                }

            } catch (e: Exception) {
                android.util.Log.e("CellposeNet", "初始化失败，详细原因: ${e.message}")
                e.printStackTrace()
            }
        }



        /**
         * 输入彩色 Bitmap，输出 256x256 的细胞概率图
         */
        fun predict(bitmap: Bitmap): FloatArray {
            // 1. 强制缩放到模型导出的尺寸 256x256
            val resizedBitmap = Bitmap.createScaledBitmap(bitmap, 256, 256, true)

            // 2. 准备 FloatBuffer [1 * 3 * 256 * 256]
            val imgData = FloatBuffer.allocate(1 * 3 * 256 * 256)
            imgData.rewind()

            val pixels = IntArray(256 * 256)
            resizedBitmap.getPixels(pixels, 0, 256, 0, 0, 256, 256)

            // 3. 归一化并按 CHW (通道, 高, 宽) 排布
            for (pixel in pixels) imgData.put(Color.red(pixel) / 255.0f)
            for (pixel in pixels) imgData.put(Color.green(pixel) / 255.0f)
            for (pixel in pixels) imgData.put(Color.blue(pixel) / 255.0f)

            imgData.rewind()

            // 4. 封装成 Tensor 并运行
            val inputName = session.inputNames.first()
            val inputShape = longArrayOf(1, 3, 256, 256)
            val inputTensor = OnnxTensor.createTensor(env, imgData, inputShape)

            val result = session.run(Collections.singletonMap(inputName, inputTensor))

            // 明确输出结构 [Batch][Channel][Height][Width]
            val outputRaw = result[0].value as Array<*>
            val allChannels = outputRaw[0] as Array<Array<FloatArray>> // [3][256][256]

            val numChannels = 3
            val h = 256
            val w = 256
            val flatOutput = FloatArray(numChannels * h * w)

            // 依次拷贝三个通道的数据
            for (c in 0 until numChannels) {
                for (i in 0 until h) {
                    System.arraycopy(allChannels[c][i], 0, flatOutput, c * h * w + i * w, w)
                }
            }

            inputTensor.close()
            result.close()// 5. 处理输出 (解决 float[][] 转换问题的核心代码)

            return flatOutput
        }

        fun close() {
            session.close()
            env.close()
        }
    }
