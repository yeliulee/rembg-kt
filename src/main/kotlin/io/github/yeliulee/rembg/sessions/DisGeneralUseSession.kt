package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.awt.image.BufferedImage

/**
 * DIS General Use session for general purpose image segmentation.
 */
class DisGeneralUseSession(
    modelName: String,
    env: OrtEnvironment,
    sessionOptions: OrtSession.SessionOptions,
    modelSource: ModelSource = ModelSource.AutoDownload,
    vararg args: Any?
) : BaseSession(modelName, env, sessionOptions, modelSource, *args) {

    override fun predict(img: BufferedImage, vararg args: Any?): List<BufferedImage> {
        val inputs = normalize(
            img,
            floatArrayOf(0.5f, 0.5f, 0.5f),
            floatArrayOf(1.0f, 1.0f, 1.0f),
            Pair(1024, 1024)
        )

        val outputs = innerSession.run(inputs)
        @Suppress("UNCHECKED_CAST")
        val outputTensor = outputs[0].value as Array<Array<Array<FloatArray>>>
        
        val pred = outputTensor[0][0]
        var maxVal = Float.MIN_VALUE
        var minVal = Float.MAX_VALUE
        
        for (row in pred) {
            for (value in row) {
                if (value > maxVal) maxVal = value
                if (value < minVal) minVal = value
            }
        }
        
        val normalizedPred = Array(pred.size) { i ->
            FloatArray(pred[i].size) { j ->
                ((pred[i][j] - minVal) / (maxVal - minVal)).coerceIn(0f, 1f)
            }
        }
        
        val mask = Mat(normalizedPred.size, normalizedPred[0].size, CvType.CV_8UC1)
        val maskData = ByteArray(normalizedPred.size * normalizedPred[0].size)
        var idx = 0
        for (row in normalizedPred) {
            for (value in row) {
                maskData[idx++] = (value * 255).toInt().toByte()
            }
        }
        mask.put(0, 0, maskData)
        
        val resized = Mat()
        Imgproc.resize(mask, resized, Size(img.width.toDouble(), img.height.toDouble()), 0.0, 0.0, Imgproc.INTER_LANCZOS4)
        
        val result = matToBufferedImage(resized)
        
        mask.release()
        resized.release()
        
        return listOf(result)
    }

    override fun getModelUrl(): String =
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"

    override fun getModelHash(): String = "fc16ebd8b0c10d971d3513d564d01e29"

    override fun name(): String = "isnet-general-use"
}
