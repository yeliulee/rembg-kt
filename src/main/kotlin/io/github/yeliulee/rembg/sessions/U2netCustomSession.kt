package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.awt.image.BufferedImage

/**
 * U2Net Custom session for using custom U2Net models.
 * Requires a custom model path to be provided.
 */
class U2netCustomSession(
    modelName: String,
    env: OrtEnvironment,
    sessionOptions: OrtSession.SessionOptions,
    modelSource: ModelSource,
    vararg args: Any?
) : BaseSession(modelName, env, sessionOptions, modelSource, *args) {

    init {
        // Verify that a custom model source is provided
        if (modelSource is ModelSource.AutoDownload) {
            throw IllegalArgumentException("U2netCustomSession requires a custom model source (Path, Bytes, Stream, or Buffer)")
        }
    }

    override fun predict(img: BufferedImage, vararg args: Any?): List<BufferedImage> {
        val inputs = normalize(
            img,
            floatArrayOf(0.485f, 0.456f, 0.406f),
            floatArrayOf(0.229f, 0.224f, 0.225f),
            Pair(320, 320)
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

    override fun getModelUrl(): String {
        throw UnsupportedOperationException("Custom session does not support auto-download")
    }

    override fun getModelHash(): String {
        throw UnsupportedOperationException("Custom session does not support auto-download")
    }

    override fun name(): String = "u2net_custom"
}
