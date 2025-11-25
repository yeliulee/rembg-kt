package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.awt.image.BufferedImage

/**
 * DIS (Dichotomous Image Segmentation) session for anime images.
 */
open class DisSession(
    modelName: String,
    env: OrtEnvironment,
    sessionOptions: OrtSession.SessionOptions,
    modelSource: ModelSource = ModelSource.AutoDownload,
    vararg args: Any?
) : BaseSession(modelName, env, sessionOptions, modelSource, *args) {

    override fun predict(img: BufferedImage, vararg args: Any?): List<BufferedImage> {
        val inputs = normalize(
            img,
            floatArrayOf(0.485f, 0.456f, 0.406f),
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
        
        // Normalize and create mask
        val maskData = ByteArray(pred.size * pred[0].size)
        var idx = 0
        for (row in pred) {
            for (value in row) {
                val normalized = (value - minVal) / (maxVal - minVal)
                maskData[idx++] = (normalized * 255).toInt().toByte()
            }
        }
        
        // Create Mat and resize
        val mask = Mat(pred.size, pred[0].size, CvType.CV_8UC1)
        mask.put(0, 0, maskData)
        
        val resized = Mat()
        Imgproc.resize(mask, resized, Size(img.width.toDouble(), img.height.toDouble()), 0.0, 0.0, Imgproc.INTER_LANCZOS4)
        
        val result = matToBufferedImage(resized)
        
        // Clean up
        inputs.values.forEach { it.close() }
        outputs.forEach { it.value?.close() }
        mask.release()
        resized.release()
        
        return listOf(result)
    }

    override fun getModelUrl(): String =
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx"

    override fun getModelHash(): String = "6f184e756bb3bd901c8849220a83e38e"

    override fun name(): String = "isnet-anime"
}
