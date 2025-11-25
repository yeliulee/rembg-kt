package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.awt.image.BufferedImage
import kotlin.math.exp

/**
 * BiRefNet-General session for background removal.
 */
open class BiRefNetSessionGeneral(
    modelName: String,
    env: OrtEnvironment,
    sessionOptions: OrtSession.SessionOptions,
    modelSource: ModelSource = ModelSource.AutoDownload,
    vararg args: Any?
) : BaseSession(modelName, env, sessionOptions, modelSource, *args) {

    private fun sigmoid(x: Float): Float = 1.0f / (1.0f + exp(-x))

    override fun predict(img: BufferedImage, vararg args: Any?): List<BufferedImage> {
        val inputs = normalize(
            img,
            floatArrayOf(0.485f, 0.456f, 0.406f),
            floatArrayOf(0.229f, 0.224f, 0.225f),
            Pair(1024, 1024)
        )

        val outputs = innerSession.run(inputs)
        @Suppress("UNCHECKED_CAST")
        val outputTensor = outputs[0].value as Array<Array<Array<FloatArray>>>
        
        // Apply sigmoid and process
        val pred = outputTensor[0][0]
        var maxVal = Float.MIN_VALUE
        var minVal = Float.MAX_VALUE
        
        for (row in pred) {
            for (value in row) {
                val sigValue = sigmoid(value)
                if (sigValue > maxVal) maxVal = sigValue
                if (sigValue < minVal) minVal = sigValue
            }
        }
        
        // Normalize and create mask
        val maskData = ByteArray(pred.size * pred[0].size)
        var idx = 0
        for (row in pred) {
            for (value in row) {
                val normalized = (sigmoid(value) - minVal) / (maxVal - minVal)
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
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx"

    override fun getModelHash(): String = "7a35a0141cbbc80de11d9c9a28f52697"

    override fun name(): String = "birefnet-general"
}
