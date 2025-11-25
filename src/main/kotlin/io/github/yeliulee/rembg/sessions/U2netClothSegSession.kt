package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.awt.image.BufferedImage
import kotlin.math.exp

/**
 * U2Net Cloth Segmentation session for segmenting clothing items.
 * Supports upper, lower, and full cloth segmentation.
 */
class U2netClothSegSession(
    modelName: String,
    env: OrtEnvironment,
    sessionOptions: OrtSession.SessionOptions,
    modelSource: ModelSource = ModelSource.AutoDownload,
    vararg args: Any?
) : BaseSession(modelName, env, sessionOptions, modelSource, *args) {

    companion object {
        // Color palettes for different cloth categories
        private val PALETTE_UPPER = intArrayOf(0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0)
        private val PALETTE_LOWER = intArrayOf(0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0)
        private val PALETTE_FULL = intArrayOf(0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255)
    }

    override fun predict(img: BufferedImage, vararg args: Any?): List<BufferedImage> {
        val inputs = normalize(
            img,
            floatArrayOf(0.485f, 0.456f, 0.406f),
            floatArrayOf(0.229f, 0.224f, 0.225f),
            Pair(768, 768)
        )

        val outputs = innerSession.run(inputs)
        @Suppress("UNCHECKED_CAST")
        val outputTensor = outputs[0].value as Array<Array<Array<FloatArray>>>
        
        // Apply log softmax
        val pred = logSoftmax(outputTensor[0])
        
        // Argmax along channel dimension
        val argmaxPred = Array(pred[0].size) { i ->
            IntArray(pred[0][i].size) { j ->
                var maxIdx = 0
                var maxVal = pred[0][i][j]
                for (c in 1 until pred.size) {
                    if (pred[c][i][j] > maxVal) {
                        maxVal = pred[c][i][j]
                        maxIdx = c
                    }
                }
                maxIdx
            }
        }
        
        // Convert to mask
        val mask = Mat(argmaxPred.size, argmaxPred[0].size, CvType.CV_8UC1)
        val maskData = ByteArray(argmaxPred.size * argmaxPred[0].size)
        var idx = 0
        for (row in argmaxPred) {
            for (value in row) {
                maskData[idx++] = value.toByte()
            }
        }
        mask.put(0, 0, maskData)
        
        // Resize to original size
        val resized = Mat()
        Imgproc.resize(mask, resized, Size(img.width.toDouble(), img.height.toDouble()), 0.0, 0.0, Imgproc.INTER_LANCZOS4)
        
        // Get cloth category from arguments
        val clothCategory = args.firstOrNull() as? String ?: "all"
        
        val masks = mutableListOf<BufferedImage>()
        
        when (clothCategory) {
            "upper" -> masks.add(applyPalette(resized, PALETTE_UPPER))
            "lower" -> masks.add(applyPalette(resized, PALETTE_LOWER))
            "full" -> masks.add(applyPalette(resized, PALETTE_FULL))
            else -> {
                masks.add(applyPalette(resized, PALETTE_UPPER))
                masks.add(applyPalette(resized, PALETTE_LOWER))
                masks.add(applyPalette(resized, PALETTE_FULL))
            }
        }
        
        mask.release()
        resized.release()
        
        return masks
    }

    private fun logSoftmax(input: Array<Array<FloatArray>>): Array<Array<FloatArray>> {
        val result = Array(input.size) { c ->
            Array(input[c].size) { i ->
                FloatArray(input[c][i].size) { j ->
                    // Find max for numerical stability
                    var max = Float.MIN_VALUE
                    for (ch in input.indices) {
                        if (input[ch][i][j] > max) {
                            max = input[ch][i][j]
                        }
                    }
                    
                    // Compute log-sum-exp
                    var sumExp = 0f
                    for (ch in input.indices) {
                        sumExp += exp((input[ch][i][j] - max).toDouble()).toFloat()
                    }
                    
                    input[c][i][j] - max - kotlin.math.ln(sumExp)
                }
            }
        }
        return result
    }

    private fun applyPalette(mask: Mat, palette: IntArray): BufferedImage {
        val data = ByteArray(mask.rows() * mask.cols())
        mask.get(0, 0, data)
        
        val result = BufferedImage(mask.cols(), mask.rows(), BufferedImage.TYPE_BYTE_GRAY)
        var idx = 0
        for (y in 0 until mask.rows()) {
            for (x in 0 until mask.cols()) {
                val category = data[idx++].toInt() and 0xFF
                if (category < palette.size / 3) {
                    val paletteIdx = category * 3
                    val r = palette[paletteIdx]
                    val g = palette[paletteIdx + 1]
                    val b = palette[paletteIdx + 2]
                    val gray = (r + g + b) / 3
                    val rgb = (gray shl 16) or (gray shl 8) or gray
                    result.setRGB(x, y, rgb)
                }
            }
        }
        
        return result
    }

    override fun getModelUrl(): String =
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_cloth_seg.onnx"

    override fun getModelHash(): String = "2434d1f3cb744e0e49386c906e5a08bb"

    override fun name(): String = "u2net_cloth_seg"
}
