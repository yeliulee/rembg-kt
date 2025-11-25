package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource
import io.github.yeliulee.rembg.utils.PoochUtil
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.awt.image.BufferedImage
import java.io.File
import java.nio.FloatBuffer

/**
 * Base class for managing a session with a machine learning model.
 */
abstract class BaseSession(
    protected val modelName: String,
    protected val env: OrtEnvironment,
    protected val sessionOptions: OrtSession.SessionOptions,
    protected val modelSource: ModelSource = ModelSource.AutoDownload,
    vararg args: Any?,
    providers: List<String>? = null
) {
    protected val innerSession: OrtSession

    init {
        innerSession = when (modelSource) {
            is ModelSource.Path -> {
                val file = File(modelSource.path)
                if (!file.exists()) {
                    throw IllegalArgumentException("Model file not found: ${modelSource.path}")
                }
                env.createSession(modelSource.path, sessionOptions)
            }
            is ModelSource.Bytes -> {
                env.createSession(modelSource.bytes, sessionOptions)
            }
            is ModelSource.Stream -> {
                val bytes = modelSource.stream.readBytes()
                modelSource.stream.close()
                env.createSession(bytes, sessionOptions)
            }
            is ModelSource.Buffer -> {
                val bytes = ByteArray(modelSource.buffer.remaining())
                modelSource.buffer.get(bytes)
                env.createSession(bytes, sessionOptions)
            }
            is ModelSource.AutoDownload -> {
                val modelPath = downloadModels(*args)
                env.createSession(modelPath, sessionOptions)
            }
        }
    }

    /**
     * Normalize the input image.
     */
    protected fun normalize(
        img: BufferedImage,
        mean: FloatArray,
        std: FloatArray,
        size: Pair<Int, Int>
    ): Map<String, OnnxTensor> {
        // Convert BufferedImage to Mat
        val mat = bufferedImageToMat(img)
        
        // Resize
        val resized = Mat()
        Imgproc.resize(mat, resized, Size(size.first.toDouble(), size.second.toDouble()), 0.0, 0.0, Imgproc.INTER_LANCZOS4)
        
        // Convert to RGB and normalize
        val rgb = Mat()
        Imgproc.cvtColor(resized, rgb, Imgproc.COLOR_BGR2RGB)
        
        // Normalize to [0, 1]
        rgb.convertTo(rgb, CvType.CV_32F, 1.0 / 255.0)
        
        // Split channels
        val channels = mutableListOf<Mat>()
        Core.split(rgb, channels)
        
        // Apply mean and std
        for (i in 0..2) {
            Core.subtract(channels[i], Scalar(mean[i].toDouble()), channels[i])
            Core.divide(channels[i], Scalar(std[i].toDouble()), channels[i])
        }
        
        // Prepare tensor (NCHW format)
        val tensorData = FloatArray(1 * 3 * size.second * size.first)
        var idx = 0
        for (c in 0..2) {
            val channelData = FloatArray(size.second * size.first)
            channels[c].get(0, 0, channelData)
            for (value in channelData) {
                tensorData[idx++] = value
            }
        }
        
        val inputName = innerSession.inputNames.iterator().next()
        val tensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(tensorData),
            longArrayOf(1, 3, size.second.toLong(), size.first.toLong())
        )
        
        // Clean up
        channels.forEach { it.release() }
        rgb.release()
        resized.release()
        mat.release()
        
        return mapOf(inputName to tensor)
    }

    /**
     * Predict mask for the input image.
     */
    abstract fun predict(img: BufferedImage, vararg args: Any?): List<BufferedImage>

    /**
     * Convert BufferedImage to OpenCV Mat.
     */
    protected fun bufferedImageToMat(img: BufferedImage): Mat {
        val mat = Mat(img.height, img.width, CvType.CV_8UC3)
        val data = ByteArray(img.width * img.height * 3)
        
        var idx = 0
        for (y in 0 until img.height) {
            for (x in 0 until img.width) {
                val rgb = img.getRGB(x, y)
                data[idx++] = ((rgb shr 16) and 0xFF).toByte() // R
                data[idx++] = ((rgb shr 8) and 0xFF).toByte()  // G
                data[idx++] = (rgb and 0xFF).toByte()          // B
            }
        }
        
        mat.put(0, 0, data)
        return mat
    }

    /**
     * Convert OpenCV Mat to BufferedImage.
     */
    protected fun matToBufferedImage(mat: Mat): BufferedImage {
        val data = ByteArray(mat.rows() * mat.cols() * mat.channels())
        mat.get(0, 0, data)
        
        val img = BufferedImage(mat.cols(), mat.rows(), BufferedImage.TYPE_BYTE_GRAY)
        var idx = 0
        for (y in 0 until mat.rows()) {
            for (x in 0 until mat.cols()) {
                val value = data[idx++].toInt() and 0xFF
                val rgb = (value shl 16) or (value shl 8) or value
                img.setRGB(x, y, rgb)
            }
        }
        
        return img
    }

    /**
     * Get model download URL.
     */
    protected abstract fun getModelUrl(): String

    /**
     * Get model MD5 hash for verification.
     */
    protected abstract fun getModelHash(): String

    /**
     * Download model files with default implementation.
     */
    protected open fun downloadModels(vararg args: Any?): String {
        val fname = "${name()}.onnx"
        val modelPath = File(getModelHome(), fname).toPath()
        
        val url = getModelUrl()
        val expectedHash = if (isChecksumDisabled()) null else getModelHash()
        
        PoochUtil.instance.fetch(
            url = url,
            target = modelPath,
            expectedHash = expectedHash,
            algorithm = "MD5"
        )
        
        return modelPath.toFile().absolutePath
    }

    /**
     * Get the session name.
     */
    abstract fun name(): String

    /**
     * Close the session and release resources.
     */
    fun close() {
        innerSession.close()
    }

    companion object {
        /**
         * Get the home directory for models.
         */
        fun getModelHome(): String {
            val home = System.getProperty("user.home")
            val xdgDataHome = System.getenv("XDG_DATA_HOME") ?: home
            val u2netHome = System.getenv("U2NET_HOME") ?: File(xdgDataHome, ".u2net").absolutePath
            val modelHome = File(u2netHome)
            if (!modelHome.exists()) {
                modelHome.mkdirs()
            }
            return modelHome.absolutePath
        }

        /**
         * Check if checksum validation is disabled.
         */
        fun isChecksumDisabled(): Boolean {
            return System.getenv("MODEL_CHECKSUM_DISABLED") != null
        }
    }
}
