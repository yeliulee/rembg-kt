package io.github.yeliulee.rembg

import io.github.yeliulee.rembg.sessions.BaseSession
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.awt.Color
import java.awt.image.BufferedImage
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import javax.imageio.ImageIO

/**
 * Main class for background removal functionality.
 */
object Rembg {
    
    init {
        // Load OpenCV native library
        nu.pattern.OpenCV.loadLocally()
    }
    
    /**
     * Remove background from an image.
     * 
     * @param input Input image as BufferedImage, ByteArray, or file path (String)
     * @param session Background removal session (if null, creates default u2net session)
     * @param onlyMask Return only the mask instead of the cutout
     * @param postProcessMask Apply post-processing to the mask
     * @param backgroundColor Background color to apply (null for transparent)
     * @return Output image with background removed
     */
    @JvmStatic
    @JvmOverloads
    fun remove(
        input: Any,
        session: BaseSession? = null,
        onlyMask: Boolean = false,
        postProcessMask: Boolean = false,
        backgroundColor: Color? = null
    ): BufferedImage {
        // Convert input to BufferedImage
        val img = when (input) {
            is BufferedImage -> input
            is ByteArray -> ImageIO.read(ByteArrayInputStream(input))
            is String -> ImageIO.read(java.io.File(input))
            else -> throw IllegalArgumentException("Unsupported input type: ${input::class.java}")
        }
        
        // Fix image orientation (if needed)
        val orientedImg = fixImageOrientation(img)
        
        // Create session if not provided
        val activeSession = session ?: SessionFactory.createSession("u2net")
        
        // Predict mask
        val masks = activeSession.predict(orientedImg)
        
        val results = mutableListOf<BufferedImage>()
        
        for (mask in masks) {
            var processedMask = mask
            
            // Post-process mask if requested
            if (postProcessMask) {
                processedMask = postProcess(processedMask)
            }
            
            // Return only mask if requested
            if (onlyMask) {
                results.add(processedMask)
                continue
            }
            
            // Apply mask to image
            val cutout = applyCutout(orientedImg, processedMask)
            
            results.add(cutout)
        }
        
        // Combine results if multiple masks
        val finalResult = if (results.size > 1) {
            combineVertical(results)
        } else {
            results.firstOrNull() ?: orientedImg
        }
        
        // Apply background color if specified
        return if (backgroundColor != null && !onlyMask) {
            applyBackgroundColor(finalResult, backgroundColor)
        } else {
            finalResult
        }
    }
    
    /**
     * Remove background and return as byte array.
     * 
     * @param input Input image as BufferedImage, ByteArray, or file path (String)
     * @param session Background removal session (if null, creates default u2net session)
     * @param onlyMask Return only the mask instead of the cutout
     * @param postProcessMask Apply post-processing to the mask
     * @param backgroundColor Background color to apply (null for transparent)
     * @param format Output image format (default: "PNG")
     * @return Output image as byte array
     */
    @JvmStatic
    @JvmOverloads
    fun removeToBytes(
        input: Any,
        session: BaseSession? = null,
        onlyMask: Boolean = false,
        postProcessMask: Boolean = false,
        backgroundColor: Color? = null,
        format: String = "PNG"
    ): ByteArray {
        val result = remove(input, session, onlyMask, postProcessMask, backgroundColor)
        val baos = ByteArrayOutputStream()
        ImageIO.write(result, format, baos)
        return baos.toByteArray()
    }
    
    /**
     * Fix image orientation based on EXIF data.
     */
    private fun fixImageOrientation(img: BufferedImage): BufferedImage {
        // TODO: Implement EXIF orientation handling if needed
        return img
    }
    
    /**
     * Apply post-processing to mask (morphological operations).
     */
    private fun postProcess(mask: BufferedImage): BufferedImage {
        val mat = bufferedImageToMat(mask)
        
        // Apply Gaussian blur
        val blurred = Mat()
        Imgproc.GaussianBlur(mat, blurred, Size(5.0, 5.0), 2.0)
        
        // Apply morphological opening
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0))
        val opened = Mat()
        Imgproc.morphologyEx(blurred, opened, Imgproc.MORPH_OPEN, kernel)
        
        val result = matToBufferedImage(opened)
        
        mat.release()
        blurred.release()
        kernel.release()
        opened.release()
        
        return result
    }
    
    /**
     * Apply cutout using the mask.
     */
    private fun applyCutout(img: BufferedImage, mask: BufferedImage): BufferedImage {
        val result = BufferedImage(img.width, img.height, BufferedImage.TYPE_INT_ARGB)
        
        for (y in 0 until img.height) {
            for (x in 0 until img.width) {
                val rgb = img.getRGB(x, y)
                val maskValue = (mask.getRGB(x, y) and 0xFF)
                
                val r = (rgb shr 16) and 0xFF
                val g = (rgb shr 8) and 0xFF
                val b = rgb and 0xFF
                val a = maskValue
                
                val rgba = (a shl 24) or (r shl 16) or (g shl 8) or b
                result.setRGB(x, y, rgba)
            }
        }
        
        return result
    }
    
    /**
     * Apply background color to image with transparency.
     */
    private fun applyBackgroundColor(img: BufferedImage, color: Color): BufferedImage {
        val result = BufferedImage(img.width, img.height, BufferedImage.TYPE_INT_ARGB)
        val g2d = result.createGraphics()
        
        g2d.color = color
        g2d.fillRect(0, 0, img.width, img.height)
        g2d.drawImage(img, 0, 0, null)
        g2d.dispose()
        
        return result
    }
    
    /**
     * Combine multiple images vertically.
     */
    private fun combineVertical(images: List<BufferedImage>): BufferedImage {
        val width = images.maxOf { it.width }
        val height = images.sumOf { it.height }
        
        val result = BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB)
        val g2d = result.createGraphics()
        
        var yOffset = 0
        for (img in images) {
            g2d.drawImage(img, 0, yOffset, null)
            yOffset += img.height
        }
        
        g2d.dispose()
        return result
    }
    
    /**
     * Convert BufferedImage to OpenCV Mat.
     */
    private fun bufferedImageToMat(img: BufferedImage): Mat {
        val mat = Mat(img.height, img.width, CvType.CV_8UC1)
        val data = ByteArray(img.width * img.height)
        
        var idx = 0
        for (y in 0 until img.height) {
            for (x in 0 until img.width) {
                val rgb = img.getRGB(x, y)
                data[idx++] = (rgb and 0xFF).toByte()
            }
        }
        
        mat.put(0, 0, data)
        return mat
    }
    
    /**
     * Convert OpenCV Mat to BufferedImage.
     */
    private fun matToBufferedImage(mat: Mat): BufferedImage {
        val data = ByteArray(mat.rows() * mat.cols())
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
}
