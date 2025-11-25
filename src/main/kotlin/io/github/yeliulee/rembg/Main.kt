package io.github.yeliulee.rembg

import java.awt.Color
import java.io.File
import javax.imageio.ImageIO

/**
 * Example usage of the Rembg library.
 */
fun main(args: Array<String>) {
    if (args.isEmpty()) {
        println("Usage: rembg <input_image> [output_image] [model_name]")
        println("Available models: ${SessionFactory.getAvailableModels().joinToString(", ")}")
        return
    }
    
    val inputPath = args[0]
    val outputPath = args.getOrNull(1) ?: "output.png"
    val modelName = args.getOrNull(2) ?: "u2net"
    
    println("Processing image: $inputPath")
    println("Using model: $modelName")
    
    try {
        // Create session
        val session = SessionFactory.createSession(modelName)
        
        // Process image
        val result = Rembg.remove(
            input = inputPath,
            session = session,
            onlyMask = false,
            postProcessMask = false,
            backgroundColor = null
        )
        
        // Save result
        ImageIO.write(result, "PNG", File(outputPath))
        println("Result saved to: $outputPath")
        
        // Clean up
        session.close()
        
    } catch (e: Exception) {
        println("Error: ${e.message}")
        e.printStackTrace()
    }
}
