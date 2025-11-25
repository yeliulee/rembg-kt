package io.github.yeliulee.rembg

import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer

/**
 * Model source for custom model loading.
 * 
 * Supports multiple ways to load ONNX models:
 * - Auto download from web (default)
 * - Load from file path
 * - Load from byte array
 * - Load from InputStream (e.g., resources)
 * - Load from ByteBuffer
 */
sealed class ModelSource {
    
    /**
     * Load model from a file path.
     */
    data class Path(val path: String) : ModelSource()
    
    /**
     * Load model from byte array.
     */
    data class Bytes(val bytes: ByteArray) : ModelSource() {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (javaClass != other?.javaClass) return false
            other as Bytes
            return bytes.contentEquals(other.bytes)
        }
        
        override fun hashCode(): Int = bytes.contentHashCode()
    }
    
    /**
     * Load model from InputStream (e.g., from resources).
     */
    data class Stream(val stream: InputStream) : ModelSource()
    
    /**
     * Load model from ByteBuffer.
     */
    data class Buffer(val buffer: ByteBuffer) : ModelSource()
    
    /**
     * Auto download from web (default behavior).
     */
    object AutoDownload : ModelSource()
    
    companion object {
        /**
         * Create a ModelSource from a file path.
         * Java-friendly factory method.
         * 
         * @param path The file path to the model
         * @return ModelSource.Path instance
         */
        @JvmStatic
        fun fromPath(path: String): ModelSource = Path(path)
        
        /**
         * Create a ModelSource from a File object.
         * Java-friendly factory method.
         * 
         * @param file The File object pointing to the model
         * @return ModelSource.Path instance
         */
        @JvmStatic
        fun fromFile(file: File): ModelSource = Path(file.absolutePath)
        
        /**
         * Create a ModelSource from a byte array.
         * Java-friendly factory method.
         * 
         * @param bytes The byte array containing the model data
         * @return ModelSource.Bytes instance
         */
        @JvmStatic
        fun fromBytes(bytes: ByteArray): ModelSource = Bytes(bytes)
        
        /**
         * Create a ModelSource from an InputStream.
         * Java-friendly factory method.
         * 
         * @param stream The InputStream containing the model data
         * @return ModelSource.Stream instance
         */
        @JvmStatic
        fun fromStream(stream: InputStream): ModelSource = Stream(stream)
        
        /**
         * Create a ModelSource from a ByteBuffer.
         * Java-friendly factory method.
         * 
         * @param buffer The ByteBuffer containing the model data
         * @return ModelSource.Buffer instance
         */
        @JvmStatic
        fun fromBuffer(buffer: ByteBuffer): ModelSource = Buffer(buffer)
        
        /**
         * Get the default ModelSource (auto download).
         * Java-friendly factory method.
         * 
         * @return ModelSource.AutoDownload instance
         */
        @JvmStatic
        fun autoDownload(): ModelSource = AutoDownload
    }
}
