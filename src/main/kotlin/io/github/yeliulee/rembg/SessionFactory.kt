package io.github.yeliulee.rembg

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.sessions.*

/**
 * Factory for creating background removal sessions.
 */
object SessionFactory {
    
    private val env = OrtEnvironment.getEnvironment()
    
    /**
     * Create a new session based on the model name.
     * 
     * @param modelName The name of the model to use (default: "u2net")
     * @param sessionOptions Optional ONNX session options
     * @param modelSource Optional model source (default: auto download from web)
     * @return A BaseSession instance for the specified model
     */
    @JvmStatic
    @JvmOverloads
    fun createSession(
        modelName: String = "u2net",
        sessionOptions: OrtSession.SessionOptions? = null,
        modelSource: ModelSource = ModelSource.AutoDownload
    ): BaseSession {
        val opts = sessionOptions ?: OrtSession.SessionOptions()
        
        // Set number of threads from environment variable if available
        System.getenv("OMP_NUM_THREADS")?.toIntOrNull()?.let { threads ->
            opts.setInterOpNumThreads(threads)
            opts.setIntraOpNumThreads(threads)
        }
        
        return when (modelName) {
            // BiRefNet models
            "birefnet-general" -> BiRefNetSessionGeneral(modelName, env, opts, modelSource)
            "birefnet-general-lite" -> BiRefNetSessionGeneralLite(modelName, env, opts, modelSource)
            "birefnet-portrait" -> BiRefNetSessionPortrait(modelName, env, opts, modelSource)
            "birefnet-dis" -> BiRefNetSessionDIS(modelName, env, opts, modelSource)
            "birefnet-hrsod" -> BiRefNetSessionHRSOD(modelName, env, opts, modelSource)
            "birefnet-cod" -> BiRefNetSessionCOD(modelName, env, opts, modelSource)
            "birefnet-massive" -> BiRefNetSessionMassive(modelName, env, opts, modelSource)
            
            // U2Net models
            "u2net" -> U2netSession(modelName, env, opts, modelSource)
            "u2netp" -> U2netpSession(modelName, env, opts, modelSource)
            "u2net-human-seg" -> U2netHumanSegSession(modelName, env, opts, modelSource)
            "u2net-cloth-seg" -> U2netClothSegSession(modelName, env, opts, modelSource)
            
            // DIS models
            "isnet-anime" -> DisSession(modelName, env, opts, modelSource)
            "isnet-general-use" -> DisGeneralUseSession(modelName, env, opts, modelSource)
            
            // Other models
            "bria-rmbg" -> BriaRmBgSession(modelName, env, opts, modelSource)
            "silueta" -> SiluetaSession(modelName, env, opts, modelSource)
            
            else -> throw IllegalArgumentException("Unknown model name: $modelName")
        }
    }
    
    /**
     * Get list of available model names.
     * 
     * @return List of supported model names
     */
    @JvmStatic
    fun getAvailableModels(): List<String> = listOf(
        // BiRefNet models
        "birefnet-general",
        "birefnet-general-lite",
        "birefnet-portrait",
        "birefnet-dis",
        "birefnet-hrsod",
        "birefnet-cod",
        "birefnet-massive",
        
        // U2Net models
        "u2net",
        "u2netp",
        "u2net-human-seg",
        "u2net-cloth-seg",
        
        // DIS models
        "isnet-anime",
        "isnet-general-use",
        
        // Other models
        "bria-rmbg",
        "silueta"
    )
}
