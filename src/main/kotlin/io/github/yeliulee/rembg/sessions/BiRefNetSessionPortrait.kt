package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource

/**
 * BiRefNet-Portrait session for portrait background removal.
 */
class BiRefNetSessionPortrait(
    modelName: String,
    env: OrtEnvironment,
    sessionOptions: OrtSession.SessionOptions,
    modelSource: ModelSource = ModelSource.AutoDownload,
    vararg args: Any?
) : BiRefNetSessionGeneral(modelName, env, sessionOptions, modelSource, *args) {

    override fun getModelUrl(): String =
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-portrait-epoch_150.onnx"

    override fun getModelHash(): String = "c3a64a6abf20250d090cd055f12a3b67"

    override fun name(): String = "birefnet-portrait"
}
