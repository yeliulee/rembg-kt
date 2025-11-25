package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource

/**
 * BiRefNet-COD session for camouflaged object detection.
 */
class BiRefNetSessionCOD(
    modelName: String,
    env: OrtEnvironment,
    sessionOptions: OrtSession.SessionOptions,
    modelSource: ModelSource = ModelSource.AutoDownload,
    vararg args: Any?
) : BiRefNetSessionGeneral(modelName, env, sessionOptions, modelSource, *args) {

    override fun getModelUrl(): String =
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-COD-epoch_125.onnx"

    override fun getModelHash(): String = "f6d0d21ca89d287f17e7afe9f5fd3b45"

    override fun name(): String = "birefnet-cod"
}
