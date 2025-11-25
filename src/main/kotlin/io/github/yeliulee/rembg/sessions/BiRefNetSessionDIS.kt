package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource

/**
 * BiRefNet-DIS session for background removal.
 */
class BiRefNetSessionDIS(
    modelName: String,
    env: OrtEnvironment,
    sessionOptions: OrtSession.SessionOptions,
    modelSource: ModelSource = ModelSource.AutoDownload,
    vararg args: Any?
) : BiRefNetSessionGeneral(modelName, env, sessionOptions, modelSource, *args) {

    override fun getModelUrl(): String =
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-DIS-epoch_590.onnx"

    override fun getModelHash(): String = "2d4d44102b446f33a4ebb2e56c051f2b"

    override fun name(): String = "birefnet-dis"
}
