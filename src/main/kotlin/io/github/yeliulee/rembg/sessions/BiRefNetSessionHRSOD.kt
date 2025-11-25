package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource

/**
 * BiRefNet-HRSOD session for high-resolution salient object detection.
 */
class BiRefNetSessionHRSOD(
    modelName: String,
    env: OrtEnvironment,
    sessionOptions: OrtSession.SessionOptions,
    modelSource: ModelSource = ModelSource.AutoDownload,
    vararg args: Any?
) : BiRefNetSessionGeneral(modelName, env, sessionOptions, modelSource, *args) {

    override fun getModelUrl(): String =
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-HRSOD_DHU-epoch_115.onnx"

    override fun getModelHash(): String = "c017ade5de8a50ff0fd74d790d268dda"

    override fun name(): String = "birefnet-hrsod"
}
