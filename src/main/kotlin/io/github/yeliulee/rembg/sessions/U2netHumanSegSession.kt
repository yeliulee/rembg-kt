package io.github.yeliulee.rembg.sessions

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.yeliulee.rembg.ModelSource

/**
 * U2Net Human Segmentation session for human-specific background removal.
 */
class U2netHumanSegSession(
    modelName: String,
    env: OrtEnvironment,
    sessionOptions: OrtSession.SessionOptions,
    modelSource: ModelSource = ModelSource.AutoDownload,
    vararg args: Any?
) : U2netSession(modelName, env, sessionOptions, modelSource, *args) {

    override fun getModelUrl(): String =
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx"

    override fun getModelHash(): String = "c09ddc2e0104f800e3e1bb4652583d1f"

    override fun name(): String = "u2net-human-seg"
}
