package com.toshiba.modnet

enum class BackgroundMaskModel(
    val label: String,
    val assetName: String,
) {
    MODNET_FP16("ModNet FP16", "modnet_matte_512_fp16.onnx"),
    MODNET_INT8("ModNet INT8", "modnet_matte_512_dynamic_uint8.onnx"),
    U2NETP("U2Net-P", "u2netp.onnx"),
    U2NET("U2Net INT8", "u2net_int8.onnx"),
}

enum class CoreMaskModel(
    val label: String,
) {
    IS_NET("IS-Net"),
    YOLO_V8("YOLOv8n"),
    ML_KIT("ML Kit"),
}

data class MaskModelResult(
    val mask: Mask,
    val confidencePercent: Int,
    val route: String,
    val elapsedMs: Long,
)

data class FusionLabResult(
    val title: String,
    val result: RemoveBgResult,
)

data class FusionLabCompareResult(
    val results: List<FusionLabResult>,
    val totalMs: Long,
)
