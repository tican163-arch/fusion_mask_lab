package com.toshiba.modnet

import android.util.Log

object NativeMaskFusion {
    private const val TAG = "NativeMaskFusion"
    private const val MAX_FUSION_SIDE = 768

    private external fun nativeFuseMasks(
        modnetMask: FloatArray,
        coreMask: FloatArray,
        width: Int,
        height: Int,
        erodeRadius: Int,
        coreThreshold: Float,
        modnetWeakThreshold: Float,
    ): FloatArray?

    fun fuse(
        modNetMask: Mask,
        coreMask: Mask,
        erodeRadius: Int = 2,
        coreThreshold: Float = 0.72f,
        modnetWeakThreshold: Float = 0.48f,
    ): Mask {
        val smallModNet = if (modNetMask.width > MAX_FUSION_SIDE || modNetMask.height > MAX_FUSION_SIDE) {
            resizeToMaxSide(modNetMask, MAX_FUSION_SIDE)
        } else {
            modNetMask
        }
        val smallCore = coreMask.resizeBilinear(smallModNet.width, smallModNet.height)

        val fused = runCatching {
            nativeFuseMasks(
                smallModNet.data,
                smallCore.data,
                smallModNet.width,
                smallModNet.height,
                erodeRadius,
                coreThreshold,
                modnetWeakThreshold,
            )
        }.onFailure {
            Log.w(TAG, "Native fusion failed, using Kotlin fallback", it)
        }.getOrNull()

        val fusedSmall = if (fused != null && fused.size == smallModNet.data.size) {
            Mask(smallModNet.width, smallModNet.height, fused)
        } else {
            kotlinFuse(smallModNet, smallCore, coreThreshold, modnetWeakThreshold)
        }

        return if (fusedSmall.width == modNetMask.width && fusedSmall.height == modNetMask.height) {
            fusedSmall
        } else {
            fusedSmall.resizeBilinear(modNetMask.width, modNetMask.height)
        }
    }

    private fun kotlinFuse(
        modNetMask: Mask,
        coreMask: Mask,
        coreThreshold: Float,
        modnetWeakThreshold: Float,
    ): Mask {
        val out = FloatArray(modNetMask.data.size)
        for (i in out.indices) {
            val mod = modNetMask.data[i].coerceIn(0f, 1f)
            val core = coreMask.data[i].coerceIn(0f, 1f)
            out[i] = if (core < coreThreshold || mod >= modnetWeakThreshold) {
                mod
            } else {
                maxOf(mod, core)
            }
        }
        return Mask(modNetMask.width, modNetMask.height, out)
    }

    private fun resizeToMaxSide(mask: Mask, maxSide: Int): Mask {
        val srcMax = maxOf(mask.width, mask.height)
        if (srcMax <= maxSide) return mask
        val scale = maxSide.toFloat() / srcMax
        return mask.resizeBilinear(
            targetWidth = (mask.width * scale).toInt().coerceAtLeast(1),
            targetHeight = (mask.height * scale).toInt().coerceAtLeast(1),
        )
    }
}
