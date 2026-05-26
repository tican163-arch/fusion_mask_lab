#include <android/log.h>
#include <algorithm>
#include <cstdint>
#include <jni.h>
#include <vector>

#define LOG_TAG "MaskFusionLab"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

static inline float clamp01(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static void circular_erode(const float* src, float* dst, int width, int height, int radius) {
    if (radius <= 0) {
        const int size = width * height;
        for (int i = 0; i < size; ++i) {
            dst[i] = clamp01(src[i]);
        }
        return;
    }

    const int r2 = radius * radius;
    for (int y = 0; y < height; ++y) {
        const int y0 = std::max(0, y - radius);
        const int y1 = std::min(height - 1, y + radius);
        for (int x = 0; x < width; ++x) {
            const int x0 = std::max(0, x - radius);
            const int x1 = std::min(width - 1, x + radius);
            float min_value = 1.0f;
            for (int yy = y0; yy <= y1; ++yy) {
                const int dy = yy - y;
                const int row = yy * width;
                for (int xx = x0; xx <= x1; ++xx) {
                    const int dx = xx - x;
                    if (dx * dx + dy * dy <= r2) {
                        min_value = std::min(min_value, clamp01(src[row + xx]));
                    }
                }
            }
            dst[y * width + x] = min_value;
        }
    }
}

static inline float smoothstep(float edge0, float edge1, float x) {
    if (edge0 == edge1) return x >= edge1 ? 1.0f : 0.0f;
    float t = clamp01((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

static inline float fuse_alpha(float mod_alpha, float core_alpha, float core_threshold, float modnet_weak_threshold) {
    mod_alpha = clamp01(mod_alpha);
    core_alpha = clamp01(core_alpha);
    if (core_alpha < core_threshold || mod_alpha >= modnet_weak_threshold) {
        return mod_alpha;
    }
    const float core_strength = smoothstep(core_threshold, 1.0f, core_alpha);
    const float weakness = 1.0f - smoothstep(0.0f, modnet_weak_threshold, mod_alpha);
    const float blend = clamp01(core_strength * weakness);
    const float target = std::max(mod_alpha, core_alpha);
    return clamp01(mod_alpha * (1.0f - blend) + target * blend);
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_toshiba_modnet_NativeMaskFusion_nativeFuseMasks(
    JNIEnv* env,
    jobject,
    jfloatArray modnet_mask,
    jfloatArray core_mask,
    jint width,
    jint height,
    jint erode_radius,
    jfloat core_threshold,
    jfloat modnet_weak_threshold
) {
    if (modnet_mask == nullptr || core_mask == nullptr || width <= 0 || height <= 0) {
        LOGE("Invalid fusion input");
        return nullptr;
    }

    const int64_t size64 = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    if (size64 <= 0 || size64 > 100000000) {
        LOGE("Invalid mask size");
        return nullptr;
    }

    const jsize size = static_cast<jsize>(size64);
    if (env->GetArrayLength(modnet_mask) != size || env->GetArrayLength(core_mask) != size) {
        LOGE("Mask length mismatch");
        return nullptr;
    }

    std::vector<float> modnet(size);
    std::vector<float> core_raw(size);
    std::vector<float> core(size);
    std::vector<float> fused(size);

    env->GetFloatArrayRegion(modnet_mask, 0, size, modnet.data());
    if (env->ExceptionCheck()) return nullptr;
    env->GetFloatArrayRegion(core_mask, 0, size, core_raw.data());
    if (env->ExceptionCheck()) return nullptr;

    circular_erode(core_raw.data(), core.data(), width, height, std::max(0, static_cast<int>(erode_radius)));
    const float safe_core_threshold = clamp01(core_threshold);
    const float safe_modnet_weak_threshold = clamp01(modnet_weak_threshold);
    for (jsize i = 0; i < size; ++i) {
        fused[i] = fuse_alpha(modnet[i], core[i], safe_core_threshold, safe_modnet_weak_threshold);
    }

    jfloatArray result = env->NewFloatArray(size);
    if (result == nullptr || env->ExceptionCheck()) return nullptr;
    env->SetFloatArrayRegion(result, 0, size, fused.data());
    if (env->ExceptionCheck()) return nullptr;
    return result;
}
