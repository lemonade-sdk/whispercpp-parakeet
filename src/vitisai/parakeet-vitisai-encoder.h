#pragma once

#include <cstddef>
#include <cstdbool>
#include <cstdint>

#if __cplusplus
extern "C" {
#endif

struct parakeet_vitisai_context;

// Initialize from a pre-compiled VitisAI model (.rai) for the Parakeet encoder.
// The compiled model is expected to have the NeMo export interface:
//   inputs : audio_signal [1, n_mels, n_mel_time] (f32), length [1] (i64)
//   output : outputs      [1, n_state, n_frames]  (f32)
struct parakeet_vitisai_context * parakeet_vitisai_init(const char * path_model);
void parakeet_vitisai_free(struct parakeet_vitisai_context * ctx);

// number of mel frames the compiled model was built for (the fixed chunk
// size, e.g. 1498 for a 15s window). Override with the
// PARAKEET_VITISAI_N_MEL_TIME environment variable.
int32_t parakeet_vitisai_n_mel_time(struct parakeet_vitisai_context * ctx);

struct ggml_tensor;

// mel : ggml tensor [n_mels, n_mel_time]  (frame-major: n_mels contiguous per frame)
// n_mel_real : number of valid (non-padding) mel frames in this window
// out : ggml tensor [n_state, n_frames]   (frame-major: n_state contiguous per frame)
//
// Layout conversion between ggml (frame-major) and the NeMo ONNX contract
// (feature-major) is performed inside this function.
int parakeet_vitisai_encode(
    struct parakeet_vitisai_context * ctx,
    struct ggml_tensor * mel,
    int32_t n_mel_real,
    struct ggml_tensor * out);

#if __cplusplus
}
#endif
