#ifdef _WIN32
    #define NOMINMAX
    #include <windows.h>
#endif

#include "vitisai/parakeet-vitisai-encoder.h"
#include "FlexMLClient.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#ifndef _WIN32
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <fcntl.h>
#endif
#include <cstring>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <stdexcept>

struct parakeet_vitisai_context {
    std::string model_path;
    std::shared_ptr<flexmlrt::client::Model> runner;
    uint8_t * fbs_buffer      = nullptr;
    size_t    fbs_buffer_size = 0;

    // fixed chunk geometry of the compiled model
    int32_t n_mel_time = 1498; // 15s window

    // staging buffers for layout conversion (reused across calls)
    std::vector<float> stage_in;
    std::vector<float> stage_out;
};

static bool map_rai_file(const char * path, uint8_t ** buffer, size_t * size) {
#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "%s: %d: Failed to open rai file '%s'\n", __func__, __LINE__, path);
        return false;
    }

    LARGE_INTEGER fileSize;
    if (!GetFileSizeEx(hFile, &fileSize)) {
        CloseHandle(hFile);
        std::fprintf(stderr, "%s: %d: Failed to get file size for rai file '%s'\n", __func__, __LINE__, path);
        return false;
    }

    HANDLE hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, fileSize.QuadPart, NULL);
    if (hMapping == NULL) {
        CloseHandle(hFile);
        std::fprintf(stderr, "%s: %d: Failed to create file mapping for rai file '%s'\n", __func__, __LINE__, path);
        return false;
    }

    *buffer = (uint8_t *)MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, (SIZE_T)fileSize.QuadPart);
    if (*buffer == NULL) {
        CloseHandle(hMapping);
        CloseHandle(hFile);
        std::fprintf(stderr, "%s: %d: Failed to map rai file '%s'\n", __func__, __LINE__, path);
        return false;
    }
    *size = fileSize.QuadPart;
    return true;
#else
    FILE * fd = fopen(path, "rb");
    if (!fd) {
        std::fprintf(stderr, "%s: %d: Failed to open rai file '%s'\n", __func__, __LINE__, path);
        return false;
    }

    struct stat st;
    if (fstat(fileno(fd), &st) == -1) {
        fclose(fd);
        std::fprintf(stderr, "%s: %d: Failed to get file size for rai file '%s'\n", __func__, __LINE__, path);
        return false;
    }

    *buffer = (uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fileno(fd), 0);
    if (*buffer == MAP_FAILED) {
        fclose(fd);
        std::fprintf(stderr, "%s: %d: Failed to mmap rai file '%s'\n", __func__, __LINE__, path);
        return false;
    }
    *size = st.st_size;
    return true;
#endif // _WIN32
}

static void unmap_rai_file(uint8_t * buffer, size_t size) {
#ifdef _WIN32
    UnmapViewOfFile(buffer);
#else
    munmap(buffer, size);
#endif // _WIN32
}

struct parakeet_vitisai_context * parakeet_vitisai_init(const char * path_model) {
    if (!path_model) {
        std::fprintf(stderr, "%s: path_model is null\n", __func__);
        return nullptr;
    }

    auto * ctx = new parakeet_vitisai_context;
    ctx->model_path = path_model;

    // Override the model path with the environment variable if it is set
    if (const char * env_model_path = std::getenv("OVERRIDE_PARAKEET_VITISAI_MODEL_PATH")) {
        if (env_model_path[0] != '\0') {
            ctx->model_path = env_model_path;
        }
    }

    // Override the compiled chunk geometry if it is set
    if (const char * env_n_mel = std::getenv("PARAKEET_VITISAI_N_MEL_TIME")) {
        const int v = atoi(env_n_mel);
        if (v > 0) {
            ctx->n_mel_time = v;
        }
    }

    std::fprintf(stderr, "%s: model_path='%s' n_mel_time=%d\n", __func__, ctx->model_path.c_str(), ctx->n_mel_time);

    flexmlrt::client::Options options;
    options.modelPath   = ctx->model_path;
    options.deviceName  = "stx";
    options.debug       = true;
    options.executeMode = 2;
    options.extOptions["enable_preemption"] = true;

    std::fprintf(stderr, "%s: options set: deviceName=stx executeMode=2 enable_preemption=true debug=true\n", __func__);

    if (ctx->model_path.find(".rai") != std::string::npos) {
        std::fprintf(stderr, "%s: mmap-ing .rai file ...\n", __func__);
        if (map_rai_file(ctx->model_path.c_str(), &ctx->fbs_buffer, &ctx->fbs_buffer_size)) {
            std::fprintf(stderr, "%s: mmap ok, fbs_buffer_size=%zu\n", __func__, ctx->fbs_buffer_size);
            options.extOptions["fbs_buffer"]      = ctx->fbs_buffer;
            options.extOptions["fbs_buffer_size"] = ctx->fbs_buffer_size;
            options.extOptions["cache_dir"]       = std::string(".");
            options.subgraphName                  = "vaiml_par_0";
            std::fprintf(stderr, "%s: extOptions set: fbs_buffer fbs_buffer_size subgraphName=%s\n", __func__, options.subgraphName.c_str());
        } else {
            std::fprintf(stderr, "%s: Failed to mmap rai file '%s'\n", __func__, ctx->model_path.c_str());
            delete ctx;
            return nullptr;
        }
    }

    std::fprintf(stderr, "%s: creating flexmlrt::client::Model (may take a moment) ...\n", __func__);
    try {
        ctx->runner = std::make_shared<flexmlrt::client::Model>(options);
        std::fprintf(stderr, "%s: Model constructor returned\n", __func__);

        std::fprintf(stderr, "%s: checking runner->good() ...\n", __func__);
        if (!ctx->runner->good()) {
            throw std::runtime_error("Runner creation ran into an error");
        }
        std::fprintf(stderr, "%s: runner->good() = true\n", __func__);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s: Exception during Vitis AI runner creation: %s\n", __func__, e.what());
        if (ctx->fbs_buffer) {
            unmap_rai_file(ctx->fbs_buffer, ctx->fbs_buffer_size);
        }
        delete ctx;
        return nullptr;
    }
    std::fprintf(stderr, "%s: init complete\n", __func__);
    return ctx;
}

int32_t parakeet_vitisai_n_mel_time(struct parakeet_vitisai_context * ctx) {
    return ctx ? ctx->n_mel_time : 0;
}

void parakeet_vitisai_free(struct parakeet_vitisai_context * ctx) {
    if (!ctx) {
        return;
    }

    std::fprintf(stderr, "%s: releasing Vitis AI encoder context for model '%s'\n", __func__, ctx->model_path.c_str());
    if (ctx->fbs_buffer) {
        unmap_rai_file(ctx->fbs_buffer, ctx->fbs_buffer_size);
    }
    delete ctx;
}

int parakeet_vitisai_encode(
        struct parakeet_vitisai_context * ctx,
        struct ggml_tensor * mel,
        int32_t n_mel_real,
        struct ggml_tensor * out) {
    if (!ctx || !mel || !out) {
        std::fprintf(stderr, "%s: ctx/mel/out must not be null\n", __func__);
        return 0;
    }

    // ggml mel:  ne = [n_mels, n_mel_time, 1, 1] -> frame-major (n_mels contiguous per frame)
    // ggml out:  ne = [n_state, n_frames]        -> frame-major (n_state contiguous per frame)
    const int n_mels     = (int) mel->ne[0];
    const int n_mel_time = (int) mel->ne[1];
    const int n_state    = (int) out->ne[0];
    const int n_frames   = (int) out->ne[1];

    n_mel_real = std::max(0, std::min(n_mel_real, n_mel_time));

    if (n_mel_time != ctx->n_mel_time) {
        std::fprintf(stderr, "%s: mel window (%d frames) does not match compiled model (%d frames)\n",
                __func__, n_mel_time, ctx->n_mel_time);
        return 0;
    }

    std::fprintf(stderr, "%s: n_mels=%d n_mel_time=%d n_mel_real=%d n_state=%d n_frames=%d\n",
            __func__, n_mels, n_mel_time, n_mel_real, n_state, n_frames);

    auto model = ctx->runner;

    std::fprintf(stderr, "%s: calling getIOTensors ...\n", __func__);
    std::vector<flexmlrt::client::ErtTensorType> input_tensors, output_tensors;
    input_tensors  = model->getIOTensors("input",  false);
    output_tensors = model->getIOTensors("output", false);
    std::fprintf(stderr, "%s: getIOTensors done: %zu inputs, %zu outputs\n",
            __func__, input_tensors.size(), output_tensors.size());

    if (input_tensors.size() < 2 || output_tensors.empty()) {
        std::fprintf(stderr, "%s: unexpected model IO (need >=2 inputs [mask, audio_signal], >=1 output), got %zu/%zu\n",
                __func__, input_tensors.size(), output_tensors.size());
        return 0;
    }

    // NOTE: the VAIML-compiled .rai does NOT match the source ONNX graph.
    // The `unwrap-input` compile option (used to force a single partition)
    // rewrote the scalar `length` input into a per-frame boolean validity
    // mask and reordered the inputs. The actual compiled IO is:
    //   in[0]  : bool  [1, n_frames]      -> frame validity mask (true = valid)
    //   in[1]  : fp32  [1, n_mels, n_mel_time] -> audio_signal (feature-major)
    //   out[0] : fp32  [1, n_state, n_frames]  -> encoder output
    // Always trust getMetadata() over the ONNX graph for this model.

    // --- stage + transpose input: ggml [T, M] row-major -> audio_signal [1, M, T] ---
    std::fprintf(stderr, "%s: transposing mel input ...\n", __func__);
    ctx->stage_in.resize((size_t) n_mels * n_mel_time);
    {
        std::vector<float> mel_fm((size_t) n_mels * n_mel_time);
        ggml_backend_tensor_get(mel, mel_fm.data(), 0, mel_fm.size() * sizeof(float));

        float * dst = ctx->stage_in.data();
        for (int t = 0; t < n_mel_time; ++t) {
            const float * src = mel_fm.data() + (size_t) t * n_mels;
            for (int m = 0; m < n_mels; ++m) {
                dst[(size_t) m * n_mel_time + t] = src[m];
            }
        }
    }
    std::fprintf(stderr, "%s: mel transpose done\n", __func__);

    // --- build frame validity mask (replaces the scalar `length` input) ---
    // number of valid encoded frames = ceil(n_mel_real / subsampling_factor)
    const int subsampl = (n_mel_time + n_frames - 1) / n_frames; // ~8
    const int n_valid  = std::min(n_frames, (n_mel_real + subsampl - 1) / subsampl);
    std::vector<uint8_t> mask((size_t) n_frames, 0);
    for (int t = 0; t < n_valid; ++t) {
        mask[t] = 1; // true = valid frame, false = padding
    }

    ctx->stage_out.resize((size_t) n_state * n_frames);

    input_tensors[0].data  = mask.data();          // bool frame mask
    input_tensors[1].data  = ctx->stage_in.data(); // audio_signal
    output_tensors[0].data = ctx->stage_out.data();

    std::fprintf(stderr, "%s: calling model->forward (n_valid=%d/%d subsampl=%d) ...\n",
            __func__, n_valid, n_frames, subsampl);
    try {
        model->forward(input_tensors, output_tensors);
        std::fprintf(stderr, "%s: model->forward returned\n", __func__);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s: Exception during model inference: %s\n", __func__, e.what());
        return 0;
    }

    // --- transpose output: ONNX outputs [1, D, T'] -> ggml [T', D] row-major ---
    {
        std::vector<float> out_fm((size_t) n_state * n_frames); // frame-major
        const float * src = ctx->stage_out.data();
        for (int d = 0; d < n_state; ++d) {
            const float * row = src + (size_t) d * n_frames;
            for (int t = 0; t < n_frames; ++t) {
                out_fm[(size_t) t * n_state + d] = row[t];
            }
        }
        ggml_backend_tensor_set(out, out_fm.data(), 0, out_fm.size() * sizeof(float));
    }

    return 1;
}
