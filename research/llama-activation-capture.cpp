#include <llama.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

constexpr size_t max_text_bytes = 16384;
constexpr int qwen35_2b_ffn_width = 6144;

struct TensorTap {
    std::string name;
    std::vector<float> values;
    bool captured = false;
};

struct GraphTaps {
    int width;
    int rows;
    bool swiglu;
    std::vector<TensorTap> taps;
};

bool capture_graph_tensor(ggml_tensor * tensor, bool ask, void * data) {
    auto & state = *static_cast<GraphTaps *>(data);
    const char * name;
    if (state.swiglu) {
        if (tensor->op != GGML_OP_GLU || ggml_get_glu_op(tensor) != GGML_GLU_OP_SWIGLU) return !ask;
        name = tensor->name;
    } else {
        if (tensor->op != GGML_OP_ADD || tensor->src[1] == nullptr) return !ask;
        name = tensor->src[1]->name;
    }
    for (auto & tap : state.taps) {
        if (tap.name != name) continue;
        const bool shape_matches = tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor)
            && tensor->ne[0] == state.width && tensor->ne[1] == state.rows
            && tensor->ne[2] == 1 && tensor->ne[3] == 1;
        if (ask) return shape_matches;
        if (!shape_matches) return false;
        ggml_backend_tensor_get(tensor, tap.values.data(), 0, tap.values.size() * sizeof(float));
        tap.captured = true;
        return true;
    }
    return !ask;
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, std::string_view text, bool add_special) {
    if (text.size() > max_text_bytes) throw std::runtime_error("input exceeds the capture harness text limit");
    const auto length = static_cast<int32_t>(text.size());
    std::vector<llama_token> tokens(length + 4);
    int count = llama_tokenize(vocab, text.data(), length, tokens.data(), tokens.size(), add_special, false);
    if (count < 0 && count != std::numeric_limits<int>::min()) {
        tokens.resize(-count);
        count = llama_tokenize(vocab, text.data(), length, tokens.data(), tokens.size(), add_special, false);
    }
    if (count < 0) throw std::runtime_error("tokenization failed");
    tokens.resize(count);
    return tokens;
}

std::string token_hex(const llama_vocab * vocab, llama_token token) {
    static constexpr char hex[] = "0123456789abcdef";
    std::vector<char> piece(32);
    int count = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, true);
    if (count < 0) {
        piece.resize(-count);
        count = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, true);
    }
    if (count < 0) throw std::runtime_error("token piece lookup failed");
    std::string result;
    result.reserve(count * 2);
    for (int i = 0; i < count; ++i) {
        const auto byte = static_cast<unsigned char>(piece[i]);
        result.push_back(hex[byte >> 4]);
        result.push_back(hex[byte & 15]);
    }
    return result;
}

void write_rows(const llama_vocab * vocab, const std::vector<llama_token> & tokens, int start,
                const char * phase, int layer, const float * values, int width, bool token_text) {
    if (values == nullptr) throw std::runtime_error("model graph did not export layer " + std::to_string(layer));
    for (size_t row = 0; row < tokens.size(); ++row) {
        std::cout << "{\"phase\":\"" << phase << "\",\"position\":" << start + row
                  << ",\"layer\":" << layer << ",\"iteration\":0,\"token_id\":" << tokens[row];
        if (token_text) std::cout << ",\"token_hex\":\"" << token_hex(vocab, tokens[row]) << '"';
        std::cout << ",\"values\":[";
        for (int channel = 0; channel < width; ++channel) {
            const float value = values[row * width + channel];
            if (!std::isfinite(value)) throw std::runtime_error("non-finite layer activation");
            if (channel) std::cout << ',';
            std::cout << value;
        }
        std::cout << "]}\n";
    }
}

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

Model load_model(const char * model_path) {
    auto model_params = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = {nullptr};
    model_params.devices = cpu_only;
    model_params.n_gpu_layers = 0;
    Model model(llama_model_load_from_file(model_path, model_params), llama_model_free);
    if (!model) throw std::runtime_error("could not load GGUF");
    return model;
}

void run(llama_model * model, std::string_view prompt, const char * suffix,
         const std::vector<int> & layers, bool token_text, bool swiglu) {
    char architecture[64] = {};
    llama_model_meta_val_str(model, "general.architecture", architecture, sizeof(architecture));
    const bool encoder = std::strcmp(architecture, "nomic-bert") == 0;
    const bool qwen35 = std::strcmp(architecture, "qwen35") == 0;
    if ((!encoder && !qwen35) || (swiglu && !qwen35)) {
        throw std::runtime_error("unsupported model architecture for this activation tap");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    auto input = tokenize(vocab, prompt, true);
    const auto continuation = tokenize(vocab, suffix, false);
    if (input.empty() || input.size() > 256 || input.size() + continuation.size() > 512
        || (encoder && !continuation.empty())) {
        throw std::runtime_error("use 1 to 256 prompt tokens and at most 512 total tokens; encoder suffix must be empty");
    }
    const int width = swiglu ? qwen35_2b_ffn_width : llama_model_n_embd(model);
    const bool graph_tap = encoder || swiglu;
    GraphTaps graph_taps{width, 0, swiglu, {}};
    for (int layer : layers) {
        if (layer >= llama_model_n_layer(model)) throw std::runtime_error("invalid model layer");
        if (encoder) graph_taps.taps.push_back({"blk." + std::to_string(layer) + ".layer_output_norm.bias", {}});
        if (swiglu) graph_taps.taps.push_back({"ffn_swiglu-" + std::to_string(layer), {}});
    }
    auto context_params = llama_context_default_params();
    context_params.n_ctx = 512;
    context_params.n_batch = context_params.n_ubatch = 256;
    context_params.n_seq_max = 1;
    context_params.n_threads = context_params.n_threads_batch = 4;
    context_params.offload_kqv = false;
    context_params.op_offload = false;
    context_params.embeddings = encoder;
    context_params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    if (graph_tap) {
        context_params.cb_eval = capture_graph_tensor;
        context_params.cb_eval_user_data = &graph_taps;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model, context_params), llama_free);
    if (!ctx) throw std::runtime_error("could not initialize llama.cpp CPU context");
    if (!graph_tap) {
        for (int layer : layers) llama_set_embeddings_layer_inp(ctx.get(), layer, true);
    }
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    auto execute = [&](std::vector<llama_token> & tokens, int start, const char * phase) {
        graph_taps.rows = static_cast<int>(tokens.size());
        for (auto & tap : graph_taps.taps) {
            tap.captured = false;
            tap.values.resize(tokens.size() * width);
        }
        auto batch = llama_batch_get_one(tokens.data(), tokens.size());
        std::vector<int8_t> outputs(tokens.size(), 1);
        batch.logits = outputs.data();
        const int code = encoder ? llama_encode(ctx.get(), batch) : llama_decode(ctx.get(), batch);
        if (code != 0) throw std::runtime_error(std::string(phase) + " returned " + std::to_string(code));
        llama_synchronize(ctx.get());
        for (size_t i = 0; i < layers.size(); ++i) {
            const float * values = nullptr;
            if (graph_tap && graph_taps.taps[i].captured) values = graph_taps.taps[i].values.data();
            if (!graph_tap) values = llama_get_embeddings_layer_inp(ctx.get(), layers[i]);
            write_rows(vocab, tokens, start, phase, layers[i], values, width, token_text);
        }
    };
    execute(input, 0, "prefill");
    for (size_t i = 0; i < continuation.size(); ++i) {
        std::vector<llama_token> next{continuation[i]};
        execute(next, input.size() + i, "decode");
    }
    if (!std::cout) throw std::runtime_error("could not write activation records");
}

void run_stream(llama_model * model, const char * suffix, const std::vector<int> & layers, bool swiglu) {
    for (std::string header; std::getline(std::cin, header);) {
        size_t length = 0;
        const char * limit = header.data() + header.size();
        auto [end, error] = std::from_chars(header.data(), limit, length);
        if (error != std::errc{} || end != limit || length == 0 || length > max_text_bytes) {
            throw std::runtime_error("invalid capture frame length");
        }
        std::string prompt(length, '\0');
        if (!std::cin.read(prompt.data(), length)) throw std::runtime_error("truncated capture frame");
        run(model, prompt, suffix, layers, false, swiglu);
        std::cout << "{\"kind\":\"end_case\"}\n" << std::flush;
    }
    if (!std::cin.eof()) throw std::runtime_error("could not read capture frames");
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s MODEL.gguf PROMPT FIXED_CONTINUATION LAYER [LAYER...]\n"
                             "       %s --stdin MODEL.gguf FIXED_CONTINUATION LAYER [LAYER...]\n"
                             "       %s --stdin-ffn MODEL.gguf FIXED_CONTINUATION LAYER [LAYER...]\n",
                     argv[0], argv[0], argv[0]);
        return 2;
    }
    try {
        std::vector<int> layers;
        for (int i = 4; i < argc; ++i) {
            int layer = 0;
            const std::string_view arg(argv[i]);
            auto [end, error] = std::from_chars(arg.data(), arg.data() + arg.size(), layer);
            if (error != std::errc{} || end != arg.data() + arg.size() || layer < 0
                || std::find(layers.begin(), layers.end(), layer) != layers.end()) {
                throw std::runtime_error("layers must be distinct non-negative integers");
            }
            layers.push_back(layer);
        }
        llama_backend_init();
        {
            const bool swiglu = std::strcmp(argv[1], "--stdin-ffn") == 0;
            const bool stream = swiglu || std::strcmp(argv[1], "--stdin") == 0;
            const auto model = load_model(argv[stream ? 2 : 1]);
            if (stream) run_stream(model.get(), argv[3], layers, swiglu);
            else run(model.get(), argv[2], argv[3], layers, true, false);
        }
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "capture: %s\n", error.what());
        return 1;
    }
}
