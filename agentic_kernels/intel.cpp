// Runs an OpenCL kernel on PyTorch's own queue for an Intel GPU, directly on its tensors. PyTorch's
// package for these GPUs brings Intel's SYCL library, which can compile OpenCL while a program runs.
#include <cstring>
#include <string>
#include <sycl/sycl.hpp>
#include <vector>

namespace ex = sycl::ext::oneapi::experimental;

struct Program {
    sycl::kernel pack, attention;
};

static thread_local std::string said;
extern "C" const char* problem() { return said.c_str(); }

extern "C" void* compile(void* queue, const char* source, const char* options) try {
    auto& q = *static_cast<sycl::queue*>(queue);
    auto text = ex::create_kernel_bundle_from_source(q.get_context(), ex::source_language::opencl,
                                                     std::string(source));
    std::vector<std::string> flags;
    for (const char* p = options; *p;) {
        const size_t length = std::strcspn(p, " ");
        flags.emplace_back(p, length);
        p += length + (p[length] == ' ');
    }
    auto ready = ex::build(text, ex::properties{ex::build_options{flags}});
    return new Program{ready.ext_oneapi_get_kernel("pack"), ready.ext_oneapi_get_kernel("attention")};
} catch (const std::exception& e) {
    said = e.what();
    return nullptr;
}

// Only queues the work. What PyTorch queues later waits for it, because the queue keeps the order.
extern "C" int attention(void* queue, void* program, const void* q, const void* k, const void* v, void* packed,
                         void* out, int heads, int q_length, int kv_length, int padded, int d, int rows,
                         float scale) try {
    auto& line = *static_cast<sycl::queue*>(queue);
    auto& p = *static_cast<Program*>(program);
    // SYCL names the dimensions in the opposite order to OpenCL.
    line.submit([&](sycl::handler& h) {
        h.set_args(k, packed, kv_length);
        h.parallel_for(sycl::range<3>(heads, padded, d), p.pack);
    });
    const size_t groups = (q_length + rows - 1) / rows;
    line.submit([&](sycl::handler& h) {
        h.set_args(q, packed, v, out, q_length, kv_length, scale);
        h.parallel_for(sycl::nd_range<2>({(size_t)heads, groups * 16}, {1, 16}), p.attention);
    });
    return 0;
} catch (const std::exception& e) {
    said = e.what();
    return 1;
}

extern "C" int in_order(void* queue) { return static_cast<sycl::queue*>(queue)->is_in_order(); }
