// keep_kname: LD_PRELOAD workaround for a use-after-free in rocprofv3 --hip-runtime-trace.
//
// rocprofv3 (rocprofiler-sdk 7.2.3) records HIP API arguments by value. For a `const char*`
// argument it stores only the pointer and reads the string when it writes its output at process
// exit. CuPy passes kernel names to hipModuleGetFunction in a temporary that is freed as soon as
// the call returns, so at exit rocprofv3 reads freed memory: garbage names in the trace, or a
// SIGSEGV in strlen inside write_rocpd.
//
// This library interposes the HIP calls that take a string and hands the real function (and so
// rocprofv3) an interned copy of the string that is never freed.
// Set KEEP_KNAME_VERBOSE=1 to print a one-line summary at exit (only if any such call was made).
#define _GNU_SOURCE
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime_api.h>

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIP_SYMBOL_VERSION "hip_4.2"  // version of these symbols in libamdhip64.so.7

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static const char** table = NULL;  // open addressing, power-of-two capacity
static size_t capacity = 0, used = 0, n_calls = 0;

static uint64_t hash(const char* s) {
    uint64_t h = 1469598103934665603ULL;  // FNV-1a
    for (; *s; ++s) h = (h ^ (unsigned char)*s) * 1099511628211ULL;
    return h;
}

static int insert(const char** t, size_t cap, const char* s) {
    for (size_t i = hash(s) & (cap - 1);; i = (i + 1) & (cap - 1))
        if (!t[i]) { t[i] = s; return 1; }
}

// Return a copy of s that lives until process exit; on allocation failure return s unchanged.
static const char* intern(const char* s) {
    if (!s) return s;
    const char* out = s;
    pthread_mutex_lock(&lock);
    ++n_calls;
    if (2 * (used + 1) > capacity) {
        size_t new_cap = capacity ? 2 * capacity : 1024;
        const char** t = calloc(new_cap, sizeof *t);
        if (!t) goto done;
        for (size_t i = 0; i < capacity; ++i) if (table[i]) insert(t, new_cap, table[i]);
        free(table);
        table = t;
        capacity = new_cap;
    }
    for (size_t i = hash(s) & (capacity - 1); table[i]; i = (i + 1) & (capacity - 1))
        if (strcmp(table[i], s) == 0) { out = table[i]; goto done; }
    char* copy = strdup(s);
    if (copy) { insert(table, capacity, copy); ++used; out = copy; }
done:
    pthread_mutex_unlock(&lock);
    return out;
}

// Find the real function in libamdhip64. RTLD_NEXT only searches the global scope, and Python
// loads extension modules (CuPy's driver.so, which pulls in libamdhip64) with RTLD_LOCAL, so
// fall back to a handle on the already-loaded libamdhip64.
static void* next(const char* name) {
    void* f = dlvsym(RTLD_NEXT, name, HIP_SYMBOL_VERSION);
    static const char* libs[] = {"libamdhip64.so.7", "libamdhip64.so"};
    for (int pass = 0; !f && pass < 2; ++pass)
        for (size_t i = 0; !f && i < sizeof libs / sizeof *libs; ++i) {
            void* h = dlopen(libs[i], RTLD_LAZY | (pass == 0 ? RTLD_NOLOAD : 0));
            if (h) f = dlvsym(h, name, HIP_SYMBOL_VERSION);
            if (h && !f) f = dlsym(h, name);
        }
    if (!f) {
        fprintf(stderr, "keep_kname: cannot find the real %s in libamdhip64: %s\n", name, dlerror());
        abort();
    }
    return f;
}

hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t module, const char* kname) {
    static hipError_t (*real)(hipFunction_t*, hipModule_t, const char*) = NULL;
    if (!real) real = next("hipModuleGetFunction");
    return real(function, module, intern(kname));
}

hipError_t hipModuleGetGlobal(hipDeviceptr_t* dptr, size_t* bytes, hipModule_t hmod, const char* name) {
    static hipError_t (*real)(hipDeviceptr_t*, size_t*, hipModule_t, const char*) = NULL;
    if (!real) real = next("hipModuleGetGlobal");
    return real(dptr, bytes, hmod, intern(name));
}

hipError_t hipModuleLoad(hipModule_t* module, const char* fname) {
    static hipError_t (*real)(hipModule_t*, const char*) = NULL;
    if (!real) real = next("hipModuleLoad");
    return real(module, intern(fname));
}

__attribute__((destructor)) static void report(void) {
    const char* v = getenv("KEEP_KNAME_VERBOSE");
    if (n_calls && v && *v && strcmp(v, "0") != 0)  // silent in child processes that make no such calls
        fprintf(stderr, "keep_kname: %zu string arguments kept alive (%zu distinct)\n", n_calls, used);
}
