// Runs a kernel for the NPU on the processor and counts its steps and its stack. A kernel that
// never ends, or that steps outside its three blocks (checked by the compiler's sanitizers), stops here.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#define BLOCK 131072
void *given[3];
void controlled_act(unsigned);
static long steps;
static uintptr_t top, lowest;
__attribute__((no_sanitize_coverage)) void __sanitizer_cov_trace_pc(void) {
    const uintptr_t here = (uintptr_t)__builtin_frame_address(0);
    if (here < lowest) lowest = here;
    if (++steps > MAX_STEPS) { fprintf(stderr, "The kernel took more than %ld steps, so it may never end.\n", (long)MAX_STEPS); _Exit(3); }
}
__attribute__((no_sanitize_coverage)) int main(void) {
    for (int i = 0; i < 3; i++) given[i] = aligned_alloc(64, BLOCK);  // exactly this long, so a step too far is seen
    while (fread(given[0], BLOCK, 1, stdin) == 1 && fread(given[1], BLOCK, 1, stdin) == 1) {
        for (int i = 0; i < BLOCK / 4; i++) ((float *)given[2])[i] = __builtin_nanf("");
        steps = 0, top = lowest = (uintptr_t)__builtin_frame_address(0);
        controlled_act(1);
        const long used[2] = {steps, (long)(top - lowest)};
        fwrite(used, sizeof used, 1, stdout), fwrite(given[2], BLOCK, 1, stdout), fflush(stdout);
    }
    return 0;
}
