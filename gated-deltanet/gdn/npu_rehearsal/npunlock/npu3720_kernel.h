// Stands in for npunlock's header when a kernel is rehearsed on the processor.
#include <stdint.h>
#define __fp16 _Float16
typedef struct { unsigned element_count; } act_abi_invocation;
extern void *given[3];
#define ACT_ABI_LOAD_INVOCATION32_OR_RETURN(p, i) ((void)(p), (i).element_count = 32768u)
#define ACT_ABI_INPUT_PTR32(type, i, n) ((type *)given[n])
#define ACT_ABI_OUTPUT_PTR32(type, i, n) ((type *)given[n])
