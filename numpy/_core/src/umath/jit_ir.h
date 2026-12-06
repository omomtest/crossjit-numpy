/* Standalone CrossJIT v4 elementwise DAG IR definitions.
 * Kept free of Python/NumPy headers so both NumPy and libcrossjit_llvm share it. */
#ifndef NUMPY_CORE_SRC_UMATH_JIT_IR_H
#define NUMPY_CORE_SRC_UMATH_JIT_IR_H

#include <stdint.h>

#define CJ_MAX_NODES 12
#define CJ_MAX_INPUTS 16
#define CJ_MAX_SLOTS (CJ_MAX_INPUTS + CJ_MAX_NODES)

typedef enum {
    CJ_OP_ADD = 0,
    CJ_OP_SUBTRACT = 1,
    CJ_OP_MULTIPLY = 2,
    CJ_OP_TRUE_DIVIDE = 3,
    CJ_OP_NEGATIVE = 4,
    CJ_OP_MINIMUM = 5,
    CJ_OP_MAXIMUM = 6,
    CJ_OP_SQRT = 7,
} CjPrimitiveOpcode;

typedef struct {
    uint8_t op;
    uint8_t left;
    uint8_t right;
    uint8_t output;
} CjKernelNode;

#endif /* NUMPY_CORE_SRC_UMATH_JIT_IR_H */
