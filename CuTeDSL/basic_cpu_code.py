import time
import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr

# 1. Two clocks: Python's print() runs while compiling, cute.printf() runs when the program runs.
# Lowering pipeline:
# Python function
#   → MLIR (CuTe dialects)
#   → MLIR (LLVM dialect)          ← f.ir_module
#   → LLVM IR
#   → x86 object code, in memory
#   → JIT linker fills in addresses (e.g. printf)
#   → executable page              ← f.capi_func points here
# LLVM's JIT does produce object code, like the contents of a .o file, and then links it. It just does both steps in memory.
@cute.jit
def two_clocks(x: Int32, use_double: cutlass.Constexpr[bool]):
    print("[compile time] x is a placeholder:", type(x).__name__, "| use_double =", use_double)
    if const_expr(use_double):      # decided while compiling; the other branch is never generated
        y = x * 2
    else:
        y = x + 1
    if y > 10:                      # becomes a real branch in the generated program
        cute.printf("[run time] y = {} (big)", y)
    else:
        cute.printf("[run time] y = {} (small)", y)


if __name__ == "__main__":
    f = cute.compile(two_clocks, Int32(0), True)
    print("--- compiled; now calling it twice")
    time.sleep(3600)
    f(3)
    f(9)
