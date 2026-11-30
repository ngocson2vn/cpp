# Binary formats
Both float32 and float16 are IEEE 754 binary formats. Each has a sign bit, a biased exponent and a fraction (mantissa):

| | Sign | Exponent | Fraction | Bias | Largest finite | Smallest normal |
|---|---|---|---|---|---|---|
| float32 | 1 | 8 | 23 | 127 | ~3.4e38 | ~1.18e-38 |
| float16 (binary16) | 1 | 5 | 10 | 15 | **65504** | ~6.1e-5 |

```
float32:  S EEEEEEEE FFFFFFFFFFFFFFFFFFFFFFF
float16:  S EEEEE    FFFFFFFFFF
```

A normal number's value is `(-1)^S × 1.F × 2^(E − bias)`. 

Two exponent values (E bits) are reserved. All zeros (E bits are zeros) means zero or a subnormal (`0.F × 2^(1−bias)`). 
All ones (E bits are ones) means infinity (F == 0) or NaN (F != 0).

Note that `1.F = 1 + N / 2^23`, where `N` is the corresponding integer represented by F bits.

## Inf and NaN
In float32, Inf and NaN are the values whose **exponent field is all ones**, E = 255 (`11111111`). The fraction F tells them apart.

### Definitions

Write the 32 bits as `S | E (8 bits) | F (23 bits)`.

**Infinity:** E = 255 **and** F = 0
- S = 0 → **+Inf** = `0 11111111 00000000000000000000000` = `0x7F800000`
- S = 1 → **−Inf** = `1 11111111 00000000000000000000000` = `0xFF800000`

**NaN:** E = 255 **and** F ≠ 0
- S can be 0 or 1. The sign of a NaN has no numeric meaning.
- Any of the 2²³ − 1 nonzero values of F gives a NaN, so there are many NaN bit patterns. The extra fraction bits are called the **payload**.
- The **top bit of F** (bit 22) splits NaNs into two kinds:

| Bit 22 of F | Kind | Behavior |
|---|---|---|
| 1 | **Quiet NaN (qNaN)** | propagates silently through arithmetic |
| 0 (rest of F ≠ 0) | **Signaling NaN (sNaN)** | raises the *invalid* exception when used, then becomes a qNaN |

The canonical quiet NaN is `0 11111111 10000000000000000000000` = `0x7FC00000`. This is what operations like `0.0f/0.0f` produce on most hardware. x86 actually produces the negative version, `0xFFC00000`.

### Summary

| S | E | F | Value |
|---|---|---|---|
| 0 | 255 | 0 | +Inf |
| 1 | 255 | 0 | −Inf |
| any | 255 | ≠ 0, bit 22 = 1 | quiet NaN |
| any | 255 | ≠ 0, bit 22 = 0 | signaling NaN |

### As C code

```c
#include <stdint.h>

static int is_inf(uint32_t b)  { return ((b >> 23) & 0xFF) == 0xFF && (b & 0x7FFFFF) == 0; }
static int is_nan(uint32_t b)  { return ((b >> 23) & 0xFF) == 0xFF && (b & 0x7FFFFF) != 0; }
static int is_qnan(uint32_t b) { return is_nan(b) &&  (b & 0x400000); }
static int is_snan(uint32_t b) { return is_nan(b) && !(b & 0x400000); }
```

With the sign masked off, these become compact integer comparisons:

```c
uint32_t a = b & 0x7FFFFFFF;   // drop sign
int inf = (a == 0x7F800000);
int nan = (a >  0x7F800000);   // all-ones exponent with nonzero fraction
```

The second form works because, once the sign is removed, the bit patterns of positive floats increase in the same order as their values. +Inf is the largest non-NaN pattern, so anything above it must be a NaN.

In practice, `isinf(x)` and `isnan(x)` from `<math.h>` (or `std::isinf` / `std::isnan` in C++) do the same checks. Don't test for NaN with `x == NAN`: NaN compares unequal to everything, itself included, so that expression is always false.


# Convert float32 to float16
Going from 32 to 16 bits takes four steps:
1. Keep the sign.
2. Re-bias the exponent: `e16 = e32 − 127 + 15`.
3. Cut the fraction from 23 bits to 10, **rounding** the 13 bits you drop.
4. Handle the edge cases: overflow to infinity, underflow to subnormals or zero, and NaN/Inf passthrough.

