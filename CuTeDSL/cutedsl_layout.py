"""Lesson 0: CuTe DSL basics. No GPU needed (host-side @cute.jit).
    pip install "nvidia-cutlass-dsl>=4.6.2"
    python cutedsl_layouts.py
"""
import cutlass.cute as cute

# 2. A layout is a function: coordinate -> offset, given by shape and stride.
@cute.jit
def layouts():
    row_major = cute.make_layout((4, 8), stride=(8, 1))
    cute.printf("row-major (4,8): coord (2,3) -> offset {}", row_major((2, 3)))

    # local_tile = "cut into tiles, give me tile (i, j)". Same call that picks gQ, gK, gO in FA4.
    t = cute.make_identity_tensor((8, 8))           # element at (i,j) is the coordinate (i,j)
    tile = cute.local_tile(t, (4, 4), (1, 0))       # rows 4..7, cols 0..3
    cute.printf("tile (1,0), element (0,0) came from global coord {}", tile[0, 0])

    # The TMEM packing trick: P has half as many FP32 columns as S, and starts at column 64.
    s = cute.make_layout((128, 128), stride=(128 * 1, 1))
    w = cute.make_layout((128, 64))
    cute.printf("w.stride = {}", w.stride)
    p = cute.composition(s, w)
    cute.printf("P view: row 1, col 0 -> S offset {}; row 0, col 1 -> S offset {}", p((1, 0)), p((0, 1)))


if __name__ == "__main__":
    layouts()
