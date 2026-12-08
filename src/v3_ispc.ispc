export void ispc_convolve_rows(const uniform uint8 img_in[], uniform uint8 out[],
                               uniform int W, uniform int H,
                               const uniform float K[], uniform int ksize,
                               uniform int R, uniform int y_start, uniform int y_end) {
    if (y_start >= y_end || R < 0) return;

    for (uniform int y = y_start; y < y_end; ++y) {
        foreach (x = R ... (W - R)) {
            float s = 0.0f;
            for (uniform int ky = -R; ky <= R; ++ky) {
                uniform int row_offset = (y + ky) * W;
                uniform int k_offset = (ky + R) * ksize + R;
                for (uniform int kx = -R; kx <= R; ++kx) {
                    s += (float)img_in[row_offset + (x + kx)] * K[k_offset + kx];
                }
            }
            out[y * W + x] = (uint8)(s + 0.5f);
        }
    }
}
