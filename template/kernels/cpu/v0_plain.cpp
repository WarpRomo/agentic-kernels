// out = matrix * vector, one row after the other. rows and columns can be anything from 1.
extern "C" int kernel(const float* matrix, const float* vector, float* out, int rows, int columns, int threads) {
    for (int r = 0; r < rows; r++) {
        double sum = 0;
        for (int c = 0; c < columns; c++) sum += (double)matrix[(long)r * columns + c] * vector[c];
        out[r] = (float)sum;
    }
    return 0;
}
