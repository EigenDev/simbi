// =============================================================================
// layout.cuh
//
// periodic staggered grid, transient forecast fields and interval storage.
// usage: pass one frame by value to each launch on the grid's stream.
// =============================================================================
using Count = unsigned long long;
struct View {
    Real* data;
    unsigned origin, pitch;
    __device__ Real& at(int xx, int yy) const { return data[origin + xx + pitch * yy]; }
};
struct Node {
    Real primitive[8], normal[2], waves[4];
};
struct Cell {
    Node path[3], euler;
    Real entry[8], history[13], div[6], adjusted[13], intercept[2], next[8], carry[2][6];
};
struct Span {
    Count offset, pieces;
};
struct Frame {
    View field[40];
    Cell *cells;
    Span *spans;
    double *pool;
    Count *status;
    Count capacity;
    double scale, weight;
    int side, stage, slot, warm;
    void *jobs;
    Real *values;
    __device__ int area() const { return side * side; }
    __device__ int shift(int ii, int axis, int amount) const {
        int stride = axis == 0 ? 1 : side;
        int coord = (ii / stride) % side;
        return ii + stride * ((coord + side + amount) % side - coord);
    }
    __device__ Real& value(int field_id, int ii) const {
        return field[field_id].at(ii % side, ii / side);
    }
    __device__ bool available() const {
        // stage boundaries separate producer and consumer launches. concurrent
        // reservations in a producer kernel also read these words atomically.
        return atomicAdd(status + 1, 0ULL) == 0 && atomicAdd(status, 0ULL) <= capacity;
    }
    __device__ void invalid() const { atomicAdd(status + 1, 1ULL); }
};
static_assert(sizeof(Cell) == 118 * sizeof(Real), "forecast layout");
static_assert(sizeof(Frame) == 728, "frame layout");

template<class T> __device__ bool finite_row(const T* row, int len) {
    for (int kk = 0; kk < len; ++kk) if (!isfinite(row[kk])) return false;
    return true;
}
template<class T> __device__ bool physical(const T* q) {
    double vx = q[2], vy = q[3], vz = q[4];
    return finite_row(q, 8) && q[0] > 0 && q[1] > 0 && vx*vx + vy*vy + vz*vz < 1.;
}
__device__ void reset_pool(const Frame& grid, int ii) {
    if (ii == 0) grid.status[0] = grid.status[1] = 0;
}
__device__ void capture(const Frame& grid, int ii) {
    Cell& cell = grid.cells[ii];
    Node& node = grid.stage ? cell.euler : cell.path[0];
    for (int kk = 0; kk < 8; ++kk) {
        if (grid.stage == 0) cell.entry[kk] = grid.value(kk < 6 ? kk : kk + 8, ii);
        node.primitive[kk] = grid.value(6 + kk, ii);
    }
    for (int dd = 0; dd < 2; ++dd) node.normal[dd] = grid.value(14 + dd, ii);
    for (int kk = 0; kk < 4; ++kk) node.waves[kk] = grid.value(16 + kk, ii);
    if (grid.stage == 0) {
        for (int kk = 0; kk < 13; ++kk) cell.history[kk] = grid.value(20 + kk, ii);
    } else {
        Real row[26];
        for (int kk = 0; kk < 13; ++kk) {
            row[kk] = cell.history[kk];
            row[13 + kk] = grid.value(20 + kk, ii);
        }
        rmhd_sample_history(row, cell.history);
    }
}
__device__ void faces_of(const Frame& grid, int ii, bool final_flux, Real* row) {
    for (int dd = 0; dd < 2; ++dd) {
        for (int jj = 0; jj < 2; ++jj) {
            const Cell& src = grid.cells[grid.shift(ii, dd, jj)];
            const Real* data = final_flux ? src.adjusted : src.history;
            for (int kk = 0; kk < 6; ++kk)
                row[12*dd + 6*jj + kk] = data[1 + 6*dd + kk];
        }
    }
}
__device__ void chord(const Frame& grid, int ii) {
    Cell& cell = grid.cells[ii];
    cell.path[2] = cell.euler;
    Node& mid = cell.path[1];
    const Node &lo = cell.path[0], &hi = cell.path[2];
    for (int kk = 0; kk < 8; ++kk)
        mid.primitive[kk] = Real(.5) * (lo.primitive[kk] + hi.primitive[kk]);
    for (int dd = 0; dd < 2; ++dd)
        mid.normal[dd] = Real(.5) * (lo.normal[dd] + hi.normal[dd]);
    for (int kk = 0; kk < 4; ++kk)
        mid.waves[kk] = Real(.5) * (lo.waves[kk] + hi.waves[kk]);
    Real row[25];
    faces_of(grid, ii, false, row);
    row[24] = grid.scale;
    rmhd_sample_divergence(row, cell.div);
}
