// =============================================================================
// history.cuh
//
// temporal integrals of a fan or a corner, with one record per switch.
// usage: reserve a trace, integrate in time order, then query its moments.
// =============================================================================
enum Moment { Mid, Full, Defect };

template<int Width> struct Trace {
    struct Head { double base[Width], mean[Width], first[Width], second[Width], add[Width]; };
    struct Piece {
        double end, start[Width], moment[Width], sample[3][Width];
        __device__ double prefix(int kk, double span, double z, double& integral) const {
            double next;
            rk_prefix(sample[0][kk], sample[1][kk], sample[2][kk],
                      span, z, start[kk], moment[kk], integral, next);
            return next;
        }
    };
    Head* head;
    Piece* parts;
    int count;
    __device__ void bind(const Frame& grid, int index) {
        Span range = grid.spans[index];
        head = reinterpret_cast<Head*>(grid.pool + range.offset);
        parts = reinterpret_cast<Piece*>(head + 1);
        count = int(range.pieces);
    }
    __device__ bool reserve(const Frame& grid, int index, int pieces) {
        Count size = (sizeof(Head) + pieces * sizeof(Piece))/sizeof(double);
        Count offset = atomicAdd(grid.status, size);
        if (offset + size > grid.capacity) return false;
        grid.spans[index] = Span{offset, Count(pieces)};
        bind(grid, index);
        return true;
    }
    __device__ double left(int ii) const { return ii ? parts[ii-1].end : 0.; }
    __device__ int find(double time) const {
        int ii = 0;
        while (ii+1 < count && parts[ii].end < time) ++ii;
        return ii;
    }
    __device__ double get(int kk, Moment which, double time) const {
        if (which == Full) return head->mean[kk] + head->add[kk];
        if (which == Mid)
            return rk_midpoint(head->base[kk],head->first[kk],head->second[kk],head->add[kk]);
        int ii = find(time);
        double span = time - left(ii), integral;
        double moment = parts[ii].prefix(kk, span, span/(parts[ii].end-left(ii)), integral);
        return rk_defect(moment, time, head->first[kk], head->second[kk]);
    }
    __device__ double at(int kk, double time) const {
        int ii = find(time);
        const Piece& piece = parts[ii];
        double z = (time - left(ii))/(piece.end - left(ii));
        return head->base[kk] + rk_interpolate(piece.sample[0][kk], piece.sample[1][kk],
            piece.sample[2][kk], z) + head->add[kk];
    }
    template<class Sampler> __device__ bool integrate(Sampler& sampler, bool open) {
        double total[Width] = {}, first[Width] = {};
        if (!sampler.eval(0., head->base)) return false;
        for (int ii = 0; ii < count; ++ii) {
            Piece& part = parts[ii];
            double lo = left(ii), hi = part.end, times[3];
            rk_times(lo, hi, times[0], times[1], times[2]);
            if (!open) times[2] = hi;
            for (int jj = open ? 0 : 1; jj < 3; ++jj) {
                double time = times[jj];
                if (!sampler.eval(time, part.sample[jj])) return false;
                for (int kk = 0; kk < Width; ++kk) part.sample[jj][kk] -= head->base[kk];
            }
            for (int kk = 0; kk < Width; ++kk) {
                if (open) {
                    double a = part.sample[0][kk], b = part.sample[1][kk], c = part.sample[2][kk];
                    rk_endpoints(a, b, c, part.sample[0][kk], part.sample[2][kk]);
                } else {
                    part.sample[0][kk] = ii ? parts[ii-1].sample[2][kk] : 0.;
                }
                part.start[kk] = total[kk];
                part.moment[kk] = first[kk];
                first[kk] = part.prefix(kk, hi-lo, 1., total[kk]);
            }
        }
        for (int kk = 0; kk < Width; ++kk) {
            rk_projection(total[kk], first[kk], head->first[kk], head->second[kk]);
            head->mean[kk] = head->base[kk] + total[kk];
            head->add[kk] = 0.;
        }
        return true;
    }
};

struct History {
    const Frame& grid;
    int base;
    Moment moment;
    double time;
    __device__ Trace<5> corner(int ii) const {
        Trace<5> trace;
        trace.bind(grid, base + 2*grid.area() + ii);
        return trace;
    }
    __device__ double emf(int ii) const { return corner(ii).get(0, moment, time); }
    __device__ void flux(int ii, int dd, double* row) const {
        Trace<10> face;
        face.bind(grid, base + dd*grid.area() + ii);
        for (int kk = 0; kk < 6; ++kk) row[kk] = face.get(kk, moment, time);
        row[1] += rk_mean(corner(ii).get(1+2*dd, moment, time),
            corner(grid.shift(ii, 1-dd, 1)).get(2+2*dd, moment, time));
    }
    __device__ double magnetic(int ii, int dd) const {
        double lo = emf(ii), hi = emf(grid.shift(ii, 1-dd, 1));
        return rk_increment(grid.scale, dd ? hi : lo, dd ? lo : hi);
    }
    __device__ bool residual(int ii, Real* delta) const {
        double increment[6] = {};
        Real input[16];
        for (int kk = 0; kk < 8; ++kk) input[kk] = grid.cells[ii].path[1].primitive[kk];
        for (int dd = 0; dd < 2; ++dd) {
            int above = grid.shift(ii, dd, 1);
            double lo[6], hi[6];
            flux(ii, dd, lo);
            flux(above, dd, hi);
            for (int kk = 0; kk < 6; ++kk) increment[kk] += rk_increment(grid.scale, lo[kk], hi[kk]);
            input[14+dd] = rk_mean(magnetic(ii,dd), magnetic(above,dd));
        }
        for (int kk = 0; kk < 6; ++kk) input[8+kk] = increment[kk];
        rmhd_sample_tangent(input, delta);
        return finite_row(delta, 8);
    }
};
