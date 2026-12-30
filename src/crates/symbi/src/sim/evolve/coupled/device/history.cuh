// =============================================================================
// history.cuh
//
// temporal integrals of a fan or a corner, with one record per switch.
// usage: reserve a trace, integrate in time order, then query its moments.
// =============================================================================
struct Polynomial {
    double base, linear, square;
    __device__ Polynomial(double lo, double mid, double hi) {
        base = lo;
        square = 2. * ((hi - mid) - (mid - lo));
        linear = (hi - lo) - square;
    }
    __device__ double at(double time) const {
        return base + time * (linear + time * square);
    }
};
__device__ double interpolate(double lo, double mid, double hi, double time) {
    if (time == 0.) return lo;
    if (time == .5) return mid;
    if (time == 1.) return hi;
    return Polynomial(lo, mid, hi).at(time);
}

enum Moment { Mid, Full, Defect };

template<int Width> struct Trace {
    struct Head { double base[Width], mean[Width], first[Width], second[Width], add[Width]; };
    struct Piece {
        double end, start[Width], moment[Width], sample[3][Width];
        __device__ double prefix(int kk, double span, double z, double& integral) const {
            Polynomial poly(sample[0][kk], sample[1][kk], sample[2][kk]);
            integral = start[kk] + span*(poly.base + z*(poly.linear/2. + z*poly.square/3.));
            return moment[kk] + span*(start[kk] + span*(poly.base/2.
                + z*(poly.linear/6. + z*poly.square/12.)));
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
            return .5*(head->base[kk] + head->first[kk] + head->add[kk]) + .25*head->second[kk];
        int ii = find(time);
        double span = time - left(ii), integral;
        double moment = parts[ii].prefix(kk, span, span/(parts[ii].end-left(ii)), integral);
        return moment - time*time*(head->first[kk]*.5 + time*head->second[kk]/3.);
    }
    __device__ double at(int kk, double time) const {
        int ii = find(time);
        const Piece& piece = parts[ii];
        double z = (time - left(ii))/(piece.end - left(ii));
        return head->base[kk] + interpolate(piece.sample[0][kk], piece.sample[1][kk],
            piece.sample[2][kk], z) + head->add[kk];
    }
    template<class Sampler> __device__ bool integrate(Sampler& sampler, bool open) {
        double total[Width] = {}, first[Width] = {};
        if (!sampler.eval(0., head->base)) return false;
        for (int ii = 0; ii < count; ++ii) {
            Piece& part = parts[ii];
            double lo = left(ii), hi = part.end, mid = .5*(lo+hi);
            double gauss = sqrt(.6), delta = (hi-lo)*.5*gauss;
            for (int jj = open ? 0 : 1; jj < 3; ++jj) {
                double time = open ? mid + (jj-1)*delta : (jj == 1 ? mid : hi);
                if (!sampler.eval(time, part.sample[jj])) return false;
                for (int kk = 0; kk < Width; ++kk) part.sample[jj][kk] -= head->base[kk];
            }
            for (int kk = 0; kk < Width; ++kk) {
                if (open) {
                    double a = part.sample[0][kk], b = part.sample[1][kk], c = part.sample[2][kk];
                    double center = b + ((a-b)+(c-b))/(2.*gauss*gauss);
                    part.sample[0][kk] = center - (c-a)/(2.*gauss);
                    part.sample[2][kk] = center + (c-a)/(2.*gauss);
                } else {
                    part.sample[0][kk] = ii ? parts[ii-1].sample[2][kk] : 0.;
                }
                part.start[kk] = total[kk];
                part.moment[kk] = first[kk];
                first[kk] = part.prefix(kk, hi-lo, 1., total[kk]);
            }
        }
        for (int kk = 0; kk < Width; ++kk) {
            head->first[kk] = 6.*first[kk] - 2.*total[kk];
            head->second[kk] = 3.*total[kk] - 6.*first[kk];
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
        row[1] += .5 * (corner(ii).get(1+2*dd, moment, time)
            + corner(grid.shift(ii, 1-dd, 1)).get(2+2*dd, moment, time));
    }
    __device__ double magnetic(int ii, int dd) const {
        double lo = emf(ii), hi = emf(grid.shift(ii, 1-dd, 1));
        return grid.scale * (dd == 0 ? lo - hi : hi - lo);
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
            for (int kk = 0; kk < 6; ++kk) increment[kk] += grid.scale * (lo[kk] - hi[kk]);
            input[14+dd] = .5*(magnetic(ii,dd) + magnetic(above,dd));
        }
        for (int kk = 0; kk < 6; ++kk) input[8+kk] = increment[kk];
        rmhd_sample_tangent(input, delta);
        return finite_row(delta, 8);
    }
};
