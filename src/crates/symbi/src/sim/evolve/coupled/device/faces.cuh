// =============================================================================
// faces.cuh
//
// partition the temporal stencil at PLM and signal-speed switches.
// usage: form trial fans, then integrate the corrected nodal path.
// =============================================================================
struct Cuts {
    // two roots per quadratic, four PLM boundaries per transverse primitive,
    // two donors, two speed comparisons, trial midpoint and right endpoint.
    double end[2*(4*7*2+2)+2];
    int size;
    __device__ void insert(double time) {
        if (!(time > 0. && time < 1.)) return;
        int pos = size;
        while (pos && end[pos-1] > time) --pos;
        if (pos && end[pos-1] == time) return;
        for (int jj = size; jj > pos; --jj) end[jj] = end[jj-1];
        end[pos] = time;
        ++size;
    }
    __device__ void split(const double* data) {
        Polynomial poly(data[0], data[1], data[2]);
        double a = poly.base, b = poly.linear, c = poly.square;
        if (c == 0.) {
            if (b != 0.) insert(-a/b);
            return;
        }
        double discriminant = b*b - 4.*a*c;
        if (discriminant <= 0.) return;
        double q = -.5 * (b + copysign(sqrt(discriminant), b));
        insert(q/c);
        insert(a/q);
    }
};

__device__ int sector(double left, double right) {
    double center = fabs(left + right)*.5;
    if (left*right <= 0.) return 0;
    if (theta_plm*fabs(left) <= fmin(center, theta_plm*fabs(right))) return 1;
    return center <= theta_plm*fabs(right) ? 2 : 3;
}
__device__ double primitive(const Node* path, int kk, double time) {
    return interpolate(path[0].primitive[kk], path[1].primitive[kk], path[2].primitive[kk], time);
}

struct Face {
    const Frame& grid;
    int axis;
    int cell[4];
    __device__ const Node* path(int jj) const { return grid.cells[cell[jj]].path; }
    __device__ double wave(int jj, int kk, double time) const {
        int index = 2*axis + kk;
        const Node* nodes = path(jj);
        return interpolate(nodes[0].waves[index], nodes[1].waves[index], nodes[2].waves[index], time);
    }
    __device__ void partition(Cuts& cuts) const {
        for (int jj = 0; jj < 2; ++jj) {
            for (int kk = 0; kk < 8; ++kk) {
                if (kk == 5 + axis) continue;
                double data[4][3];
                for (int mm = 0; mm < 3; ++mm) {
                    double middle = path(jj+1)[mm].primitive[kk];
                    double left = middle - path(jj)[mm].primitive[kk];
                    double right = double(path(jj+2)[mm].primitive[kk]) - middle;
                    data[0][mm] = left;
                    data[1][mm] = right;
                    data[2][mm] = 2.*left - right;
                    data[3][mm] = 2.*right - left;
                }
                for (int mm = 0; mm < 4; ++mm) cuts.split(data[mm]);
            }
            double difference[3];
            for (int mm = 0; mm < 3; ++mm) {
                int kk = 2*axis + jj;
                difference[mm] = double(path(1)[mm].waves[kk]) - path(2)[mm].waves[kk];
            }
            cuts.split(difference);
        }
    }
    __device__ int branch(int index, double time) const {
        if (index == 16) return wave(1,0,time) > wave(2,0,time);
        if (index == 17) return wave(1,1,time) < wave(2,1,time);
        int jj = index/8, kk = index%8;
        double mid = primitive(path(jj+1), kk, time);
        return sector(mid - primitive(path(jj),kk,time), primitive(path(jj+2),kk,time) - mid);
    }
    __device__ bool interface_at(double time, double* row) const {
        Real data[32], result[16];
        for (int jj = 0; jj < 4; ++jj)
            for (int kk = 0; kk < 8; ++kk) data[8*jj+kk] = primitive(path(jj), kk, time);
        rmhd_sample_plm(data, result);
        if (!finite_row(result, 16)) return false;
        for (int kk = 0; kk < 16; ++kk) row[kk] = result[kk];
        const Node* face = path(2);
        double normal = Polynomial(face[0].normal[axis], face[1].normal[axis], face[2].normal[axis]).at(time);
        row[5+axis] = row[13+axis] = normal;
        row[16] = fmin(wave(1,0,time), wave(2,0,time));
        row[17] = fmax(wave(1,1,time), wave(2,1,time));
        return true;
    }
    __device__ bool solve(const double* row, double* sample) const {
        if (!(physical(row) && physical(row+8) && row[16] < 0. && row[17] > 0.
            && finite_row(row+16,2))) return false;
        Real input[18], result[8];
        for (int kk = 0; kk < 18; ++kk) input[kk] = row[kk];
        if (axis == 0) rmhd_sample_fan_x(input, result);
        else rmhd_sample_fan_y(input, result);
        for (int kk = 0; kk < 8; ++kk) sample[kk] = result[kk];
        sample[8] = row[16];
        sample[9] = row[17];
        return finite_row(result,8);
    }
    __device__ bool eval(double time, double* sample) const {
        double row[18];
        return interface_at(time, row) && solve(row, sample);
    }
    __device__ bool wave_response(int jj, int side, const Real* delta, double& value) const {
        Real input[8], speeds[4];
        double response[2];
        for (int mm = 0; mm < 2; ++mm) {
            double q[8];
            for (int kk = 0; kk < 8; ++kk) {
                q[kk] = double(path(jj)[1].primitive[kk]) + (mm ? -1. : 1.)*delta[kk];
                input[kk] = q[kk];
            }
            if (!physical(q)) return false;
            rmhd_wave_speeds_cell_2d(input, speeds);
            response[mm] = speeds[2*axis+side];
        }
        value = .5*(response[0]-response[1]);
        return true;
    }
    // at each selector change, integrate the incoming error against
    // the difference of the departing and arriving stencil derivatives.
    __device__ bool correct(const Cuts& cuts, double* add) const {
        bool changed = false;
        double adjustment[18] = {};
        for (int mm = 0; mm+1 < cuts.size; ++mm) {
            double time = cuts.end[mm];
            double before = .5*((mm ? cuts.end[mm-1] : 0.) + time);
            double after = .5*(time + cuts.end[mm+1]);
            History error{grid, 0, Defect, time};
            bool ready[4] = {};
            Real delta[4][8];
            for (int kk = 0; kk < 18; ++kk) {
                if (kk < 16 && kk%8 == 5+axis) continue;
                int old = branch(kk,before), next = branch(kk,after);
                if (old == next) continue;
                changed = true;
                int start = kk < 16 ? kk/8 : 1;
                for (int jj = start; jj < (kk < 16 ? start+3 : 3); ++jj) {
                    if (!ready[jj] && !error.residual(cell[jj], delta[jj])) return false;
                    ready[jj] = true;
                }
                if (kk < 16) {
                    double lo = delta[start][kk%8], mid = delta[start+1][kk%8], hi = delta[start+2][kk%8];
                    double slope[] = {0., theta_plm*(mid-lo), .5*(hi-lo), theta_plm*(hi-mid)};
                    adjustment[kk] += (start ? -.5 : .5)*(slope[old]-slope[next]);
                } else {
                    double a, b;
                    if (!wave_response(1+old,kk-16,delta[1+old],a)
                        || !wave_response(1+next,kk-16,delta[1+next],b)) return false;
                    adjustment[kk] += a-b;
                }
            }
        }
        if (!changed) return true;
        double mid[18], plus[18], minus[18], hi[10], lo[10];
        if (!interface_at(.5, mid)) return false;
        for (int kk = 0; kk < 18; ++kk) {
            plus[kk] = mid[kk] + adjustment[kk];
            minus[kk] = mid[kk] - adjustment[kk];
        }
        if (!solve(plus, hi) || !solve(minus, lo)) return false;
        for (int kk = 0; kk < 10; ++kk) add[kk] = .5*(hi[kk]-lo[kk]);
        return true;
    }
};

template<bool Trial> __device__ void integrate_faces(const Frame& grid, int ii) {
    if (!grid.available()) return;
    int dd = ii/grid.area(), index = ii%grid.area();
    Face face{grid, dd, {}};
    for (int jj = 0; jj < 4; ++jj) face.cell[jj] = grid.shift(index, dd, jj-2);
    Cuts cuts;
    cuts.size = 0;
    face.partition(cuts);
    if (Trial) cuts.insert(.5);
    cuts.end[cuts.size++] = 1.;
    Trace<10> flux;
    if (!flux.reserve(grid, (Trial ? 0 : 3*grid.area()) + ii, cuts.size)) return;
    for (int jj = 0; jj < cuts.size; ++jj) flux.parts[jj].end = cuts.end[jj];
    if (!flux.integrate(face, false) || (!Trial && !face.correct(cuts, flux.head->add))) grid.invalid();
}
