// =============================================================================
// stages.cuh
//
// integrate the four incident fans at each corner, recover the two forecast
// nodes, and publish complete transfers after global validation.
// usage: launch in dependency order on the same stream as the RK stage.
// =============================================================================
struct Corner {
    Trace<10> fan[4];
    const Node* path[4];
    // merge consecutive face endpoints in time order, counting duplicates once.
    __device__ int merge(Trace<5>::Piece* parts) const {
        int cursor[4] = {}, count = 0;
        double next;
        do {
            next = 1.;
            for (int jj = 0; jj < 4; ++jj)
                next = fmin(next, fan[jj].parts[cursor[jj]].end);
            if (parts) parts[count].end = next;
            ++count;
            for (int jj = 0; jj < 4; ++jj)
                if (fan[jj].parts[cursor[jj]].end == next) ++cursor[jj];
        } while (next < 1.);
        return count;
    }
    __device__ bool eval(double time, double* sample) const {
        Real input[46] = {}, out[5];
        for (int jj = 0; jj < 4; ++jj) {
            double q[8];
            for (int kk = 0; kk < 8; ++kk) q[kk] = primitive(path[jj],kk,time);
            if (!physical(q)) return false;
            Real* row = input + 11*jj;
            row[0] = q[0];
            for (int kk = 1; kk < 6; ++kk) row[kk] = q[kk+1];
            row[6] = fan[jj].at(0,time);
            for (int kk = 6; kk < 8; ++kk) row[kk+1] = fan[jj].at(kk,time);
            double lo = fan[jj].at(8,time), hi = fan[jj].at(9,time);
            if (!(lo < 0. && hi > 0.)) return false;
            row[9] = lo;
            row[10] = hi;
        }
        rmhd_sample_corner(input, out);
        for (int kk = 0; kk < 5; ++kk) sample[kk] = out[kk];
        return finite_row(out,5);
    }
};
template<bool Trial> __device__ void integrate_corners(const Frame& grid, int ii) {
    if (!grid.available()) return;
    int base = Trial ? 0 : 3*grid.area();
    int west = grid.shift(ii,0,-1), south = grid.shift(ii,1,-1);
    int faces[] = {ii, south, grid.area()+ii, grid.area()+west};
    int cells[] = {ii, west, south, grid.shift(west,1,-1)};
    Corner corner;
    for (int jj = 0; jj < 4; ++jj) {
        corner.fan[jj].bind(grid, base+faces[jj]);
        corner.path[jj] = grid.cells[cells[jj]].path;
    }
    Trace<5> trace;
    if (!trace.reserve(grid, base+2*grid.area()+ii, corner.merge(nullptr))) return;
    corner.merge(trace.parts);
    if (!trace.integrate(corner, true)) grid.invalid();
}
template<Moment When> __device__ void forecast(const Frame& grid, int ii) {
    if (!grid.available()) return;
    History history{grid, 0, When, 0.};
    Cell& cell = grid.cells[ii];
    Real row[31];
    for (int dd = 0; dd < 2; ++dd) {
        for (int jj = 0; jj < 2; ++jj) {
            double flux[6];
            history.flux(grid.shift(ii,dd,jj),dd,flux);
            for (int kk = 0; kk < 6; ++kk) row[12*dd+6*jj+kk] = flux[kk];
        }
        Real face[4];
        face[dd] = history.emf(ii);
        face[1-dd] = history.emf(grid.shift(ii,1-dd,1));
        face[2] = grid.scale;
        face[3] = cell.entry[6+dd];
        rmhd_sample_forecast_face(face, cell.next + 6+dd);
    }
    for (int kk = 0; kk < 6; ++kk) row[24+kk] = cell.entry[kk];
    row[30] = grid.scale;
    rmhd_sample_forecast_gas(row, cell.next);
}
template<int Index> __device__ void recover_node(const Frame& grid, int ii) {
    if (!grid.available()) return;
    Cell& cell = grid.cells[ii];
    if (!(cell.next[0] > 0 && isfinite(cell.next[0]))) return grid.invalid();
    Real u[8], out[6];
    Node& node = cell.path[Index];
    for (int kk = 0; kk < 5; ++kk) u[kk] = cell.next[kk];
    for (int dd = 0; dd < 2; ++dd) {
        node.normal[dd] = cell.next[6+dd];
        u[5+dd] = rk_field_mean(cell.next[6+dd], grid.cells[grid.shift(ii,dd,1)].next[6+dd]);
    }
    u[7] = cell.next[5];
    rmhd_c2p_2d(u,out);
    for (int kk = 0; kk < 8; ++kk) node.primitive[kk] = kk < 5 ? out[kk] : u[kk];
    if (out[5] != 0 || !physical(node.primitive)) return grid.invalid();
    rmhd_wave_speeds_cell_2d(node.primitive,node.waves);
}
__device__ void prepare_edges(const Frame& grid, int ii) {
    if (!grid.available()) return;
    Cell& cell = grid.cells[ii];
    History final_path{grid, 3*grid.area(), Full, 0.};
    Real row[] = {Real(final_path.emf(ii)),cell.history[0]};
    rmhd_sample_edge_transfer(row,cell.adjusted);
    if (!isfinite(cell.adjusted[0])) grid.invalid();
}
__device__ void prepare_faces(const Frame& grid, int ii) {
    if (!grid.available()) return;
    Cell& cell = grid.cells[ii];
    History final_path{grid, 3*grid.area(), Full, 0.};
    for (int dd = 0; dd < 2; ++dd) {
        Real row[17], out[7];
        double flux[6];
        final_path.flux(ii, dd, flux);
        for (int kk = 0; kk < 6; ++kk) {
            row[kk] = flux[kk];
            row[6+kk] = cell.history[1+6*dd+kk];
        }
        row[12] = cell.adjusted[0];
        row[13] = grid.cells[grid.shift(ii,1-dd,1)].adjusted[0];
        row[14] = grid.value(36+2*dd,ii);
        row[15] = grid.value(37+2*dd,ii);
        row[16] = dd ? .5 : -.5;
        rmhd_sample_face_transfer(row,out);
        if (!finite_row(out,7)) return grid.invalid();
        for (int kk = 0; kk < 6; ++kk) cell.adjusted[1+6*dd+kk] = out[kk];
        cell.intercept[dd] = out[6];
    }
}
__device__ void publish(const Frame& grid, int ii) {
    int xx = ii%(grid.side+1), yy = ii/(grid.side+1);
    const Cell& cell = grid.cells[xx%grid.side + grid.side*(yy%grid.side)];
    grid.field[20].at(xx,yy) = grid.field[33].at(xx,yy) = cell.adjusted[0];
    for (int dd = 0; dd < 2; ++dd) {
        if ((dd ? xx : yy) == grid.side) continue;
        grid.field[34+dd].at(xx,yy) = cell.intercept[dd];
        for (int kk = 0; kk < 6; ++kk)
            grid.field[21+6*dd+kk].at(xx,yy) = cell.adjusted[1+6*dd+kk];
    }
}
__device__ void accumulate_cell(const Frame& grid, int ii) {
    Cell& cell = grid.cells[ii];
    Real row[44], out[12];
    faces_of(grid,ii,true,row);
    for (int kk = 0; kk < 6; ++kk) {
        row[24+kk] = cell.div[kk];
        row[30+kk] = grid.warm ? cell.carry[grid.slot][kk] : 0;
        row[36+kk] = cell.entry[kk];
    }
    row[42] = grid.scale;
    row[43] = grid.weight;
    rmhd_sample_accumulate(row,out);
    for (int kk = 0; kk < 6; ++kk) {
        grid.value(kk,ii) = out[kk];
        cell.carry[1-grid.slot][kk] = out[kk+6];
    }
}
