// =============================================================================
// seam.cuh
//
// one lane per scalar interface transfer. the owner gathers before exchange.
// each rank scatters to all resident replicas after the peer sends complete.
// usage: issue gather_seam and scatter_seam on one batch of indexed fields.
// =============================================================================
struct SeamJob {
    const Real* input[5];
    Real* output[8];
    Count kind;
};
static_assert(sizeof(SeamJob) == 112, "seam job layout");

// each batch binds either eight primitive slots or two staggered components.
// interpolate at the child time in the same precision as the temporal panels.
__device__ void sample_window(const Frame& grid, int ii) {
    const SeamJob& job = static_cast<const SeamJob*>(grid.jobs)[ii];
    for (int kk = 0; kk < int(job.kind); ++kk)
        *job.output[kk] = Real(rk_interpolate(job.input[0][kk], job.input[1][kk],
                                           job.input[2][kk], grid.weight));
}

__device__ void gather_seam(const Frame& grid, int ii) {
    const SeamJob& job = static_cast<const SeamJob*>(grid.jobs)[ii];
    if (!job.input[0]) return;
    Real* value = grid.values + ii;
    if (job.kind == 0) {
        *value = *job.input[0];
    } else if (job.kind == 1) {
        *value = rk_field_mean(*job.input[0], *job.input[1]);
    } else {
        Real row[5];
        for (int jj = 0; jj < 5; ++jj) row[jj] = *job.input[jj];
        if (job.kind == 2) seam_energy_x(row, value);
        else seam_energy_y(row, value);
    }
}

__device__ void scatter_seam(const Frame& grid, int ii) {
    const SeamJob& job = static_cast<const SeamJob*>(grid.jobs)[ii];
    for (int jj = 0; jj < 8 && job.output[jj]; ++jj)
        *job.output[jj] = grid.values[ii];
}

// the final corrector reads only published forecast columns. corners
// have two scalar copies. faces carry six transfers and the fan intercept.
__device__ void publish_tile(const Frame& grid, int ii) {
    const SeamJob& job = static_cast<const SeamJob*>(grid.jobs)[ii];
    if (job.kind == 0) {
        *job.output[0] = *job.output[1] = *job.input[0];
        return;
    }
    for (int kk=0; kk<6; ++kk) *job.output[kk] = job.input[0][kk];
    *job.output[6] = *job.input[1];
}

// bind each cell to its four faces in the same order as the periodic case.
__device__ void accumulate_tile(const Frame& grid, int ii) {
    const SeamJob& job = static_cast<const SeamJob*>(grid.jobs)[ii];
    Real row[44], out[12];
    for (int jj=0; jj<4; ++jj)
        for (int kk=0; kk<6; ++kk) row[6*jj+kk] = job.input[jj][kk];
    for (int kk=0; kk<6; ++kk) {
        row[24+kk] = job.output[7][kk];
        row[30+kk] = job.output[6][kk];
        row[36+kk] = job.input[4][kk];
    }
    row[42] = Real(grid.scale);
    row[43] = Real(grid.weight);
    rmhd_sample_accumulate(row,out);
    for (int kk=0; kk<6; ++kk) {
        *job.output[kk] = out[kk];
        job.output[7][kk] = out[kk+6];
    }
}

__device__ void copy_halo(const Frame& grid, int ii) {
    const SeamJob& job = static_cast<const SeamJob*>(grid.jobs)[ii];
    *job.output[0] = *job.input[0];
}
