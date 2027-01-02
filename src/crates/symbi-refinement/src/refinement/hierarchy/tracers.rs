// =============================================================================
// tracers.rs
//
// seed and transfer tracers between levels using the cells that own their mass.
//
// usage:
//   hierarchy.attach_mass_tracers(count);
// =============================================================================

use super::super::tracer_interface::{
    InterfaceTransfer, interface_faces_with_layout, interface_transport_kernels,
};
use super::Hierarchy;
use symbi_algebra::OrderedNumeric;
use symbi_geometry::Metric;
use symbi_hydro::Scalar;
use symbi_hydro::regime::Regime;
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    /// seed tracers from the hierarchy's active composite mass: covered coarse
    /// cells are omitted and their finest available children supply the mass.
    pub fn seed_mass_tracers(&self, n: usize) -> symbi_sim::tracers::TracerSet<NDIM> {
        assert!(
            self.levels[0].state.geom.coords == symbi_geometry::Geometry::Cartesian,
            "refined mass tracers require cartesian geometry"
        );
        assert!(
            self.levels[0]
                .state
                .geom
                .interior
                .spaces
                .iter()
                .all(|space| space.lo == 0),
            "refined mass tracers require a root grid beginning at global index zero"
        );

        let root_cells: [usize; NDIM] =
            std::array::from_fn(|aa| self.levels[0].state.geom.interior.spaces[aa].size());
        let mut owners = Vec::new();
        let mut cells = Vec::new();
        let mut masses = Vec::new();
        for (ll, level) in self.levels.iter().enumerate() {
            let scale = 1usize
                .checked_shl(ll as u32)
                .expect("refinement level exceeds machine index width");
            let global_cells: [usize; NDIM] = std::array::from_fn(|aa| root_cells[aa] * scale);
            let geometry = level
                .state
                .geom
                .block_geometry_at::<Sc, _>(level.state.physics.metric);
            for coord in level.state.geom.interior.iter() {
                if !level.state.composite_ownership.owns_leaf(coord) {
                    continue;
                }
                let center = geometry.centroid(coord);
                let widths = level.state.geom.dx;
                let lo = std::array::from_fn(|aa| center[aa].to_f64() - 0.5 * widths[aa]);
                // a level's index is already absolute on its own refined lattice, which the
                // root grid anchors at zero, so the coordinate addresses that lattice directly.
                let cell: [usize; NDIM] = std::array::from_fn(|aa| coord[aa] as usize);
                owners.push(symbi_sim::tracers::cell_container_id(
                    symbi_sim::tracers::cell_address(cell, global_cells),
                    ll as u8,
                ));
                cells.push((lo, widths));
                masses.push(
                    level.state.fields.cons.den.view().at(coord).to_f64()
                        * geometry.volume(coord).to_f64(),
                );
            }
        }
        symbi_sim::tracers::seed_weighted_cells(&owners, &cells, &masses, n)
    }

    /// seed the active composite hierarchy once and partition the resulting
    /// globally identified population onto the levels that own its cells.
    pub fn attach_mass_tracers(&mut self, n: usize) {
        let seeded = self.seed_mass_tracers(n);
        let mut per_level: Vec<symbi_sim::tracers::TracerSet<NDIM>> = (0..self.levels.len())
            .map(|_| symbi_sim::tracers::TracerSet {
                weight: seeded.weight,
                run_seed: seeded.run_seed,
                next_id: seeded.next_id,
                ..Default::default()
            })
            .collect();
        for ii in 0..seeded.len() {
            let (level, _) = symbi_sim::tracers::cell_container_address(seeded.owner[ii])
                .expect("composite seed produced a non-cell owner");
            let target = per_level
                .get_mut(level as usize)
                .expect("composite seed owner names an absent refinement level");
            target.x.push(seeded.x[ii]);
            target.id.push(seeded.id[ii]);
            target.cohort.push(seeded.cohort[ii]);
            target.flags.push(seeded.flags[ii]);
            target.owner.push(seeded.owner[ii]);
            target.step_owner.push(seeded.step_owner[ii]);
            target.step_flags.push(seeded.step_flags[ii]);
        }
        for (level, tracers) in self.levels.iter_mut().zip(per_level) {
            level.state.tracers = Some(tracers);
        }
    }

    /// relocate continuous particles onto the finest active level containing
    /// their authoritative physical position.
    pub fn migrate_continuous_tracers_to_finest(&mut self) -> Result<usize, String> {
        let descriptors: Vec<_> = self
            .levels
            .iter()
            .enumerate()
            .map(|(level, data)| {
                (
                    level,
                    symbi_sim::tracers::partition_physical_bounds(&data.state.geom),
                    data.state.geom.maps,
                    data.state.geom.x_lo,
                    data.state.geom.dx,
                    data.state.geom.interior.clone(),
                    self.tracer_layout(level),
                )
            })
            .collect();
        let metadata = self
            .levels
            .iter()
            .filter_map(|level| level.state.continuous_tracers.as_ref())
            .max_by_key(|tracers| usize::from(tracers.len > 0))
            .map(|tracers| {
                (
                    tracers.order,
                    tracers.weight,
                    tracers.run_seed,
                    tracers.next_id,
                    tracers.injection_remainder,
                )
            })
            .ok_or_else(|| "continuous tracer population is missing".to_string())?;
        let locate = |position: [f64; NDIM]| {
            descriptors.iter().rev().find_map(
                |(level, bounds, maps, x_lo, dx, interior, layout)| {
                    if (0..NDIM)
                        .any(|dd| position[dd] < bounds[dd].0 || position[dd] >= bounds[dd].1)
                    {
                        return None;
                    }
                    let coord: [isize; NDIM] = std::array::from_fn(|dd| match maps {
                        Some(maps) => maps[dd].index_at(position[dd]),
                        None => ((position[dd] - x_lo[dd]) / dx[dd]).floor() as isize,
                    });
                    if !interior.contains(coord) {
                        return None;
                    }
                    // the level's own patch may start away from the origin, so rebase the
                    // coordinate onto the tile before offsetting it into the global lattice.
                    let cell: [usize; NDIM] = std::array::from_fn(|dd| {
                        layout.tile_offset[dd] + (coord[dd] - interior.spaces[dd].lo) as usize
                    });
                    Some((
                        *level,
                        symbi_sim::tracers::cell_container_id(
                            symbi_sim::tracers::cell_address(cell, layout.global_cells),
                            layout.level,
                        ),
                    ))
                },
            )
        };
        for level in &mut self.levels {
            if let Some(tracers) = level.state.continuous_tracers.as_mut() {
                tracers.order = metadata.0;
                tracers.weight = metadata.1;
                tracers.run_seed = metadata.2;
                tracers.next_id = metadata.3;
                tracers.injection_remainder = metadata.4;
            }
        }
        let mut moved = Vec::new();
        for (source_level, level) in self.levels.iter_mut().enumerate() {
            let Some(tracers) = level.state.continuous_tracers.as_mut() else {
                continue;
            };
            let mut ii = 0;
            while ii < tracers.len {
                // safety: the host migration pass iterates the common initialized prefix of the
                // tracer flag arrays after the last device use.
                let inactive = unsafe {
                    *tracers.escaped.as_ptr::<u8>().add(ii) != 0
                        || *tracers.crossed_sink.as_ptr::<u8>().add(ii) != 0
                };
                if inactive {
                    ii += 1;
                    continue;
                }
                let position: [f64; NDIM] =
                    // safety: the migration pass owns the host positions and updates only this
                    // particle within the active prefix.
                    unsafe { std::array::from_fn(|dd| *tracers.x[dd].as_ptr::<f64>().add(ii)) };
                let Some((target_level, owner)) = locate(position) else {
                    ii += 1;
                    continue;
                };
                if target_level == source_level {
                    // safety: the host migration pass owns the owner array. the selected index
                    // belongs to its initialized prefix of ContainerId entries.
                    unsafe {
                        *tracers
                            .owner
                            .as_mut_ptr::<symbi_sim::mass_transport::ContainerId>()
                            .add(ii) = owner;
                    }
                    ii += 1;
                } else {
                    let mut record = tracers.swap_remove_host(ii)?;
                    record.owner = owner;
                    moved.push((target_level, record));
                }
            }
        }
        let count = moved.len();
        for (target_level, record) in moved {
            if self.levels[target_level].state.continuous_tracers.is_none() {
                let mut tracers = symbi_sim::tracers::ContinuousTracerSet::allocate(0, metadata.0)?;
                tracers.weight = metadata.1;
                tracers.run_seed = metadata.2;
                tracers.next_id = metadata.3;
                tracers.injection_remainder = metadata.4;
                self.levels[target_level].state.continuous_tracers = Some(tracers);
            }
            self.levels[target_level]
                .state
                .continuous_tracers
                .as_mut()
                .expect("continuous tracer destination was initialized")
                .push_host(record)?;
        }
        Ok(count)
    }

    pub(crate) fn tracer_cell(
        &self,
        owner: symbi_sim::mass_transport::ContainerId,
    ) -> Option<(usize, [isize; NDIM])> {
        let (level, mut linear) = symbi_sim::tracers::cell_container_address(owner)?;
        let level = level as usize;
        let scale = 1usize.checked_shl(level as u32)?;
        let global_cells: [usize; NDIM] =
            std::array::from_fn(|aa| self.tracer_root_global_cells[aa] * scale);
        let global_coord: [isize; NDIM] = std::array::from_fn(|aa| {
            let index = linear % global_cells[aa];
            linear /= global_cells[aa];
            index as isize
        });
        let coord = std::array::from_fn(|aa| {
            global_coord[aa] - (self.tracer_root_offset[aa] * scale) as isize
        });
        self.levels
            .get(level)?
            .state
            .geom
            .interior
            .contains(coord)
            .then_some((level, coord))
    }

    pub(crate) fn tracer_layout(&self, level: usize) -> symbi_sim::tracers::TransportLayout<NDIM> {
        let scale = 1usize << level;
        let interior = &self.levels[level].state.geom.interior;
        symbi_sim::tracers::TransportLayout {
            global_cells: std::array::from_fn(|aa| self.tracer_root_global_cells[aa] * scale),
            tile_offset: std::array::from_fn(|aa| {
                self.tracer_root_offset[aa] * scale + interior.spaces[aa].lo as usize
            }),
            wraps: self.root_wraps,
            level: level as u8,
        }
    }

    pub fn set_root_layout(
        &mut self,
        global_cells: [usize; NDIM],
        tile_offset: [usize; NDIM],
        wraps: [bool; NDIM],
    ) {
        self.tracer_root_global_cells = global_cells;
        self.tracer_root_offset = tile_offset;
        self.root_wraps = wraps;
        let parent_cells: [usize; NDIM] =
            std::array::from_fn(|aa| self.levels[0].state.geom.interior.spaces[aa].size());
        self.tracer_interfaces = (0..self.levels.len().saturating_sub(1))
            .map(|ll| {
                interface_faces_with_layout(
                    self.levels[ll].coverage.as_ref().unwrap(),
                    parent_cells,
                    tile_offset,
                    global_cells,
                    ll as u8,
                )
            })
            .collect();
    }

    pub(super) fn tracer_owner_is_active(
        &self,
        owner: symbi_sim::mass_transport::ContainerId,
    ) -> bool {
        self.tracer_cell(owner).is_some_and(|(level, coord)| {
            self.levels[level]
                .state
                .composite_ownership
                .owns_leaf(coord)
        })
    }

    pub(super) fn sync_tracer_spawn_state(&mut self, source_level: usize) {
        let Some(source) = self.levels[source_level].state.tracers.as_ref() else {
            return;
        };
        let next_id = source.next_id;
        let injection_remainder = source.injection_remainder;
        for level in &mut self.levels {
            if let Some(tracers) = level.state.tracers.as_mut() {
                tracers.next_id = next_id;
                tracers.injection_remainder = injection_remainder;
            }
        }
    }

    fn tracer_cell_mass(&self, owner: symbi_sim::mass_transport::ContainerId) -> Option<f64> {
        let (level, coord) = self.tracer_cell(owner)?;
        let state = &self.levels[level].state;
        let geometry = state.geom.block_geometry_at::<Sc, _>(state.physics.metric);
        Some(state.fields.cons.den.view().at(coord).to_f64() * geometry.volume(coord).to_f64())
    }

    pub(super) fn apply_interface_event(
        &mut self,
        transfers: &[InterfaceTransfer],
        epoch: u64,
    ) -> Result<(), String> {
        use std::collections::BTreeMap;
        use symbi_sim::mass_transport::{SamplingKey, sample_systematic};

        if transfers.is_empty() {
            return Ok(());
        }
        let mut post_mass = BTreeMap::new();
        for transfer in transfers {
            for owner in [transfer.source, transfer.destination] {
                if let std::collections::btree_map::Entry::Vacant(entry) = post_mass.entry(owner) {
                    let mass = self.tracer_cell_mass(owner).ok_or_else(|| {
                        format!("interface receipt names inactive cell {}", owner.0)
                    })?;
                    entry.insert(mass);
                }
            }
        }
        let kernels = interface_transport_kernels(transfers, &post_mass)?;
        let run_seed = self
            .levels
            .iter()
            .find_map(|level| level.state.tracers.as_ref().map(|tracers| tracers.run_seed))
            .unwrap_or(0);
        let key = SamplingKey { run_seed, epoch };
        let mut assignments = BTreeMap::new();
        for kernel in kernels {
            let ids: Vec<u64> = self
                .levels
                .iter()
                .filter_map(|level| level.state.tracers.as_ref())
                .flat_map(|tracers| {
                    tracers
                        .id
                        .iter()
                        .zip(&tracers.owner)
                        .filter_map(|(&id, &owner)| (owner == kernel.source()).then_some(id))
                })
                .collect();
            assignments.extend(sample_systematic(&kernel, &ids, key));
        }
        for level in &mut self.levels {
            if let Some(tracers) = level.state.tracers.as_mut() {
                for (ii, id) in tracers.id.iter().enumerate() {
                    if let Some(&destination) = assignments.get(id) {
                        tracers.owner[ii] = destination;
                        tracers.step_owner[ii] = destination;
                    }
                }
            }
        }

        let mut migrating = Vec::new();
        for (level_index, level) in self.levels.iter_mut().enumerate() {
            let Some(tracers) = level.state.tracers.as_mut() else {
                continue;
            };
            let mut ii = 0usize;
            while ii < tracers.len() {
                let destination_level =
                    symbi_sim::tracers::cell_container_address(tracers.owner[ii])
                        .map(|address| address.0 as usize)
                        .unwrap_or(level_index);
                if destination_level == level_index {
                    ii += 1;
                    continue;
                }
                tracers.x.swap_remove(ii);
                migrating.push((
                    destination_level,
                    tracers.id.swap_remove(ii),
                    tracers.cohort.swap_remove(ii),
                    tracers.flags.swap_remove(ii),
                    tracers.owner.swap_remove(ii),
                    tracers.step_owner.swap_remove(ii),
                    tracers.step_flags.swap_remove(ii),
                ));
            }
        }
        for (destination_level, id, cohort, flags, owner, step_owner, step_flags) in migrating {
            let (_, coord) = self
                .tracer_cell(owner)
                .ok_or_else(|| format!("interface destination {} is not active", owner.0))?;
            let state = &self.levels[destination_level].state;
            let x = state.geom.centroid(coord);
            let tracers = self.levels[destination_level]
                .state
                .tracers
                .as_mut()
                .expect("every refined level carries a tracer set");
            tracers.x.push(x);
            tracers.id.push(id);
            tracers.cohort.push(cohort);
            tracers.flags.push(flags);
            tracers.owner.push(owner);
            tracers.step_owner.push(step_owner);
            tracers.step_flags.push(step_flags);
        }
        Ok(())
    }
}
