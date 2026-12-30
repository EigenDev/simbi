// =============================================================================
// routes.rs
//
// derive the directed reads of each level from its reconstruction stencil,
// the incidence of faces and edges, and ratio-two interface geometry.
// a shared site has one producer even across disjoint tiles of one rank.
//
// usage:
//   routes::bind(&mut layouts);
// =============================================================================
use super::tiles::Layout;
use std::collections::{BTreeMap, BTreeSet};
use symbi_algebra::Domain;
use symbi_fabric::WorkerId;

#[derive(Default)]
pub(super) struct Peer {
    pub send: BTreeSet<usize>,
    pub receive: BTreeSet<usize>,
}

#[derive(Default)]
pub(super) struct Route {
    pub peers: BTreeMap<WorkerId, Peer>,
    pub local: BTreeSet<usize>,
}

impl Route {
    pub fn request(&mut self, me: WorkerId, from: WorkerId, to: WorkerId, ii: usize) {
        if me == from {
            self.local.insert(ii);
            if to != me {
                self.peers.entry(to).or_default().send.insert(ii);
            }
        } else if me == to {
            self.peers.entry(from).or_default().receive.insert(ii);
        }
    }
}

#[derive(Default)]
pub(super) struct Routes {
    pub samples: Route,
    pub halo: Route,
    pub faces: Route,
    pub edges: Route,
    pub induction: Route,
    pub corners: BTreeSet<usize>,
    pub restrictions: Vec<Domain<2>>,
    pub rim: [BTreeSet<[isize; 2]>; 2],
}

impl Layout {
    fn source(&self, ii: usize) -> WorkerId {
        self.rank(self.mesh.cell(ii))
    }

    pub fn direct<const N: usize>(
        &self,
        len: usize,
        pair: impl Fn(usize) -> (WorkerId, [WorkerId; N]),
    ) -> Route {
        let mut route = Route::default();
        if let Some(me) = self.worker {
            for ii in 0..len {
                let (from, recipients) = pair(ii);
                for to in recipients {
                    route.request(me, from, to, ii);
                }
            }
        }
        route
    }

    fn edge(&self, plan: &mut Routes, ii: usize, to: WorkerId) {
        plan.edges
            .request(self.worker.unwrap(), self.source(ii), to, ii);
    }

    fn face(&self, plan: &mut Routes, id: usize, to: WorkerId) {
        plan.faces
            .request(self.worker.unwrap(), self.source(id), to, id);
        let ii = id % self.mesh.size;
        self.edge(plan, ii, to);
        self.edge(plan, self.mesh.above(ii, 1 - id / self.mesh.size), to);
    }

    // a cell residual reads the complete flux and curl on both sides.
    // at a refinement boundary the child supplies both subfaces and
    // their corner work for that same reader.
    fn residual(
        &self,
        plan: &mut Routes,
        finer: &mut Option<(&Layout, &mut Routes)>,
        ii: usize,
        to: WorkerId,
    ) {
        let m = self.mesh;
        if !m.interior(ii) {
            return;
        }
        for dd in 0..2 {
            for jj in [ii, m.above(ii, dd)] {
                self.face(plan, jj + dd * m.size, to);
                if let Some((child, routes)) = finer {
                    let c = m.cell(jj);
                    if let Some(ids) = child.mesh.children(c, dd) {
                        if self.worker == Some(to) {
                            routes.rim[dd].insert(c);
                        }
                        for id in ids {
                            child.face(routes, id, to);
                        }
                    }
                    for kk in [jj, m.above(jj, 1 - dd)] {
                        if let Some(edge) = child.mesh.coincident(m.cell(kk)) {
                            child.edge(routes, edge, to);
                        }
                    }
                }
            }
        }
    }

    fn histories(&self, plan: &mut Routes, mut finer: Option<(&Layout, &mut Routes)>) {
        let m = self.mesh;
        let me = self.worker.unwrap();
        // a face reads up to two adjacent residuals along its normal.
        // each residual reaches one more face and the bounding corners.
        let outer = self.cells.extend(0, -2, 2).extend(1, -2, 2);
        for (rank, domain) in &self.regions {
            if *rank != me {
                continue;
            }
            let reach = domain.extend(0, -3, 3).extend(1, -3, 3);
            let reach = if self.level == 0 {
                reach
            } else {
                reach.intersect(&outer)
            };
            for c in reach.iter() {
                let ii = m.index(c);
                let to = self.source(ii);
                if m.interior(ii) {
                    self.residual(plan, &mut finer, ii, to);
                    for dd in 0..2 {
                        for jj in [ii, m.above(ii, dd)] {
                            plan.induction
                                .request(me, self.source(jj), to, jj + dd * m.size);
                            if to == me {
                                plan.corners.extend([jj, m.above(jj, 1 - dd)]);
                            }
                        }
                    }
                }
                if m.corner(ii) {
                    for face in m.at_edge(ii) {
                        plan.faces.request(me, self.source(face), to, face);
                    }
                    if let Some((child, routes)) = &mut finer {
                        if let Some(edge) = child.mesh.coincident(m.cell(ii)) {
                            child.edge(routes, edge, to);
                        }
                    }
                }
                for dd in 0..2 {
                    if m.face(ii + dd * m.size, true) {
                        for jump in [-2, -1, 0, 1] {
                            let jj = m.neighbor(ii, dd, jump);
                            if self.source(jj) != to {
                                self.residual(plan, &mut finer, jj, to);
                            }
                        }
                    }
                }
            }
        }
    }

    fn samples(&self, plan: &mut Routes, mut coarse: Option<(&Layout, &mut Routes)>) {
        let me = self.worker.unwrap();
        let m = self.mesh;
        for (rank, domain) in &self.regions {
            if *rank == me && self.level > 0 {
                let mut box_ = domain.spaces.clone();
                for axis in &mut box_ {
                    axis.lo /= 2;
                    axis.hi /= 2;
                }
                plan.restrictions.push(Domain::new(box_));
            }
            if *rank == me {
                plan.samples.local.extend(domain.iter().map(|c| m.index(c)));
            }
            let padded = domain.extend(0, -2, 2).extend(1, -2, 2);
            for strip in padded.guillotine_difference(domain) {
                for c in strip.iter() {
                    let ii = m.index(c);
                    let from = self.source(ii);
                    plan.samples.request(me, from, *rank, ii);
                    if m.interior(ii) || (0..2).any(|dd| m.face(ii + dd * m.size, false)) {
                        plan.halo.request(me, from, *rank, ii);
                    }
                    if !m.interior(ii) {
                        let (parent, routes) = coarse.as_mut().unwrap();
                        let [x, y] = c.map(|v| v.div_euclid(2));
                        for xx in x - 2..=x + 2 {
                            for yy in y - 2..=y + 2 {
                                let jj = parent.mesh.index([xx, yy]);
                                let donor = parent.source(jj);
                                routes.samples.request(me, donor, *rank, jj);
                                routes.halo.request(me, donor, *rank, jj);
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn bind(layouts: &mut [Layout]) {
    if layouts[0].worker.is_none() {
        return;
    }
    let mut plans: Vec<_> = layouts.iter().map(|_| Routes::default()).collect();
    for (ll, map) in layouts.iter().enumerate() {
        let (parents, current) = plans.split_at_mut(ll);
        let (here, children) = current.split_first_mut().unwrap();
        map.samples(here, layouts[..ll].last().zip(parents.last_mut()));
        map.histories(here, layouts.get(ll + 1).zip(children.first_mut()));
    }
    for (map, routes) in layouts.iter_mut().zip(plans) {
        map.routes = routes;
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Workspace, storage::Sites};
    use super::*;
    use symbi_algebra::Space;

    fn slab(lo: isize, hi: isize) -> Domain<2> {
        Domain::new([
            Space { name: "i", lo, hi },
            Space {
                name: "j",
                lo: 0,
                hi: 16,
            },
        ])
    }

    fn periodic(workers: u32, me: WorkerId) -> Layout {
        let regions = (0..workers)
            .map(|rr| {
                let lo = 16 * rr as isize;
                (
                    (WorkerId(rr) == me).then_some(0),
                    WorkerId(rr),
                    slab(lo, lo + 16),
                )
            })
            .collect::<Vec<_>>();
        Layout::regions(0, 1., vec![[16 * me.0 as isize, 0]], &regions, Some(me)).unwrap()
    }

    #[test]
    fn adding_distant_slabs_leaves_the_predictor_footprint_fixed() {
        for size in [4, 8, 16] {
            let mut layouts = [periodic(size, WorkerId(0))];
            bind(&mut layouts);
            let map = &layouts[0];
            let plan = &map.routes;
            let workspace = Workspace::<symbi_xpu::HostMemory, f64>::on(map).unwrap();
            let sites = 20 * 16;
            assert_eq!(Sites::on(map).count(), sites);
            assert_eq!(workspace.start.keys().count(), sites);
            assert_eq!(workspace.faces.keys().count(), 2 * sites);
            assert_eq!(workspace.nodes[0].keys().count(), sites);
            assert_eq!(workspace.edges.keys().count(), sites);
            for ii in 0..map.mesh.size {
                let x = map.mesh.cell(ii)[0];
                assert_eq!(
                    workspace.start.contains(ii),
                    x < 18 || x >= 16 * size as isize - 2
                );
            }
            for route in [
                &plan.halo,
                &plan.samples,
                &plan.faces,
                &plan.edges,
                &plan.induction,
            ] {
                assert_eq!(
                    route.peers.keys().copied().collect::<Vec<_>>(),
                    vec![WorkerId(1), WorkerId(size - 1)]
                );
            }
            let inbound = |r: &Route| r.peers.values().map(|p| p.receive.len()).sum::<usize>();
            // residuals reach two cells to the left and one to the right.
            // normal faces and the bounding edges include one more column.
            assert_eq!(plan.faces.local.len(), 2 * 16 * 16);
            assert_eq!(plan.edges.local.len(), 16 * 16);
            assert_eq!(inbound(&plan.faces), 7 * 16);
            assert_eq!(inbound(&plan.edges), 4 * 16);
            let buf = super::super::buffer::Buffer::<f64>::new(layouts.into_iter().next().unwrap(), None)
                .unwrap();
            let cells = buf.scratch_cells();
            assert!(
                cells <= 22 * 22,
                "{size} workers allocate {cells} scratch cells each"
            );
        }
    }

    #[test]
    fn only_the_adjacent_coarse_owner_imports_fine_seam_histories() {
        for rr in 0..3 {
            let me = WorkerId(rr);
            let root = periodic(5, me);
            let mut band = slab(64, 80);
            band.spaces[1].lo = 8;
            band.spaces[1].hi = 24;
            let fine = Layout::regions(
                1,
                0.5,
                vec![[64, 8]],
                &[((rr == 2).then_some(0), WorkerId(2), band)],
                Some(me),
            )
            .unwrap();
            let mut levels = [root, fine];
            bind(&mut levels);
            let seam = super::super::interface::Interface::new(
                &Domain::new([
                    Space {
                        name: "i",
                        lo: 32,
                        hi: 40,
                    },
                    Space {
                        name: "j",
                        lo: 4,
                        hi: 12,
                    },
                ]),
                &levels[0],
            );
            if rr == 0 {
                assert!(seam.footprint.is_empty() && seam.corners.is_empty());
                assert!(seam.normal.iter().all(Vec::is_empty));
            } else {
                assert!(!seam.footprint.is_empty() && !seam.corners.is_empty());
            }
            let fine = &levels[1];
            let plan = &fine.routes;
            if rr < 2 {
                assert_eq!(Sites::on(fine).count(), 0);
                assert!(plan.faces.local.is_empty() && plan.edges.local.is_empty());
            }
            if rr == 0 {
                assert!(plan.edges.peers.is_empty() && plan.faces.peers.is_empty());
            } else if rr == 1 {
                let faces = &plan.faces.peers[&WorkerId(2)].receive;
                assert!(faces.len() >= 16);
                assert!(faces.iter().all(|&ii| {
                    let c = fine.mesh.cell(ii);
                    fine.mesh
                        .children(c.map(|x| x / 2), ii / fine.mesh.size)
                        .is_some()
                }));
                assert_eq!(plan.rim[0].len(), 8);
                assert!(plan.rim[0].iter().all(|c| c[0] == 32));
                assert!(plan.edges.peers[&WorkerId(2)].receive.len() >= 17);
            } else {
                assert_eq!(
                    plan.faces.peers[&WorkerId(1)]
                        .send
                        .iter()
                        .filter(|&&id| id < fine.mesh.size)
                        .count(),
                    16
                );
            }
            let buf = super::super::buffer::Buffer::<f64>::new(levels.into_iter().last().unwrap(), None)
                .unwrap();
            assert_eq!(buf.scratch_cells(), if rr == 2 { 22 * 22 } else { 0 });
        }
    }
}
