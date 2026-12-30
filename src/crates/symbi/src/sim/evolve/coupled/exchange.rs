// =============================================================================
// exchange.rs
//
// collective decisions and directed stencil reads. paired workers
// agree on mesh order at bind time and transfer only the values.
//
// usage:
//   let clean = team.all(local_clean)?;
// =============================================================================
use super::packets::{Lane, Packets};
use super::{panels::Trace, refusal, routes::Route, tiles::Layout};
use std::collections::HashMap;
use std::time::Duration;
use symbi_fabric::{Fabric, FabricError, Link, OpKind, WorkerId};
use symbi_xpu::Result;

pub(super) struct Network<'a, L: Link> {
    pub fabric: &'a mut Fabric<L>,
    pub timeout: Duration,
    pub failed: bool,
}

pub(super) trait Exchange {
    fn failed(&self) -> bool;
    fn abort(&mut self, detail: &str) -> symbi_xpu::XpuError;
    fn exchange(&mut self, packets: &mut [(WorkerId, Vec<u64>)]) -> Result<()>;
    fn assemble(&mut self, len: u64, words: &[(u64, u64)]) -> Result<Vec<u64>>;
    fn reduce(&mut self, op: OpKind, value: u64) -> Result<u64>;
}

impl<L: Link> Network<'_, L> {
    fn checked<T>(&mut self, value: std::result::Result<T, FabricError>) -> Result<T> {
        value.map_err(|err| self.abort(&format!("worker exchange failed: {err}")))
    }
}
impl<L: Link> Exchange for Network<'_, L> {
    fn exchange(&mut self, packets: &mut [(WorkerId, Vec<u64>)]) -> Result<()> {
        let result = self.fabric.exchange_words(packets, self.timeout);
        self.checked(result)
    }
    fn abort(&mut self, detail: &str) -> symbi_xpu::XpuError {
        self.failed = true;
        self.fabric.abort(detail);
        refusal(detail)
    }
    fn failed(&self) -> bool {
        self.failed
    }
    fn assemble(&mut self, len: u64, words: &[(u64, u64)]) -> Result<Vec<u64>> {
        if self.failed {
            return Err(refusal("worker exchange ended"));
        }
        let data = self.fabric.assemble_windowed(len, words, self.timeout);
        self.checked(data)
    }
    fn reduce(&mut self, op: OpKind, value: u64) -> Result<u64> {
        let value = self.fabric.collective(op, value, self.timeout);
        self.checked(value)
    }
}

pub(super) enum Team<'a> {
    Local,
    Workers(&'a mut dyn Exchange),
}

impl Team<'_> {
    pub fn failed(&self) -> bool {
        matches!(self,Self::Workers(net) if net.failed())
    }
    pub fn distributed(&self) -> bool {
        matches!(self, Self::Workers(_))
    }
    pub fn all(&mut self, ok: bool) -> Result<bool> {
        match self {
            Self::Local => Ok(ok),
            Self::Workers(net) => Ok(net.reduce(OpKind::Any, u64::from(!ok))? == 0),
        }
    }

    pub fn rows<const N: usize>(
        &mut self,
        len: usize,
        route: &Route,
        read: impl Fn(usize) -> Option<[f64; N]>,
    ) -> Result<Vec<(usize, [f64; N])>> {
        let Self::Workers(net) = self else {
            return Ok((0..len)
                .map(|ii| (ii, read(ii).expect("resident site")))
                .collect());
        };
        let mut rows = Vec::with_capacity(route.local.len());
        for &ii in &route.local {
            rows.push((
                ii,
                read(ii).ok_or_else(|| net.abort("missing local stencil donor"))?,
            ));
        }
        let mut packets: Vec<_> = route
            .peers
            .iter()
            .map(|(&peer, link)| {
                let mut words = Vec::with_capacity(link.send.len() * N);
                for &ii in &link.send {
                    let pos = rows.binary_search_by_key(&ii, |row| row.0).unwrap();
                    words.extend(rows[pos].1.map(f64::to_bits));
                }
                (peer, words)
            })
            .collect();
        net.exchange(&mut packets)?;
        for (peer, words) in packets {
            let ids = &route.peers[&peer].receive;
            if words.len() != ids.len() * N {
                return Err(net.abort("invalid stencil packet length"));
            }
            rows.extend(
                ids.iter()
                    .zip(words.chunks_exact(N))
                    .map(|(&ii, r)| (ii, std::array::from_fn(|kk| f64::from_bits(r[kk])))),
            );
        }
        Ok(rows)
    }
}

pub(super) enum Traces<const N: usize> {
    Resident(Vec<Option<Trace<N>>>),
    Sharded(HashMap<usize, Trace<N>>),
}
impl<const N: usize> Traces<N> {
    pub fn at(&self, ii: usize) -> &Trace<N> {
        match self {
            Self::Resident(rows) => rows[ii].as_ref().unwrap(),
            Self::Sharded(rows) => rows
                .get(&ii)
                .unwrap_or_else(|| panic!("missing {N}-component trace at {ii}")),
        }
    }
    pub fn take(&mut self, ii: usize) -> Option<Trace<N>> {
        match self {
            Self::Resident(rows) => rows[ii].take(),
            Self::Sharded(rows) => rows.remove(&ii),
        }
    }
}

// a face solve belongs to its high-side cell. after the face exchange,
// each corner reads four completed histories, including remote knots.
pub(super) enum Solves<'a, Mem: symbi_xpu::MemorySpace = symbi_xpu::HostMemory> {
    Resident(&'a Packets<Mem>),
    Sharded(&'a Layout, &'a mut dyn Exchange, &'a Packets<Mem>),
}
impl<'a, Mem: symbi_xpu::MemorySpace> Solves<'a, Mem> {
    pub fn on(map: &'a Layout, team: &'a mut Team, packets: &'a Packets<Mem>) -> Self {
        match team {
            Team::Local => Self::Resident(packets),
            Team::Workers(net) => Self::Sharded(map, *net, packets),
        }
    }
    pub fn integrate<const N: usize>(
        &mut self,
        len: usize,
        route: impl Fn(&super::routes::Routes) -> &Route,
        solve: impl Fn(&mut Lane<'_, Mem>, &[usize]) -> Option<Vec<Option<Trace<N>>>> + Sync,
    ) -> Result<Option<Traces<N>>> {
        let (map, net, packets) = match self {
            Self::Resident(packets) => {
                return Ok(packets.integrate(len, |ii| ii, solve).map(Traces::Resident));
            }
            Self::Sharded(map, net, packets) => (map, net, packets),
        };
        let plan = route(&map.routes);
        let local: Vec<_> = plan.local.iter().copied().collect();
        let computed = packets.integrate(local.len(), |ii| local[ii], solve);
        if !Team::Workers(*net).all(computed.is_some())? {
            return Ok(None);
        }
        let mut rows: HashMap<_, _> = local
            .into_iter()
            .zip(computed.unwrap())
            .filter_map(|(ii, tr)| tr.map(|t| (ii, t)))
            .collect();
        let mut packets: Vec<_> = plan
            .peers
            .iter()
            .map(|(&peer, link)| {
                let mut words = Vec::new();
                for ii in &link.send {
                    let trace = &rows[ii];
                    words.push(trace.word_count() as u64);
                    words.extend(trace.words());
                }
                (peer, words)
            })
            .collect();
        net.exchange(&mut packets)?;
        for (peer, words) in packets {
            let mut rest = words.as_slice();
            let mut bad = || net.abort("invalid peer trace payload");
            for &ii in &plan.peers[&peer].receive {
                let (&n, data) = rest.split_first().ok_or_else(&mut bad)?;
                let (trace, tail) = data
                    .split_at_checked(usize::try_from(n).map_err(|_| bad())?)
                    .ok_or_else(&mut bad)?;
                rows.insert(ii, Trace::from_words(trace).ok_or_else(&mut bad)?);
                rest = tail;
            }
            if !rest.is_empty() {
                return Err(bad());
            }
        }
        Ok(Some(Traces::Sharded(rows)))
    }
}
