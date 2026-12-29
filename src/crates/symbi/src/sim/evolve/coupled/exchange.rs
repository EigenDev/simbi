// =============================================================================
// exchange.rs
//
// collective decisions and uniquely owned rows of level data. assembly
// carries the original bits in mesh order across the fabric's bounded frames.
//
// usage:
//   let clean = team.all(local_clean)?;
// =============================================================================
use super::{panels::Trace, refusal, tiles::Layout};
use rayon::prelude::*;
use std::time::Duration;
use symbi_fabric::{Fabric, FabricError, Link, OpKind};
use symbi_xpu::Result;

pub(super) struct Network<'a, L: Link> {
    pub fabric: &'a mut Fabric<L>,
    pub timeout: Duration,
    pub failed: bool,
}

pub(super) trait Exchange {
    fn failed(&self) -> bool;
    fn assemble(&mut self, len: u64, words: &[(u64, u64)]) -> Result<Vec<u64>>;
    fn reduce(&mut self, op: OpKind, value: u64) -> Result<u64>;
}

impl<L: Link> Network<'_, L> {
    fn checked<T>(&mut self, value: std::result::Result<T, FabricError>) -> Result<T> {
        value.map_err(|err| {
            self.failed = true;
            let detail = format!("worker exchange failed: {err}");
            self.fabric.abort(&detail);
            refusal(&detail)
        })
    }
}
impl<L: Link> Exchange for Network<'_, L> {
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

    // the level map establishes exactly one donor for every row, including
    // an exterior face located at the high end of a refined patch.
    pub fn rows<const N: usize>(
        &mut self,
        len: usize,
        read: impl Fn(usize) -> Option<[f64; N]>,
    ) -> Result<Vec<[f64; N]>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let Self::Workers(net) = self else {
            return Ok((0..len)
                .map(|ii| read(ii).expect("resident site"))
                .collect());
        };
        let mut entries = Vec::new();
        for ii in 0..len {
            if let Some(row) = read(ii) {
                entries.extend(
                    row.into_iter()
                        .enumerate()
                        .map(|(kk, x)| ((N * ii + kk) as u64, x.to_bits())),
                );
            }
        }
        let words = net.assemble((N * len) as u64, &entries)?;
        Ok(words
            .chunks_exact(N)
            .map(|r| std::array::from_fn(|kk| f64::from_bits(r[kk])))
            .collect())
    }
}

// a face solve belongs to its high-side cell. after the face exchange,
// each corner reads four completed histories, including remote knots.
pub(super) enum Solves<'a> {
    Resident,
    Sharded(&'a Layout, &'a mut dyn Exchange),
}
impl<'a> Solves<'a> {
    pub fn on(map: &'a Layout, team: &'a mut Team) -> Self {
        match team {
            Team::Local => Self::Resident,
            Team::Workers(net) => Self::Sharded(map, *net),
        }
    }
    pub fn integrate<const N: usize>(
        &mut self,
        len: usize,
        solve: impl Fn(usize) -> Option<Option<Trace<N>>> + Sync,
    ) -> Result<Option<Vec<Option<Trace<N>>>>> {
        let Self::Sharded(map, net) = self else {
            return Ok((0..len).into_par_iter().map(&solve).collect());
        };
        let map = *map;
        let local: Option<Vec<_>> = (0..len)
            .into_par_iter()
            .map(|ii| if map.owns(ii) { solve(ii) } else { Some(None) })
            .collect();
        if !Team::Workers(*net).all(local.is_some())? {
            return Ok(None);
        }
        let mut rows = local.unwrap();
        let counts: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(ii, row)| {
                map.owns(ii)
                    .then(|| (ii as u64, row.as_ref().map_or(0, Trace::word_count) as u64))
            })
            .collect();
        let sizes = net.assemble(len as u64, &counts)?;
        let mut entries = Vec::new();
        let mut total = 0;
        for (row, &size) in rows.iter().zip(&sizes) {
            if let Some(trace) = row {
                entries.extend(
                    trace
                        .words()
                        .enumerate()
                        .map(|(kk, w)| (total + kk as u64, w)),
                );
            }
            total = total
                .checked_add(size)
                .filter(|_| size != symbi_fabric::ABSENT)
                .ok_or_else(|| refusal("missing or oversized worker trace"))?;
        }
        let words = net.assemble(total, &entries)?;
        let mut offset = 0;
        for (row, size) in rows.iter_mut().zip(sizes) {
            let end = offset + size as usize;
            if size > 0 && row.is_none() {
                *row = Some(
                    Trace::from_words(&words[offset..end])
                        .ok_or_else(|| refusal("invalid worker trace"))?,
                );
            }
            offset = end;
        }
        Ok(Some(rows))
    }
}
