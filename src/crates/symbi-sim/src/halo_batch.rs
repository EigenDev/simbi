// =============================================================================
// halo_batch.rs
//
// a host halo transport that moves one payload per directed neighbor between two completion
// points of an exchange, where the strip transports move one payload per strip.
// - `copy_region` packs the strip: its source cells are read at once, in the region's
//   iteration order, onto the end of the payload of its (source device, destination device)
//   lane, and the flat offsets of its destination cells are recorded beside them. the lane
//   takes a handle of the destination field, so the allocation the strip lands in lives until
//   the scatter whatever the caller drops in between
// - `move_payloads` moves each lane's payload, whole, into the lane's receive buffer
// - `scatter` writes one destination's received payloads into their fields, strip after strip
//   in the order they were packed
// - `complete` is the two in turn, every destination in ascending order
// an exchange completes after each axis, so a lane carries every field's strip of one leg
// direction: five primitive fields cross a cut as one payload. each lane owns its packed and
// received buffers, so a destination whose scatter runs after other lanes moved and scattered
// reads the payload it was sent.
//
// the transport reads and writes host-dereferenceable storage that no device queue holds. it
// carries the element its fields hold, `f64` or `f32`: a lane's payload is a vector of that
// element and its byte counts follow the element's width.
//
// usage:
//  let transport = BatchedCopy::default();
//  exchange_grid(&tiles, &schedule, &devices, &transport);
// =============================================================================

use crate::decomp::{HaloTransport, LocalCopy};
use std::cell::RefCell;
use std::collections::BTreeMap;
use symbi_algebra::Domain;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;

/// one packed strip's destination: a handle of the field, which keeps the allocation `base`
/// points into alive until the strip has landed, and where the strip's offsets sit in the lane
struct Landing<Sc> {
    _owner: Box<dyn std::any::Any>,
    base: *mut Sc,
    first: usize,
    cells: usize,
}

/// the queue of one directed neighbor pair
struct Lane<Sc> {
    /// the packed cells of every strip since the last scatter, strip after strip
    packed: Vec<Sc>,
    /// the flat offset of each packed cell in its destination field
    offsets: Vec<u32>,
    landings: Vec<Landing<Sc>>,
    /// the payload as the destination holds it, from the move until the scatter
    received: Vec<Sc>,
    moved: bool,
}

impl<Sc> Default for Lane<Sc> {
    fn default() -> Self {
        Lane { packed: Vec::new(), offsets: Vec::new(), landings: Vec::new(), received: Vec::new(), moved: false }
    }
}

impl<Sc> Lane<Sc> {
    /// the bytes of payload and offsets the lane holds: each cell packed, received and addressed
    fn live_bytes(&self) -> usize {
        std::mem::size_of::<Sc>() * (self.packed.len() + self.received.len()) + 4 * self.offsets.len()
    }

    /// the bytes the lane's buffers have allocated, which they keep across scatters, with the
    /// landing records
    fn allocated_bytes(&self) -> usize {
        std::mem::size_of::<Sc>() * (self.packed.capacity() + self.received.capacity())
            + 4 * self.offsets.capacity()
            + std::mem::size_of::<Landing<Sc>>() * self.landings.capacity()
    }
}

/// one payload per directed neighbor per completion, of fields holding `Sc`; see the file header
pub struct BatchedCopy<Sc = f64> {
    lanes: RefCell<BTreeMap<(i32, i32), Lane<Sc>>>,
}

impl<Sc> Default for BatchedCopy<Sc> {
    fn default() -> Self {
        BatchedCopy { lanes: RefCell::new(BTreeMap::new()) }
    }
}

impl<Sc: Scalar + 'static> BatchedCopy<Sc> {
    /// move every packed payload into its lane's receive buffer: one transfer per directed
    /// neighbor holding strips
    pub fn move_payloads(&self) {
        let mut lanes = self.lanes.borrow_mut();
        for (&(src, dst), lane) in lanes.iter_mut().filter(|(_, lane)| !lane.moved && !lane.packed.is_empty()) {
            lane.received.clear();
            lane.received.extend_from_slice(&lane.packed);
            lane.moved = true;
            crate::driver::tally_halo_transfer(src, dst, std::mem::size_of::<Sc>() * lane.received.len());
        }
        crate::driver::note_halo_scratch(lanes.values().map(|lane| lane.live_bytes()).sum(), lanes.values().map(|lane| lane.allocated_bytes()).sum());
    }

    /// the destination devices holding a moved payload, ascending
    pub fn awaiting_scatter(&self) -> Vec<i32> {
        let lanes = self.lanes.borrow();
        let mut devices: Vec<i32> = lanes.iter().filter(|(_, lane)| lane.moved).map(|(&(_, dst), _)| dst).collect();
        devices.sort_unstable();
        devices.dedup();
        devices
    }

    /// the payloads destination `dst` holds, each value widened to `f64` and given as its bits,
    /// lane after lane by source device
    pub fn received_bits(&self, dst: i32) -> Vec<u64> {
        let lanes = self.lanes.borrow();
        lanes.iter().filter(|(key, lane)| key.1 == dst && lane.moved).flat_map(|(_, lane)| lane.received.iter().map(|v| v.to_f64().to_bits())).collect()
    }

    /// write the payloads destination `dst` holds into their fields and empty its lanes
    pub fn scatter(&self, dst: i32) {
        let mut lanes = self.lanes.borrow_mut();
        for lane in lanes.iter_mut().filter(|(key, lane)| key.1 == dst && lane.moved).map(|(_, lane)| lane) {
            for landing in &lane.landings {
                for ii in landing.first..landing.first + landing.cells {
                    // every offset indexes its destination field's own allocation, recorded from
                    // that field's domain when the strip was packed; the landing's handle keeps
                    // the allocation alive
                    // safety: the landing retains the destination field until unpacking. each
                    // offset belongs to the received strip and this pass owns the destination
                    // cells.
                    unsafe { *landing.base.add(lane.offsets[ii] as usize) = lane.received[ii] };
                }
            }
            lane.packed.clear();
            lane.offsets.clear();
            lane.landings.clear();
            lane.received.clear();
            lane.moved = false;
        }
    }
}

impl<Sc: Scalar + 'static> HaloTransport<Sc> for BatchedCopy<Sc> {
    fn copy_region<const D: usize, M: MemorySpace>(&self, src: &Field<Sc, D, M>, src_region: &Domain<D>, dst: &Field<Sc, D, M>, dst_region: &Domain<D>, src_dev: i32, dst_dev: i32) {
        assert!(!M::IS_DEVICE_ACCESSIBLE, "the batched host transport packs storage a device queue may hold");
        assert_eq!(src_region.volume(), dst_region.volume(), "a strip's source and destination regions hold different cell counts");
        for (role, field, region) in [("source", src, src_region), ("destination", dst, dst_region)] {
            let dom = field.domain();
            assert!(
                (0..D).all(|a| region.spaces[a].lo >= dom.spaces[a].lo && region.spaces[a].hi <= dom.spaces[a].hi),
                "a batched strip's {role} region {:?} lies outside its field's domain {:?}",
                region.spaces,
                dom.spaces
            );
        }
        let mut lanes = self.lanes.borrow_mut();
        let lane = lanes.entry((src_dev, dst_dev)).or_default();
        assert!(!lane.moved, "a strip from device {src_dev} to {dst_dev} was packed while that lane's payload awaits its scatter");
        let view = src.view();
        let first = lane.packed.len();
        lane.packed.extend(src_region.iter().map(|c| *view.at(c)));
        let domain = dst.domain();
        lane.offsets.extend(dst_region.iter().map(|c| u32::try_from(domain.flat_index(c)).expect("a destination cell's flat offset exceeds the 32-bit offsets a payload carries")));
        lane.landings.push(Landing { _owner: Box::new(dst.clone()), base: dst.as_mut_ptr(), first, cells: lane.packed.len() - first });
    }

    fn complete(&self) {
        if self.lanes.borrow().values().all(|lane| lane.packed.is_empty()) {
            return;
        }
        crate::driver::prof("halo_complete", || {
            self.move_payloads();
            for dst in self.awaiting_scatter() {
                self.scatter(dst);
            }
        })
    }
}

/// the halo transport of host tiles: one payload per strip, or one per directed neighbor per
/// completion under `SYMBI_HALO_TRANSPORT=batched`
pub enum HostHalo<Sc = f64> {
    Strips(LocalCopy),
    Batched(BatchedCopy<Sc>),
}

impl<Sc> HostHalo<Sc> {
    /// the transport `SYMBI_HALO_TRANSPORT` names: `strips` (the default) or `batched`
    pub fn from_env() -> Result<Self, String> {
        match std::env::var("SYMBI_HALO_TRANSPORT").as_deref() {
            Err(_) | Ok("strips") => Ok(HostHalo::Strips(LocalCopy)),
            Ok("batched") => Ok(HostHalo::Batched(BatchedCopy::default())),
            Ok(other) => Err(format!("SYMBI_HALO_TRANSPORT={other:?}; give strips or batched")),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            HostHalo::Strips(_) => "one payload per strip",
            HostHalo::Batched(_) => "one payload per directed neighbor per axis",
        }
    }
}

impl<Sc: Scalar + 'static> HaloTransport<Sc> for HostHalo<Sc> {
    fn copy_region<const D: usize, M: MemorySpace>(&self, src: &Field<Sc, D, M>, src_region: &Domain<D>, dst: &Field<Sc, D, M>, dst_region: &Domain<D>, src_dev: i32, dst_dev: i32) {
        match self {
            HostHalo::Strips(t) => t.copy_region(src, src_region, dst, dst_region, src_dev, dst_dev),
            HostHalo::Batched(t) => t.copy_region(src, src_region, dst, dst_region, src_dev, dst_dev),
        }
    }

    fn complete(&self) {
        match self {
            HostHalo::Strips(t) => HaloTransport::<Sc>::complete(t),
            HostHalo::Batched(t) => t.complete(),
        }
    }
}
