// =============================================================================
// merge.rs
//
// combine stage contributions into a step ledger.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use crate::conservation_ledger::STAGE;
use super::{
    ExactSum, Extreme, OpenStage, PART_HAS_CORRECTED, PART_HAS_EXTREMES, PART_HAS_ROUNDED,
    PART_HAS_WEIGHT, STAGE_PART_WORDS, Transport, WallSums, require_open, with_book,
};

/// one participant's part of the stage being folded, in the words the participants of a
/// distributed march hand one another before the stage closes
pub struct StagePart {
    /// `STAGE_PART_WORDS` words
    pub fixed: Vec<u64>,
    /// the corrected cells, three words each
    pub cells: Vec<u64>,
}

/// take this thread's part of the stage being folded, leaving the stage empty
pub fn take_stage_part() -> StagePart {
    let stage = STAGE.with(|s| std::mem::take(&mut *s.borrow_mut()));
    let mut fixed = vec![0u64; STAGE_PART_WORDS];
    fixed[0] = if stage.weight.is_some() { PART_HAS_WEIGHT } else { 0 }
        | if stage.rounded.is_some() { PART_HAS_ROUNDED } else { 0 }
        | if stage.extremes.is_some() { PART_HAS_EXTREMES } else { 0 }
        | if stage.corrected.is_some() { PART_HAS_CORRECTED } else { 0 };
    fixed[1] = stage.weight.unwrap_or(0.0).to_bits();
    fixed[2] = stage.wall_parts as u64;
    let corrected = stage.corrected.unwrap_or_default();
    fixed[3] = corrected.len() as u64;
    let (density, specific) = stage.extremes.unwrap_or_default();
    for (at, extreme) in [(4, density), (8, specific)] {
        fixed[at] = extreme.value.to_bits();
        for ax in 0..3 {
            fixed[at + 1 + ax] = extreme.cell[ax] as i64 as u64;
        }
    }
    for (axis, side, sums) in &stage.sums {
        let at = 12 + (2 * axis + side) * (1 + 5 * ExactSum::WORDS);
        fixed[at] = 1;
        for (ii, sum) in [&sums.mass, &sums.mass_in, &sums.energy, &sums.angular_momentum, &sums.potential].into_iter().enumerate() {
            let words = at + 1 + ii * ExactSum::WORDS;
            fixed[words..words + ExactSum::WORDS].copy_from_slice(&sum.to_words());
        }
    }
    let cells = corrected.iter().flat_map(|cell| cell.map(|x| x as i64 as u64)).collect();
    StagePart { fixed, cells }
}

/// take this thread's part of the stage being folded, leaving the stage empty, in the compact
/// words of `StagePart::compact`, written from the stage's own sums, and the count of
/// corrected-cell words among them
pub fn take_stage_compact() -> (Vec<u64>, usize) {
    let stage = STAGE.with(|s| std::mem::take(&mut *s.borrow_mut()));
    let marks = if stage.weight.is_some() { PART_HAS_WEIGHT } else { 0 }
        | if stage.rounded.is_some() { PART_HAS_ROUNDED } else { 0 }
        | if stage.extremes.is_some() { PART_HAS_EXTREMES } else { 0 }
        | if stage.corrected.is_some() { PART_HAS_CORRECTED } else { 0 };
    let corrected = stage.corrected.unwrap_or_default();
    let mut walls: Vec<(usize, &WallSums)> = stage.sums.iter().map(|(axis, side, sums)| (2 * axis + side, sums)).collect();
    walls.sort_by_key(|(wall, _)| *wall);
    let mask = walls.iter().fold(0u64, |mask, (wall, _)| mask | 1 << wall);
    let mut out = vec![marks, stage.weight.unwrap_or(0.0).to_bits(), stage.wall_parts as u64, corrected.len() as u64, mask];
    if let Some((density, specific)) = stage.extremes {
        for extreme in [density, specific] {
            out.push(extreme.value.to_bits());
            out.extend(extreme.cell.map(|x| x as i64 as u64));
        }
    }
    for (_, sums) in walls {
        for sum in [&sums.mass, &sums.mass_in, &sums.energy, &sums.angular_momentum, &sums.potential] {
            sum.to_compact_words(&mut out);
        }
    }
    out.extend(corrected.iter().flat_map(|cell| cell.map(|x| x as i64 as u64)));
    (out, 3 * corrected.len())
}

impl StagePart {
    /// the part in the words a participant leaves with the one that books the stage: the marks,
    /// the weight, the count of wall parts and of corrected cells, the minima where the part
    /// holds them, a mask of the walls the part touches with each one's five sums in their
    /// compact form, then the corrected cells. a part touching no wall travels in its head alone
    pub fn compact(&self) -> Vec<u64> {
        let fixed = &self.fixed;
        let wall_at = |wall: usize| 12 + wall * (1 + 5 * ExactSum::WORDS);
        let walls = (0..6).filter(|&wall| fixed[wall_at(wall)] == 1).fold(0u64, |mask, wall| mask | 1 << wall);
        let mut out = vec![fixed[0], fixed[1], fixed[2], fixed[3], walls];
        if fixed[0] & PART_HAS_EXTREMES != 0 {
            out.extend_from_slice(&fixed[4..12]);
        }
        for wall in (0..6).filter(|wall| walls & 1 << wall != 0) {
            for ii in 0..5 {
                let words = wall_at(wall) + 1 + ii * ExactSum::WORDS;
                ExactSum::from_words(&fixed[words..words + ExactSum::WORDS]).expect("a part's own sum").to_compact_words(&mut out);
            }
        }
        out.extend_from_slice(&self.cells);
        out
    }

    /// the part `compact` wrote
    pub fn from_compact(words: &[u64]) -> Result<Self, String> {
        let short = || format!("a stage part of {} compact words ends inside its contents", words.len());
        let head = words.get(..5).ok_or_else(short)?;
        let mut fixed = vec![0u64; STAGE_PART_WORDS];
        fixed[..4].copy_from_slice(&head[..4]);
        let (walls, mut at) = (head[4], 5);
        if walls >= 1 << 6 {
            return Err(format!("a stage part's wall mask {walls:#x} names no set of walls"));
        }
        if head[0] & PART_HAS_EXTREMES != 0 {
            fixed[4..12].copy_from_slice(words.get(at..at + 8).ok_or_else(short)?);
            at += 8;
        }
        for wall in (0..6).filter(|wall| walls & 1 << wall != 0) {
            let base = 12 + wall * (1 + 5 * ExactSum::WORDS);
            fixed[base] = 1;
            for ii in 0..5 {
                let (sum, used) = ExactSum::from_compact_words(words.get(at..).ok_or_else(short)?)?;
                let to = base + 1 + ii * ExactSum::WORDS;
                fixed[to..to + ExactSum::WORDS].copy_from_slice(&sum.to_words());
                at += used;
            }
        }
        let cells = words[at..].to_vec();
        if cells.len() as u64 != 3 * head[3] {
            return Err(format!("a stage part states {} corrected cells and carries {} words of cells", head[3], cells.len()));
        }
        Ok(Self { fixed, cells })
    }
}

/// a stage folded from the participants' parts one at a time, held apart from this thread's
/// open stage until every part has validated and `publish` makes it the open stage. the wall
/// sums merge exactly, the minima take the lower by the tie rule of one grid's reduction, the
/// weight is the one every part booked and the corrected cells join in the participants' order,
/// so the stage closes as the whole grid's whatever the partition. a part that fails to validate
/// leaves the merge to be dropped: nothing of it reaches the open stage
#[derive(Default)]
pub struct StageMerge {
    pub(super) stage: OpenStage,
    pub(super) parts: usize,
}

impl StageMerge {
    pub fn new() -> Self {
        Self::default()
    }

    /// the head every part carries: its marks, its weight, its count of wall parts and its minima
    fn fold_head(&mut self, marks: u64, weight_bits: u64, wall_parts: u64, minima: Option<&[u64]>) -> Result<(), String> {
        let part = self.parts;
        if marks & !(PART_HAS_WEIGHT | PART_HAS_ROUNDED | PART_HAS_EXTREMES | PART_HAS_CORRECTED) != 0 {
            return Err(format!("part {part} of the stage's receipts is missing or malformed"));
        }
        if marks & PART_HAS_ROUNDED != 0 {
            return Err(format!("part {part} of the stage's receipts holds rounded wall rates, which stand for one whole grid"));
        }
        if marks & PART_HAS_WEIGHT != 0 {
            let weight = f64::from_bits(weight_bits);
            match self.stage.weight {
                None => self.stage.weight = Some(weight),
                Some(held) if held.to_bits() == weight.to_bits() => {}
                Some(held) => return Err(format!("part {part} of the stage's receipts books the weight {weight:e} against {held:e}")),
            }
        }
        self.stage.wall_parts += wall_parts as usize;
        if let Some(words) = minima {
            let extreme = |at: usize| Extreme { value: f64::from_bits(words[at]), cell: std::array::from_fn(|ax| words[at + 1 + ax] as i64 as isize) };
            let (density, specific) = (extreme(0), extreme(4));
            match &mut self.stage.extremes {
                None => self.stage.extremes = Some((density, specific)),
                Some((held_density, held_specific)) => {
                    held_density.lower_of_parts(&density);
                    held_specific.lower_of_parts(&specific);
                }
            }
        }
        if marks & PART_HAS_CORRECTED != 0 {
            self.stage.corrected.get_or_insert_with(Vec::new);
        }
        Ok(())
    }

    /// one of a wall's five sums, merged exactly into the wall's held sum
    fn fold_sum(&mut self, wall: usize, channel: usize, sum: &ExactSum) {
        let (axis, side) = (wall / 2, wall % 2);
        let at = match self.stage.sums.iter().position(|(a, s, _)| (*a, *s) == (axis, side)) {
            Some(at) => at,
            None => {
                self.stage.sums.push((axis, side, WallSums::default()));
                self.stage.sums.len() - 1
            }
        };
        let held = &mut self.stage.sums[at].2;
        [&mut held.mass, &mut held.mass_in, &mut held.energy, &mut held.angular_momentum, &mut held.potential][channel].merge(sum);
    }

    /// the cells a part corrected, `stated` of them in three words each
    fn fold_cells(&mut self, stated: u64, cells: &[u64]) -> Result<(), String> {
        if stated.checked_mul(3) != Some(cells.len() as u64) {
            return Err(format!("part {} of the stage's receipts states {stated} corrected cells and carries {} words of cells", self.parts, cells.len()));
        }
        if stated > 0 {
            self.stage.corrected.get_or_insert_with(Vec::new).extend(cells.chunks_exact(3).map(|c| [c[0] as i64 as isize, c[1] as i64 as isize, c[2] as i64 as isize]));
        }
        Ok(())
    }

    /// fold the next participant's part from its compact form, one sum at a time
    pub fn fold_compact(&mut self, words: &[u64]) -> Result<(), String> {
        let part = self.parts;
        let short = move || format!("part {part} of the stage's receipts, {} compact words, ends inside its contents", words.len());
        let head = words.get(..5).ok_or_else(short)?;
        let (marks, walls, mut at) = (head[0], head[4], 5);
        if walls >= 1 << 6 {
            return Err(format!("part {} of the stage's receipts names the walls {walls:#x}, no set of walls", self.parts));
        }
        let minima = if marks & PART_HAS_EXTREMES != 0 {
            at += 8;
            Some(words.get(at - 8..at).ok_or_else(short)?)
        } else {
            None
        };
        self.fold_head(marks, head[1], head[2], minima)?;
        for wall in (0..6).filter(|wall| walls & 1 << wall != 0) {
            for channel in 0..5 {
                let (sum, used) = ExactSum::from_compact_words(words.get(at..).ok_or_else(short)?)
                    .map_err(|detail| format!("part {part} of the stage's receipts, sum {channel} of wall {wall}: {detail}"))?;
                self.fold_sum(wall, channel, &sum);
                at += used;
            }
        }
        self.fold_cells(head[3], &words[at..])?;
        self.parts += 1;
        Ok(())
    }

    /// fold the next participant's part from its fixed words and its corrected cells
    pub fn fold_fixed(&mut self, fixed: &[u64], cells: &[u64]) -> Result<(), String> {
        if fixed.len() != STAGE_PART_WORDS {
            return Err(format!("part {} of the stage's receipts holds {} words of {STAGE_PART_WORDS}", self.parts, fixed.len()));
        }
        self.fold_head(fixed[0], fixed[1], fixed[2], (fixed[0] & PART_HAS_EXTREMES != 0).then(|| &fixed[4..12]))?;
        for wall in 0..6 {
            let at = 12 + wall * (1 + 5 * ExactSum::WORDS);
            if fixed[at] != 1 {
                continue;
            }
            for channel in 0..5 {
                let words = at + 1 + channel * ExactSum::WORDS;
                self.fold_sum(wall, channel, &ExactSum::from_words(&fixed[words..words + ExactSum::WORDS])?);
            }
        }
        self.fold_cells(fixed[3], cells)?;
        self.parts += 1;
        Ok(())
    }

    /// the words the merge holds decoded, calculated from the lengths of its contents: its head
    /// and minima, five sums in their full digits for each wall some part touched, and the
    /// corrected cells. spare vector capacity and the allocator's overhead lie outside the count.
    /// the count of parts leaves it unchanged; one further sum is decoded at a time while a part
    /// folds
    pub fn decoded_words(&self) -> usize {
        12 + self.stage.sums.len() * 5 * ExactSum::WORDS + 3 * self.stage.corrected.as_ref().map_or(0, Vec::len)
    }

    /// make the merged stage this thread's open stage
    pub fn publish(self) {
        STAGE.with(|s| *s.borrow_mut() = self.stage);
    }
}

/// make this thread's stage the merge of the parts every participant left in their compact
/// form, in the participants' order
pub fn put_merged_compact_stage(parts: &[Vec<u64>]) -> Result<(), String> {
    let mut merge = StageMerge::new();
    parts.iter().try_for_each(|words| merge.fold_compact(words))?;
    merge.publish();
    Ok(())
}

/// the count of corrected cells a part's fixed words state
pub fn stage_part_corrected(fixed: &[u64]) -> usize {
    fixed[3] as usize
}

/// make this thread's stage the merge of every participant's part: `parts` holds each part's
/// fixed words in the participants' order and `cells` their corrected cells in the same order
pub fn put_merged_stage(parts: &[&[u64]], cells: &[u64]) -> Result<(), String> {
    let mut merge = StageMerge::new();
    let mut at = 0;
    for part in parts {
        // a count no part of this stage can hold leaves the part to be refused by its marks or cells
        let own = part.get(3).copied().unwrap_or(0).saturating_mul(3).min(cells.len() as u64 + 1) as usize;
        merge.fold_fixed(part, cells.get(at..at + own).unwrap_or(&[]))?;
        at += own;
    }
    if at != cells.len() {
        return Err(format!("the stage's parts state {} words of corrected cells and {} arrived", at, cells.len()));
    }
    merge.publish();
    Ok(())
}

/// whether a stage holds parts booked and not yet closed
pub(super) fn stage_is_open() -> bool {
    STAGE.with(|s| {
        let stage = s.borrow();
        stage.wall_parts > 0 || stage.extremes.is_some() || stage.corrected.is_some()
    })
}

/// book one stage's wall transport rates, at `weight` = dt x ac x the stage's downstream weight
pub fn record_stage(rates: &[[Transport; 2]; 3], weight: f64) {
    assert!(weight.is_finite() && weight >= 0.0, "conservation ledger: stage weight {weight}");
    with_book(|b| {
        require_open(b, "record_stage");
        for target in [&mut b.attempted, &mut b.pending] {
            for (mine, rate) in target.outflow.iter_mut().flatten().zip(rates.iter().flatten()) {
                mine.add_scaled(rate, weight);
            }
            target.stages += 1;
        }
    });
}
