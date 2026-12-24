// =============================================================================
// diagnostics_table.rs
//
// the body diagnostics table of a run, `<data_dir>diagnostics.dat`: one row
// per body per sample, sampled at a cadence of its own and appended across
// restarts. a whitespace-separated text table under a `#`-commented header
// that names the columns, loaded with `numpy.loadtxt`.
// - `open` reads the table a run finds on disk and decides how the run
//   continues it: whether the sample of the clock the run starts from is still
//   to be written, and the first cadence boundary beyond that clock. a table
//   whose last sample lies beyond the starting clock belongs to a later
//   history; it is refused by name and keeps its bytes.
// - `due` reports the steps that reach the cadence, one sample per step.
// - `append` writes one sample: a row for every body.
// a row records its clock to nine significant digits. the same format reads a
// recorded tail back, so the stamp of the starting clock is recognized as that
// clock's own sample whichever way the ninth digit rounded.
//
// usage:
//  let mut table = DiagnosticsTable::open(path, interval, start_time)?;
//  if table.owes_start_sample() {
//      table.append(start_time, &rows)?;
//  }
//  if table.due(time) {
//      table.append(time, &rows)?;
//  }
// =============================================================================

use symbi_sim::checkpoint::time_at_or_after;

/// one body's values in a sample, in the header's column order after `time body`: position,
/// velocity, force and torque by component, the mass, the accreted mass and the accretion rate
pub(crate) type BodyRow = [f64; 15];

/// the schema declaration: readers take the column names from this line
const HEADER: &str = "# time body x y z vx vy vz fx fy fz torque_x torque_y torque_z mass accreted_mass accretion_rate";

/// the text a row records for a clock: nine significant digits
fn stamp(time: f64) -> String {
    format!("{time:.8e}")
}

/// the clock of the last sample a table records, or `None` when the file is absent or carries
/// only its header. the time leads every row, so the final data line's first field is the tail
/// sample's stamp; a sample spans one row per body, all under that stamp.
fn last_sample_time(path: &str) -> Option<f64> {
    let text = std::fs::read_to_string(path).ok()?;
    text.lines()
        .rev()
        .find(|line| !line.trim_start().starts_with('#') && !line.trim().is_empty())
        .and_then(|line| line.split_whitespace().next())
        .and_then(|field| field.parse::<f64>().ok())
}

/// where a table's last sample stands against the clock a run starts from
#[derive(Debug, PartialEq)]
enum Tail {
    /// the table holds no sample
    Absent,
    /// the last sample precedes the starting clock
    Earlier,
    /// the last sample is the starting clock's own
    AtStart,
    /// the last sample, at the clock held here, lies beyond the starting clock
    Later(f64),
}

/// a recorded tail is the starting clock's own sample when the two agree to the cadence
/// comparator's roundoff, or when the tail is exactly the value the starting clock's stamp reads
/// back as. the second test holds the tail against that one stamp, so a tail recorded to more
/// digits and lying beyond the clock reads as later even where nine digits would round the two
/// together. two clocks that share a stamp read as one sample: the table records nine digits.
fn tail_against(last: Option<f64>, start_time: f64) -> Tail {
    let Some(last) = last else {
        return Tail::Absent;
    };
    let within_roundoff = time_at_or_after(last, start_time) && time_at_or_after(start_time, last);
    let its_stamp = stamp(start_time).parse::<f64>().is_ok_and(|read_back| read_back == last);
    if within_roundoff || its_stamp {
        Tail::AtStart
    } else if last < start_time {
        Tail::Earlier
    } else {
        Tail::Later(last)
    }
}

/// the first cadence multiple strictly beyond `time`. the direct estimate lands within one
/// interval of the boundary; the corrections settle it in O(1) steps.
fn first_boundary_after(time: f64, interval: f64) -> f64 {
    let mut next = ((time / interval).floor().max(0.0) + 1.0) * interval;
    while time_at_or_after(time, next) {
        next += interval;
    }
    while next > interval && !time_at_or_after(time, next - interval) {
        next -= interval;
    }
    next
}

/// the table one run appends to: its file, its cadence, the next boundary a step has to reach,
/// and whether the sample of the starting clock is this run's to write
#[derive(Debug)]
pub(crate) struct DiagnosticsTable {
    path: String,
    interval: f64,
    next: f64,
    owes_start_sample: bool,
}

impl DiagnosticsTable {
    /// continue the table at `path` from `start_time`. a file that is absent, holds its header
    /// alone or ends before the starting clock leaves that clock's sample to this run; a tail
    /// at the starting clock keeps the sample the earlier run wrote. the cadence resumes on the
    /// first boundary beyond the starting clock itself, the boundary the uninterrupted run's
    /// cursor stood on after that step, so a stamp rounded above the clock leaves the boundary
    /// between them to be sampled. a tail beyond the starting clock is a later history: appending
    /// would interleave two timelines, and trimming the file is the caller's decision to state.
    pub(crate) fn open(path: String, interval: f64, start_time: f64) -> Result<Self, String> {
        let owes_start_sample = match tail_against(last_sample_time(&path), start_time) {
            Tail::Absent | Tail::Earlier => true,
            Tail::AtStart => false,
            Tail::Later(last) => {
                return Err(format!(
                    "{path} records t = {last:e} beyond the restart clock t = {start_time:e}: appending would \
                     splice a restarted branch into a later timeline. trim the file to the restart time to proceed."
                ));
            }
        };
        Ok(Self {
            path,
            interval,
            next: first_boundary_after(start_time, interval),
            owes_start_sample,
        })
    }

    pub(crate) fn path(&self) -> &str {
        &self.path
    }

    /// whether the sample of the starting clock is this run's to write
    pub(crate) fn owes_start_sample(&self) -> bool {
        self.owes_start_sample
    }

    /// advance the cadence cursor past every boundary at or before `time`, reporting whether a
    /// sample is due. one call per step collapses a step that spans many intervals to a single
    /// sample stamped at `time`, so the table's sample times increase strictly.
    pub(crate) fn due(&mut self, time: f64) -> bool {
        if !time_at_or_after(time, self.next) {
            return false;
        }
        while time_at_or_after(time, self.next) {
            self.next += self.interval;
        }
        true
    }

    /// append one sample at `time`: a row for every body, in body order, under the header a new
    /// file opens with
    pub(crate) fn append(&self, time: f64, bodies: &[BodyRow]) -> std::io::Result<()> {
        use std::io::Write;
        let fresh = !std::path::Path::new(&self.path).exists();
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        if fresh {
            writeln!(file, "{HEADER}")?;
        }
        let clock = stamp(time);
        for (bb, row) in bodies.iter().enumerate() {
            let mut line = format!("{clock} {bb}");
            for value in row {
                line.push_str(&format!(" {value:.8e}"));
            }
            writeln!(file, "{line}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // the clocks of two steps of a 32 x 32 magnetized wall run: the first stamps above its clock
    // by 1.9e-12, the second below its clock by 2.2e-12, each 1e5 times the comparator's roundoff
    const ROUNDED_UP: f64 = 0.001418642668123862;
    const ROUNDED_DOWN: f64 = 0.004251363612156531;

    /// a table path of this test alone: the process id keeps concurrent test binaries apart and
    /// the name keeps the tests of one binary apart
    fn table_path(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("symbi_diagnostics_table_{}_{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("diagnostics.dat");
        let _ = std::fs::remove_file(&path);
        path.to_str().unwrap().to_string()
    }

    /// a body row whose every value is `value`
    fn row(value: f64) -> BodyRow {
        [value; 15]
    }

    /// the stamp of every data row, as the reader parses it
    fn row_times(path: &str) -> Vec<f64> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|line| !line.trim_start().starts_with('#') && !line.trim().is_empty())
            .map(|line| line.split_whitespace().next().unwrap().parse::<f64>().unwrap())
            .collect()
    }

    /// a table holding one single-body sample at each of `times`, written by the table's own writer
    fn written(name: &str, times: &[f64]) -> String {
        let path = table_path(name);
        let writer = DiagnosticsTable::open(path.clone(), 1.0, 0.0).unwrap();
        for &time in times {
            writer.append(time, &[row(1.0)]).unwrap();
        }
        path
    }

    /// the value nine digits record for `time`
    fn read_back(time: f64) -> f64 {
        stamp(time).parse().unwrap()
    }

    // a run that finds no file writes the starting sample and waits for the first interval
    #[test]
    fn a_new_table_takes_the_start_sample_and_the_first_interval() {
        let interval = 0.25;
        let table = DiagnosticsTable::open(table_path("new"), interval, 0.0).unwrap();
        assert!(table.owes_start_sample(), "a new table records the starting sample");
        assert!((table.next - interval).abs() < 1e-12, "the cadence opens on the first interval, got {}", table.next);
    }

    // a restart that finds no file still records its starting clock, and the cadence resumes on
    // the first multiple beyond that clock
    #[test]
    fn a_new_table_on_restart_takes_the_start_sample_and_the_next_boundary() {
        let interval = 0.25;
        let start = 7.1; // between the 28th and 29th boundary
        let table = DiagnosticsTable::open(table_path("new_on_restart"), interval, start).unwrap();
        assert!(table.owes_start_sample(), "a new table records the starting sample on restart");
        assert!(table.next > start, "the cadence resumes beyond the starting clock");
        assert!(table.next <= start + interval + 1e-12, "the cadence resumes on the very next boundary, got {}", table.next);
    }

    // a file holding its header alone holds no sample: the run writes the starting one
    #[test]
    fn a_header_alone_leaves_the_start_sample_to_the_run() {
        let path = table_path("header_alone");
        std::fs::write(&path, format!("{HEADER}\n")).unwrap();
        assert_eq!(last_sample_time(&path), None, "a header holds no sample");
        let table = DiagnosticsTable::open(path.clone(), 0.5, 2.0).unwrap();
        assert!(table.owes_start_sample());
        table.append(2.0, &[row(1.0)]).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().filter(|line| line.starts_with('#')).count(), 1, "one header");
        assert_eq!(row_times(&path), vec![2.0]);
    }

    // a tail at the starting clock belongs to the run that wrote it: the resumed run keeps it
    // and resumes strictly beyond it
    #[test]
    fn a_tail_at_the_start_clock_keeps_its_sample() {
        let interval = 0.5;
        let start = 5.0; // exactly the 10th boundary
        let table = DiagnosticsTable::open(written("tail_at_start", &[4.5, start]), interval, start).unwrap();
        assert!(!table.owes_start_sample(), "the earlier run owns the sample of the starting clock");
        assert!((table.next - (start + interval)).abs() < 1e-12, "got {}", table.next);
    }

    // a tail behind the starting clock leaves that clock unsampled: the resumed run samples it
    #[test]
    fn a_tail_before_the_start_clock_leaves_the_start_sample_to_the_run() {
        let table = DiagnosticsTable::open(written("tail_before_start", &[3.5, 4.0]), 0.5, 5.0).unwrap();
        assert!(table.owes_start_sample(), "a tail behind the starting clock leaves its sample to write");
        assert!(table.next > 5.0, "the cadence resumes beyond the starting clock, got {}", table.next);
    }

    // a tail beyond the starting clock is a later history: the refusal names the file, the tail
    // and the starting clock, and the file keeps its bytes
    #[test]
    fn a_tail_beyond_the_start_clock_is_refused_and_the_file_keeps_its_bytes() {
        let path = written("tail_beyond_start", &[5.0, 6.5]);
        let before = std::fs::read(&path).unwrap();
        let refusal = DiagnosticsTable::open(path.clone(), 0.5, 5.0).expect_err("a tail beyond the restart clock is refused");
        assert_eq!(
            refusal,
            format!(
                "{path} records t = 6.5e0 beyond the restart clock t = 5e0: appending would splice a restarted \
                 branch into a later timeline. trim the file to the restart time to proceed."
            )
        );
        assert_eq!(std::fs::read(&path).unwrap(), before, "the refused table changed");
    }

    // a single step spanning many intervals reports one due sample and moves the cursor past
    // every crossed boundary
    #[test]
    fn a_large_step_yields_one_sample() {
        let mut table = DiagnosticsTable::open(table_path("large_step"), 0.1, 0.0).unwrap();
        let jump = 5.05; // spans about 50 intervals in one step
        assert!(table.due(jump), "the crossed cadence is due");
        assert!(table.next > jump, "the cursor moved past the step, got {}", table.next);
        assert!(!table.due(jump), "the same clock yields no second sample");
    }

    // the reader returns the last sample's clock from a file the writer wrote: none for an
    // absent file, then the tail to the nine digits recorded
    #[test]
    fn the_last_sample_time_is_the_tail_the_writer_stamped() {
        let path = table_path("tail_reader");
        assert_eq!(last_sample_time(&path), None, "an absent file has no tail");
        let table = DiagnosticsTable::open(path.clone(), 1.0, 0.0).unwrap();
        for time in [0.0, 0.5, 1.25, ROUNDED_UP] {
            table.append(time, &[row(1.0), row(2.0)]).unwrap();
        }
        assert_eq!(last_sample_time(&path), Some(0.00141864267), "the tail is the last sample's stamp");
    }

    // the text of a table: the header once, then the stamp, the body index and fifteen values to
    // nine significant digits, single-spaced
    #[test]
    fn a_sample_is_one_row_per_body_under_one_stamp() {
        let path = table_path("row_text");
        let table = DiagnosticsTable::open(path.clone(), 1.0, 0.0).unwrap();
        let mut second = row(0.0);
        second[0] = -2.5;
        second[14] = 1.0 / 3.0;
        table.append(ROUNDED_DOWN, &[row(1.0), second]).unwrap();
        table.append(0.5, &[row(1.0), second]).unwrap();
        let ones = " 1.00000000e0".repeat(15);
        let zeros = " 0.00000000e0".repeat(13);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            format!(
                "# time body x y z vx vy vz fx fy fz torque_x torque_y torque_z mass accreted_mass accretion_rate\n\
                 4.25136361e-3 0{ones}\n\
                 4.25136361e-3 1 -2.50000000e0{zeros} 3.33333333e-1\n\
                 5.00000000e-1 0{ones}\n\
                 5.00000000e-1 1 -2.50000000e0{zeros} 3.33333333e-1\n"
            )
        );
    }

    // the stamp of a checkpoint's own sample reads back above, below or at the checkpoint's
    // clock. each is that clock's sample: the run resumed there writes no second one, and its
    // first later sample is the one the uninterrupted cursor takes
    #[test]
    fn the_stamp_of_the_start_clock_is_its_sample_whichever_way_it_rounded() {
        // a power of two: every multiple is exact, so a cursor walked by addition and one placed
        // by multiplication stand on the same boundary to the bit
        let interval = 0.5_f64.powi(13);
        for (name, start) in [("rounded_up", ROUNDED_UP), ("rounded_down", ROUNDED_DOWN), ("exact", 0.5)] {
            let path = written(name, &[0.0, start]);
            let tail = last_sample_time(&path).unwrap();
            // premises: the reader returns the stamp, and the stamp departs from the clock in the
            // named direction by far more than the comparator's roundoff
            assert_eq!(tail, read_back(start), "{name}");
            match name {
                "rounded_up" => assert!(tail > start && !time_at_or_after(start, tail), "{name}: {tail:e} against {start:e}"),
                "rounded_down" => assert!(tail < start && !time_at_or_after(tail, start), "{name}: {tail:e} against {start:e}"),
                _ => assert_eq!(tail, start, "{name}"),
            }
            let before = std::fs::read(&path).unwrap();
            let mut resumed = DiagnosticsTable::open(path.clone(), interval, start).unwrap_or_else(|refusal| panic!("{name}: {refusal}"));
            assert!(!resumed.owes_start_sample(), "{name}: the starting clock is sampled on disk");
            // the uninterrupted cursor: opened at zero and walked to the starting clock
            let mut uninterrupted = DiagnosticsTable::open(table_path(&format!("{name}_reference")), interval, 0.0).unwrap();
            assert!(uninterrupted.due(start), "{name}: the starting clock was a sample of the uninterrupted run");
            assert_eq!(resumed.next, uninterrupted.next, "{name}: the resumed cadence stands on the uninterrupted boundary");
            // steps of a third of an interval from the starting clock: the first to reach the
            // cadence is the same step on both cursors, and it is the next row of the table
            let mut first = None;
            for kk in 1..=6 {
                let time = start + kk as f64 * interval / 3.0;
                let due = resumed.due(time);
                assert_eq!(due, uninterrupted.due(time), "{name}: step {kk}");
                if due && first.is_none() {
                    resumed.append(time, &[row(1.0)]).unwrap();
                    first = Some(time);
                }
            }
            let first = first.unwrap_or_else(|| panic!("{name}: no step reached the cadence"));
            let after = std::fs::read(&path).unwrap();
            assert!(after.starts_with(&before), "{name}: the rows on disk changed");
            assert_eq!(row_times(&path), vec![0.0, tail, read_back(first)], "{name}: one sample at the starting clock, then the next");
        }
    }

    // the stamps one unit of the ninth digit to either side of the starting clock's are other
    // samples: the earlier one leaves the starting sample to write, the later one is refused
    #[test]
    fn the_neighboring_stamps_are_other_samples() {
        for (name, start, earlier, later) in [
            ("rounded_up", ROUNDED_UP, 1.41864266e-3, 1.41864268e-3),
            ("rounded_down", ROUNDED_DOWN, 4.25136360e-3, 4.25136362e-3),
            ("exact", 0.5, 4.99999999e-1, 5.00000001e-1),
        ] {
            // premise: the writer records each neighbor as it stands, one unit of the ninth digit
            // from the starting clock's stamp
            assert_eq!((read_back(earlier), read_back(later)), (earlier, later), "{name}");
            assert!(earlier < read_back(start) && read_back(start) < later, "{name}");
            let unit = (later - earlier) / 2.0;
            assert!(((read_back(start) - earlier) / unit - 1.0).abs() < 1e-6 && ((later - read_back(start)) / unit - 1.0).abs() < 1e-6, "{name}");
            let path = written(&format!("{name}_earlier_neighbor"), &[earlier]);
            let table = DiagnosticsTable::open(path, 1.0e-4, start).unwrap_or_else(|refusal| panic!("{name}: {refusal}"));
            assert!(table.owes_start_sample(), "{name}: the earlier neighbor leaves the starting sample to write");
            let path = written(&format!("{name}_later_neighbor"), &[later]);
            let before = std::fs::read(&path).unwrap();
            let refusal = DiagnosticsTable::open(path.clone(), 1.0e-4, start).expect_err("the later neighbor is a later history");
            assert!(refusal.contains("beyond the restart clock"), "{name}: {refusal}");
            assert!(refusal.starts_with(&format!("{path} records t = {:e} ", read_back(later))), "{name}: {refusal}");
            assert!(refusal.contains(&format!("beyond the restart clock t = {start:e}:")), "{name}: {refusal}");
            assert_eq!(std::fs::read(&path).unwrap(), before, "{name}: the refused table changed");
        }
    }

    // a tail recorded to more digits than the writer keeps is held against the clock itself: one
    // beyond the starting clock is refused although nine digits round the two to one stamp, and
    // one before it leaves the starting sample to write
    #[test]
    fn a_tail_of_more_digits_is_ordered_against_the_clock_itself() {
        let start = ROUNDED_UP;
        for (digits, beyond) in [("1.4186426685e-3", true), ("1.4186426676e-3", false)] {
            let tail: f64 = digits.parse().unwrap();
            // premises: nine digits round the tail onto the starting clock's stamp, the tail is
            // a value the stamp does not read back as, and it stands off the clock by far more
            // than the comparator's roundoff
            assert_eq!(stamp(tail), stamp(start), "{digits}");
            assert_ne!(tail, read_back(start), "{digits}");
            assert!(!(time_at_or_after(tail, start) && time_at_or_after(start, tail)), "{digits}");
            assert_eq!(tail > start, beyond, "{digits}");
            let path = table_path(&format!("more_digits_{beyond}"));
            let text = format!("{HEADER}\n0.00000000e0 0{zeros}\n{digits} 0{zeros}\n", zeros = " 0.00000000e0".repeat(15));
            std::fs::write(&path, &text).unwrap();
            let opened = DiagnosticsTable::open(path.clone(), 1.0e-4, start);
            if beyond {
                let refusal = opened.expect_err("a tail beyond the clock is a later history");
                assert!(refusal.starts_with(&format!("{path} records t = {tail:e} beyond the restart clock t = {start:e}:")), "{refusal}");
            } else {
                assert!(opened.unwrap_or_else(|refusal| panic!("{digits}: {refusal}")).owes_start_sample(), "{digits}");
            }
            assert_eq!(std::fs::read_to_string(&path).unwrap(), text, "{digits}: the table changed");
        }
    }

    // a stamp rounded above its clock can pass a cadence boundary the clock itself stands
    // before. the cadence resumes from the clock: the step that reaches that boundary is
    // sampled, as on the cursor that never stopped
    #[test]
    fn a_boundary_between_the_clock_and_its_stamp_is_sampled() {
        let start = ROUNDED_UP;
        // the cadence whose first boundary is the stamp itself, above the clock
        let interval = read_back(start);
        assert!(start < interval && !time_at_or_after(start, interval), "the clock stands before the boundary");
        // the table of a run resumed at this clock once already: its starting sample alone
        let path = table_path("boundary_between");
        let earlier = DiagnosticsTable::open(path.clone(), interval, start).unwrap();
        assert!(earlier.owes_start_sample());
        earlier.append(start, &[row(1.0)]).unwrap();
        assert_eq!(last_sample_time(&path), Some(interval), "the tail is the stamp, on the boundary");

        let mut resumed = DiagnosticsTable::open(path.clone(), interval, start).unwrap();
        assert!(!resumed.owes_start_sample());
        assert_eq!(resumed.next, interval, "the boundary above the clock is still to be reached");
        // the cursor that ran from time zero stands before the same boundary at the starting clock
        let mut uninterrupted = DiagnosticsTable::open(table_path("boundary_between_reference"), interval, 0.0).unwrap();
        assert!(!uninterrupted.due(start), "the clock stands before the first boundary");
        // quarter-interval steps from the starting clock: the first one passes the boundary
        let mut sampled = Vec::new();
        for kk in 1..=6 {
            let time = start + kk as f64 * interval / 4.0;
            let due = resumed.due(time);
            assert_eq!(due, uninterrupted.due(time), "step {kk}");
            if due {
                resumed.append(time, &[row(1.0)]).unwrap();
                sampled.push(kk);
            }
        }
        assert_eq!(sampled, vec![1, 5], "the steps that passed the first and the second boundary");
        assert_eq!(row_times(&path).len(), 3);
    }

    // end to end over the table's own writer and reader: a first run leaves its samples, a
    // restart reads the file to decide the starting sample, and the concatenated sample clocks
    // increase strictly with one sample per cadence point
    fn replay_across_restart(name: &str, interval: f64, first_run: &[f64], start: f64, end: f64, bodies: usize) -> Vec<f64> {
        let path = written(name, &[]);
        let rows: Vec<BodyRow> = (0..bodies).map(|bb| row(bb as f64)).collect();
        let writer = DiagnosticsTable::open(path.clone(), interval, 0.0).unwrap();
        for &time in first_run {
            writer.append(time, &rows).unwrap();
        }
        let mut resumed = DiagnosticsTable::open(path.clone(), interval, start).unwrap();
        if resumed.owes_start_sample() {
            resumed.append(start, &rows).unwrap();
        }
        let mut time = start;
        while time < end - 1e-12 {
            time = (time + interval).min(end);
            if resumed.due(time) {
                resumed.append(time, &rows).unwrap();
            }
        }
        // every sample is one row per body in body order; the sample clocks are the first body's
        let times = row_times(&path);
        let text = std::fs::read_to_string(&path).unwrap();
        let body_column: Vec<usize> = text
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| line.split_whitespace().nth(1).unwrap().parse().unwrap())
            .collect();
        let samples = times.len() / bodies;
        assert_eq!(body_column, (0..samples).flat_map(|_| 0..bodies).collect::<Vec<_>>(), "{name}: one row per body per sample");
        for sample in times.chunks(bodies) {
            assert!(sample.iter().all(|time| *time == sample[0]), "{name}: a sample under two stamps");
        }
        times.into_iter().step_by(bodies).collect()
    }

    fn assert_strictly_increasing_single_start_sample(times: &[f64], start: f64) {
        for pair in times.windows(2) {
            assert!(pair[1] > pair[0] + 1e-12, "sample clocks increase strictly across the restart, saw {} then {}", pair[0], pair[1]);
        }
        let at_start = times.iter().filter(|time| (**time - start).abs() < 1e-9).count();
        assert!(at_start <= 1, "at most one sample at the restart clock, found {at_start}");
    }

    // the first run's tail is the 3.0 boundary and the checkpoint sits between boundaries at
    // 3.2: the sample of the restart clock is missing and the resumed run writes it once
    #[test]
    fn a_restart_between_boundaries_writes_the_start_sample_once() {
        let first_run = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        let start = 3.2;
        let times = replay_across_restart("between_boundaries", 0.5, &first_run, start, 6.0, 1);
        assert_strictly_increasing_single_start_sample(&times, start);
        assert!(times.iter().any(|time| (*time - start).abs() < 1e-9), "the missing sample at {start} was written");
    }

    // the first run wrote a sample at exactly the checkpoint clock: the resumed run keeps it,
    // and the restart clock holds one sample, neither dropped nor doubled
    #[test]
    fn a_restart_on_a_boundary_keeps_one_start_sample() {
        let first_run = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        let start = 3.0;
        let times = replay_across_restart("on_a_boundary", 0.5, &first_run, start, 6.0, 1);
        assert_strictly_increasing_single_start_sample(&times, start);
        assert_eq!(times.iter().filter(|time| (**time - start).abs() < 1e-9).count(), 1, "one sample at the restart clock");
    }

    // three bodies share every sample: a restart on the tail's clock and one past it each leave
    // one row per body at the restart clock
    #[test]
    fn a_restart_with_several_bodies_keeps_one_row_per_body_at_the_start_clock() {
        for (name, first_run, start) in [
            ("several_bodies_at_the_tail", vec![0.0, 0.5, ROUNDED_DOWN + 1.0], ROUNDED_DOWN + 1.0),
            ("several_bodies_past_the_tail", vec![0.0, 0.5, 1.0], 1.2),
        ] {
            let times = replay_across_restart(name, 0.5, &first_run, start, 3.0, 3);
            assert_strictly_increasing_single_start_sample(&times, read_back(start));
            assert_eq!(times.iter().filter(|time| **time == read_back(start)).count(), 1, "{name}: one sample at the restart clock");
        }
    }
}
