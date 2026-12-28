//! The pairs of raw lights the camera's gain of a night is measured from, for lights whose headers state none. The one
//! rule for the `calibrate` stage and for a dependent application; the measurement of a pair is rustafits'
//! `star_measure::night_gain`.
//!
//! The lights are those of one camera setting on one night: a camera's gain can change between two nights with nothing in
//! the header to say so.

/// The pairs of lights a night is measured from: 98 % of 312 nights of 9 cameras came within 20 % of the gain from flats
/// (Athenaeum issue #152).
pub const PAIRS: usize = 4;
/// The fewest: 97 % of the runs of two pairs came within 20 %; of single pairs 90 %, the worst 3.5 times off.
pub const MIN_PAIRS: usize = 2;

/// One light of a night: when it was taken and what the two frames of a pair must share.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NightLight<'a> {
    /// The moment it was taken, in one spelling for all lights of the night.
    pub taken: &'a str,
    /// The target's name, empty when the header has none.
    pub object: &'a str,
    /// The filter's name, empty when the header has none.
    pub filter: &'a str,
    /// The exposure in seconds, 0 when the header has none.
    pub exptime_s: f64,
}

/// The number of pairs of consecutive lights of one target, filter and exposure the night offers, and up to [`PAIRS`] of
/// them, spread evenly over it, as indices into `lights`, which are in the order they were taken. Of two copies of a frame
/// (the same moment) the first is read: a pair of copies has no noise between them.
pub fn choose_pairs(lights: &[NightLight<'_>]) -> (usize, Vec<(usize, usize)>) {
    let mut frames: Vec<usize> = (0..lights.len()).collect();
    frames.dedup_by(|b, a| lights[*a].taken == lights[*b].taken);
    let alike = |a: &NightLight<'_>, b: &NightLight<'_>| a.object == b.object && a.filter == b.filter && a.exptime_s == b.exptime_s;
    let all: Vec<(usize, usize)> = frames.windows(2).map(|w| (w[0], w[1])).filter(|&(a, b)| alike(&lights[a], &lights[b])).collect();
    let offered = all.len();
    if offered <= PAIRS {
        return (offered, all);
    }
    (offered, (0..PAIRS).map(|i| all[i * (offered - 1) / (PAIRS - 1)]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIMES: [&str; 12] = ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11"];

    fn night(n: usize) -> Vec<NightLight<'static>> {
        TIMES[..n].iter().map(|&taken| NightLight { taken, object: "M31", filter: "L", exptime_s: 60.0 }).collect()
    }

    #[test]
    fn a_short_night_gives_every_pair_and_a_long_one_four_from_its_first_to_its_last() {
        assert_eq!(choose_pairs(&[]), (0, vec![]));
        assert_eq!(choose_pairs(&night(1)), (0, vec![]));
        assert_eq!(choose_pairs(&night(3)), (2, vec![(0, 1), (1, 2)]));
        assert_eq!(choose_pairs(&night(5)), (4, vec![(0, 1), (1, 2), (2, 3), (3, 4)]));
        assert_eq!(choose_pairs(&night(12)), (11, vec![(0, 1), (3, 4), (6, 7), (10, 11)]));
    }

    #[test]
    fn the_two_of_a_pair_share_target_filter_and_exposure() {
        let mut lights = night(8);
        lights[2].object = "M33";
        lights[5].filter = "R";
        lights[7].exptime_s = 30.0;
        assert_eq!(choose_pairs(&lights), (2, vec![(0, 1), (3, 4)]));
    }

    #[test]
    fn a_copy_of_a_light_makes_no_pair_with_it() {
        let mut lights = night(4);
        lights[1].taken = lights[0].taken;
        assert_eq!(choose_pairs(&lights), (2, vec![(0, 2), (2, 3)]));
    }
}
