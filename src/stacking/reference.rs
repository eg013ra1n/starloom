//! The automatic registration reference, settled by what registers on it (Athenaeum issue #163): the one rule of
//! Athenaeum's run and of the command's `register`.
//!
//! [`reference_ranking`] says which frame is tried first and which after it; [`settle_reference`] tries them. A frame's
//! weight tells how good it is, not whether the others can be registered on it: a frame whose guiding jumped a little has
//! a star list of its own, and the sound frames do not match it.

use crate::stacking::measure::FrameMeasurement;
use crate::stacking::weights::{rank_by_weight, reference_eligible, FrameWeight};

/// How many frames are tried as the reference at most. The number is the search's cost, not a property of frames: a try
/// registers every frame of the group once more, from star lists that are read already. On 38 real groups that is 7 ms of
/// one core a frame in the middle and 133 ms on the densest field, where measuring the frame takes 20 s or more; ten
/// tries over 541 frames of 38 fields, on which nothing could settle, took 5.1 s in place of 1.2 s (20 threads).
pub const MAX_REFERENCE_TRIES: usize = 10;

/// The frames an automatic reference pick may try, best first. `clear` is the pick's admissible mask (in the stack, clear
/// of the Measure-time weight floor, a usable star list, and the pick's own restriction), `could_register` the same
/// without the floor. The first frame is today's pick: [`reference_eligible`] over `clear`, by weight. After the frames
/// of that mask come the ones the floor kept out, chosen and ordered the same way: the floor is a share of the group's
/// highest weight, and one frame whose doubled stars raised its weight puts the sound frames under it. Empty when `clear`
/// leaves no frame.
pub fn reference_ranking(
    measurements: &[&FrameMeasurement],
    weights: &[FrameWeight],
    star_counts: &[usize],
    clear: &[bool],
    could_register: &[bool],
    psf_family: bool,
) -> Vec<usize> {
    let ranked = |mask: &[bool]| rank_by_weight(weights, &reference_eligible(measurements, mask, psf_family), star_counts);
    let mut ranking = ranked(clear);
    if !ranking.is_empty() {
        let rest: Vec<usize> = ranked(could_register).into_iter().filter(|i| !ranking.contains(i)).collect();
        ranking.extend(rest);
    }
    ranking
}

/// The reference [`settle_reference`] settled on.
#[derive(Debug, Clone, PartialEq)]
pub struct SettledReference<T> {
    /// The frame.
    pub reference: usize,
    /// What the caller's registration of the group on it returned.
    pub pass: T,
    /// Every frame tried, in order, with how many of the others registered on it. The first is the best-weighted one.
    pub tries: Vec<(usize, usize)>,
    /// How many others there were: the frames that could register, without the reference itself.
    pub others: usize,
}

impl<T> SettledReference<T> {
    /// How many of the others registered on `frame`, `None` when it was not tried.
    pub fn registered_on(&self, frame: usize) -> Option<usize> {
        self.tries.iter().find(|t| t.0 == frame).map(|t| t.1)
    }

    /// The sentence for the user, `None` when the first frame stayed without a second try. `name` gives a frame's name.
    pub fn note(&self, name: impl Fn(usize) -> String) -> Option<String> {
        let &(first, on_first) = self.tries.first()?;
        if self.tries.len() < 2 {
            return None;
        }
        let others = self.others;
        Some(if self.reference == first {
            format!(
                "only {on_first} of the other {others} frames registered on the reference {}; {} more tried, none was better",
                name(first),
                self.tries.len() - 1
            )
        } else {
            format!(
                "the reference {} was left: only {on_first} of the other {others} frames registered on it; {} was taken, {} of {others} registered",
                name(first),
                name(self.reference),
                self.registered_on(self.reference).unwrap_or(0)
            )
        })
    }
}

/// Settles the automatic reference: the frame of `ranking` ([`reference_ranking`]) on which the most frames register.
///
/// `register(i)` registers the group on frame `i` and says which frames registered; what else it returns is kept for the
/// frame settled on. The first frame stays, with no second try, when more than half of the others registered on it.
/// Otherwise others are tried until one has such a majority, every frame of the ranking was tried, or
/// [`MAX_REFERENCE_TRIES`] were. The next to try is the best-ranked frame that registered on none of those tried, because
/// frames that register on each other mostly gather the same frames; when there is none, the best-ranked one left. The
/// most registered wins, a tie goes to the earlier in the ranking. `None` for an empty ranking.
pub fn settle_reference<T, E>(
    ranking: &[usize],
    could_register: &[bool],
    mut register: impl FnMut(usize) -> Result<(Vec<bool>, T), E>,
) -> Result<Option<SettledReference<T>>, E> {
    let could = |i: usize| could_register.get(i).copied().unwrap_or(false);
    let place = |i: usize| ranking.iter().position(|&r| r == i);
    let mut matched = vec![false; could_register.len()];
    let mut tries: Vec<(usize, usize)> = Vec::new();
    let mut best: Option<(usize, usize, usize, T)> = None;
    while tries.len() < MAX_REFERENCE_TRIES {
        let left = || ranking.iter().copied().filter(|i| !tries.iter().any(|t| t.0 == *i));
        let Some(candidate) = left().find(|&i| !matched.get(i).copied().unwrap_or(false)).or_else(|| left().next()) else {
            break;
        };
        let (registered, pass) = register(candidate)?;
        let others: Vec<usize> = (0..could_register.len()).filter(|&i| i != candidate && could(i)).collect();
        let on_it: Vec<usize> = others.iter().copied().filter(|&i| registered.get(i).copied().unwrap_or(false)).collect();
        on_it.iter().for_each(|&i| matched[i] = true);
        tries.push((candidate, on_it.len()));
        let better = best.as_ref().is_none_or(|(frame, count, ..)| {
            on_it.len() > *count || (on_it.len() == *count && place(candidate) < place(*frame))
        });
        if better {
            best = Some((candidate, on_it.len(), others.len(), pass));
        }
        if 2 * on_it.len() > others.len() {
            break;
        }
    }
    Ok(best.map(|(reference, _, others, pass)| SettledReference { reference, pass, tries, others }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the search over a table: `families[i]` is the family of frame `i`, frames of one family register on each
    /// other. The payload is the frame tried, so the test sees that the settled frame's own pass comes back.
    fn settle(ranking: &[usize], families: &[usize]) -> SettledReference<usize> {
        settle_with(ranking, &vec![true; families.len()], |r, i| families[r] == families[i])
    }

    fn settle_with(ranking: &[usize], could: &[bool], on: impl Fn(usize, usize) -> bool) -> SettledReference<usize> {
        let settled = settle_reference(ranking, could, |r| {
            Ok::<_, std::convert::Infallible>(((0..could.len()).map(|i| on(r, i)).collect(), r))
        });
        let settled = settled.unwrap().unwrap();
        assert_eq!(settled.pass, settled.reference);
        settled
    }

    #[test]
    fn a_reference_most_frames_register_on_stays_with_one_try() {
        // 4 of the other 7 is more than half.
        let s = settle(&[0, 1, 2, 3, 4, 5, 6, 7], &[0, 0, 0, 0, 0, 1, 1, 1]);
        assert_eq!((s.reference, s.tries.as_slice(), s.others), (0, &[(0, 4)][..], 7));
        assert_eq!(s.note(|i| format!("f{i}")), None);
    }

    #[test]
    fn a_doubled_best_frame_gives_way_to_the_next_one_that_did_not_register_on_it() {
        // Frame 1 registers on frame 0, so frame 2 is the next one tried.
        let s = settle(&[0, 1, 2, 3, 4, 5, 6], &[0, 0, 1, 1, 1, 1, 1]);
        assert_eq!((s.reference, s.tries.as_slice()), (2, &[(0, 1), (2, 4)][..]));
        assert_eq!(
            s.note(|i| format!("f{i}")).unwrap(),
            "the reference f0 was left: only 1 of the other 6 frames registered on it; f2 was taken, 4 of 6 registered"
        );
    }

    #[test]
    fn exactly_half_is_no_majority_and_a_tie_goes_to_the_ranking() {
        // Two families of three: everything is tried, the first stays.
        let s = settle(&[0, 1, 2, 3, 4, 5], &[0, 1, 0, 1, 0, 1]);
        assert_eq!(s.reference, 0);
        assert_eq!(s.tries.iter().map(|t| t.0).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5]);
        assert_eq!(
            s.note(|i| format!("f{i}")).unwrap(),
            "only 2 of the other 5 frames registered on the reference f0; 5 more tried, none was better"
        );
        // Frame 1 ties with frame 2 and is tried after it (it registered on frame 0): the ranking decides, not the order.
        let on = |r: usize, i: usize| matches!((r, i), (0, 1) | (1, 0 | 3) | (2, 3 | 4));
        let s = settle_with(&[0, 1, 2, 3, 4], &[true; 5], on);
        assert_eq!(s.tries[1].0, 2);
        assert_eq!((s.registered_on(1), s.registered_on(2), s.reference), (Some(2), Some(2), 1));
    }

    #[test]
    fn a_frame_that_registered_on_a_poor_reference_is_tried_after_the_others_and_can_win() {
        // Registration is not transitive: frame 1 registers on frame 0 and gathers what frames 2 and 3 do not.
        let on = |r: usize, i: usize| (r == 0 && i == 1) || r == 1;
        let s = settle_with(&[0, 1, 2, 3], &[true; 4], on);
        assert_eq!((s.reference, s.registered_on(1)), (1, Some(3)));
        assert_eq!(s.tries.last(), Some(&(1, 3)));
    }

    /// The bound: 900 frames, each a family of its own.
    #[test]
    fn a_night_where_nothing_registers_costs_a_bounded_number_of_tries() {
        let ranking: Vec<usize> = (0..900).rev().collect();
        let s = settle(&ranking, &(0..900).collect::<Vec<_>>());
        assert_eq!((s.tries.len(), s.reference, s.others), (MAX_REFERENCE_TRIES, 899, 899));
    }

    #[test]
    fn only_frames_that_could_register_are_counted() {
        // Frames 3 to 6 have no usable list: 2 of 2 is a majority.
        let s = settle_with(&[0, 1, 2], &[true, true, true, false, false, false, false], |_, i| i < 3);
        assert_eq!((s.tries.as_slice(), s.others), (&[(0, 2)][..], 2));
        let none = settle_reference(&[], &[true; 3], |_| Ok::<_, ()>((vec![], ())));
        assert_eq!(none, Ok(None));
        assert_eq!(settle_reference(&[0], &[true; 3], |_| Err::<(Vec<bool>, ()), _>("stopped")), Err("stopped"));
    }

    #[test]
    fn the_ranking_is_todays_pick_then_the_frames_under_the_floor() {
        use crate::stacking::measure::ChannelMeasurement;
        let frame = |light: f64| FrameMeasurement {
            width: 64,
            height: 48,
            channels: vec![ChannelMeasurement { fwhm_px: Some(3.0), judged: 300, second_image_light: Some(light), ..Default::default() }],
            duration_ms: 0,
            gain_e_per_unit: None,
        };
        let weight = |w: f64| FrameWeight { channels: vec![w], normalized: vec![w], mean: w, normalized_mean: w, missing: None };
        // Frame 0 jumped and weighs the most, which puts the sound frames 2 to 4 under the floor; frame 1 is clear of it.
        let m = [frame(0.3), frame(0.04), frame(0.0), frame(0.0), frame(0.3), frame(0.0)];
        let m: Vec<&FrameMeasurement> = m.iter().collect();
        let w: Vec<FrameWeight> = [1.0, 0.06, 0.02, 0.03, 0.04, 0.01].map(weight).to_vec();
        let clear = [true, true, false, false, false, false];
        let could = [true, true, true, true, true, false];
        assert_eq!(reference_ranking(&m, &w, &[0; 6], &clear, &could, true), [1, 3, 2]);
        assert_eq!(reference_ranking(&m, &w, &[0; 6], &[false; 6], &could, true), Vec::<usize>::new(), "no pick today");
    }
}
