//! The automatic registration reference, settled by what registers on it (Athenaeum issue #163): the one rule of
//! Athenaeum's run and of the command's `register`.
//!
//! [`reference_ranking`] says which frame is tried first and which after it; [`settle_reference`] tries them and, after a
//! search that left the first frame, picks the best framed frame of the family it found with [`two_pass_pick_among`]. A frame's
//! weight tells how good it is, not whether the others can be registered on it: a frame whose guiding jumped a little has
//! a star list of its own, and the sound frames do not match it.

use crate::stacking::measure::FrameMeasurement;
use crate::stacking::weights::{rank_by_weight, reference_eligible, second_image_light, second_image_over_limit, FrameWeight, GROSS_TRAIL_MIN_JUDGED};

/// How many frames are tried as the reference at most. The number is the search's cost, not a property of frames: a try
/// registers every frame of the group once more, from star lists that are read already. On 38 real groups that is 7 ms of
/// one core a frame in the middle and 133 ms on the densest field, where measuring the frame takes 20 s or more; ten
/// tries over 541 frames of 38 fields, on which nothing could settle, took 5.1 s in place of 1.2 s (20 threads).
pub const MAX_REFERENCE_TRIES: usize = 10;

/// The orders in which frames are tried as the reference ([`reference_ranking`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReferenceOrder {
    /// The frames that may be the reference, best first; the first is the pick, the one tried first.
    pub ranking: Vec<usize>,
    /// The same frames, the least light in a second image first (`ChannelMeasurement::second_image_light`; a frame
    /// without a trusted figure last), the higher weight first between equals.
    pub by_second_image: Vec<usize>,
    /// Frames tried when no frame of `ranking` is left to try, best first: the ones over the second-image limit that are
    /// clear of the floor, when `ranking` holds sound frames from under it ([`reference_mask`]).
    pub last_resort: Vec<usize>,
    /// The normalized mean weight of every frame of the group, by index.
    pub weights: Vec<f64>,
}

impl ReferenceOrder {
    /// Every frame that may be tried, the ranking first.
    pub fn frames(&self) -> impl Iterator<Item = usize> + '_ {
        self.ranking.iter().chain(&self.last_resort).copied()
    }
}

/// The frames an automatic reference pick chooses among ([`reference_eligible`]), of `clear`, the frames clear of the
/// Measure-time weight floor, and `could_register`, the same without the floor. They come from `clear`, unless every frame
/// there is over the second-image limit and one under the floor, with stars enough to be judged, is not. The floor is a share of the group's highest weight,
/// and a second image raises a weight, so a few jumped frames can put every sound frame under it. Empty when `clear` is.
pub fn reference_mask(
    measurements: &[&FrameMeasurement],
    clear: &[bool],
    could_register: &[bool],
    psf_family: bool,
) -> Vec<bool> {
    let sound = |m: &FrameMeasurement| second_image_over_limit(m).is_none();
    let judged = |m: &FrameMeasurement| m.channels.first().is_some_and(|c| c.judged >= GROSS_TRAIL_MIN_JUDGED);
    let holds = |mask: &[bool], what: &dyn Fn(&FrameMeasurement) -> bool| mask.iter().zip(measurements).any(|(&a, m)| a && what(m));
    let floor_holds = !clear.contains(&true) || holds(clear, &sound) || !holds(could_register, &|m| judged(m) && sound(m));
    reference_eligible(measurements, if floor_holds { clear } else { could_register }, psf_family)
}

/// The frames an automatic reference pick may try. `clear` is the pick's admissible mask (in the stack, clear
/// of the Measure-time weight floor, a usable star list, and the pick's own restriction), `could_register` the same
/// without the floor. The first frame of the ranking is the pick: [`reference_mask`], by weight. After the frames of that
/// mask come the ones the floor kept out, chosen and ordered the same way. Empty when `clear` leaves no frame.
pub fn reference_ranking(
    measurements: &[&FrameMeasurement],
    weights: &[FrameWeight],
    star_counts: &[usize],
    clear: &[bool],
    could_register: &[bool],
    psf_family: bool,
) -> ReferenceOrder {
    let by_weight = |mask: &[bool]| rank_by_weight(weights, mask, star_counts);
    let ranked = |mask: &[bool]| by_weight(&reference_eligible(measurements, mask, psf_family));
    let mut ranking = by_weight(&reference_mask(measurements, clear, could_register, psf_family));
    let mut last_resort = Vec::new();
    if !ranking.is_empty() {
        let rest: Vec<usize> = ranked(could_register).into_iter().filter(|i| !ranking.contains(i)).collect();
        ranking.extend(rest);
        last_resort = ranked(clear).into_iter().filter(|i| !ranking.contains(i)).collect();
    }
    let mut tried = vec![false; weights.len()];
    ranking.iter().for_each(|&i| tried[i] = true);
    let mut by_second_image = rank_by_weight(weights, &tried, star_counts);
    let light = |i: usize| second_image_light(measurements[i]).unwrap_or(f64::INFINITY);
    by_second_image.sort_by(|&a, &b| light(a).total_cmp(&light(b)));
    ReferenceOrder { ranking, by_second_image, last_resort, weights: weights.iter().map(|w| w.normalized_mean).collect() }
}

/// Where a registered frame lies on the reference it was registered on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    /// Its rotation, degrees.
    pub rotation_deg: f64,
    /// Its translation, pixels.
    pub translation: (f64, f64),
}

/// The group registered on one frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferencePass<T> {
    /// Where every frame of the group lies, by index; `None` for one that did not register. The reference itself lies at
    /// zero.
    pub placed: Vec<Option<Placement>>,
    /// The diagonal of the reference frame, pixels.
    pub diagonal_px: f64,
    /// What else the caller keeps of the pass.
    pub kept: T,
}

/// The framing pick after a search: [`two_pass_pick_among`]'s frame and whether it was taken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FramingPick {
    /// The frame the search ended on.
    pub from: usize,
    /// The frame picked in its place.
    pub to: usize,
    /// How many of the others registered on the frame picked.
    pub registered: usize,
    /// Whether it is the reference: at least as many registered on it as on `from`.
    pub taken: bool,
    /// The corner displacement of `from` and of `to` from the median framing, pixels.
    pub corner_px: (f64, f64),
}

/// The reference [`settle_reference`] settled on.
#[derive(Debug, Clone, PartialEq)]
pub struct SettledReference<T> {
    /// The frame.
    pub reference: usize,
    /// The group registered on it.
    pub pass: ReferencePass<T>,
    /// Every frame the search tried, in order, with how many of the others registered on it. The first is the
    /// best-weighted one. The framing pick's own pass is in `framing`.
    pub tries: Vec<(usize, usize)>,
    /// How many others there were: the frames that could register, without the reference itself.
    pub others: usize,
    /// How many of them registered on the reference.
    pub registered: usize,
    /// The framing pick, when a search left the first frame and the pick named another than the search did.
    pub framing: Option<FramingPick>,
}

impl<T> SettledReference<T> {
    /// Whether other frames than the first were tried.
    pub fn searched(&self) -> bool {
        self.tries.len() > 1
    }

    /// The sentence for the user, `None` when the first frame stayed without a second try. `name` gives a frame's name.
    pub fn note(&self, name: impl Fn(usize) -> String) -> Option<String> {
        let &(first, on_first) = self.tries.first()?;
        if !self.searched() {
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
                "the reference {} was left: only {on_first} of the other {others} frames registered on it; {} was taken, {} of {others} registered{}",
                name(first),
                name(self.reference),
                self.registered,
                if self.framing.is_some_and(|f| f.taken) { ", and it is framed as most of them are" } else { "" }
            )
        })
    }
}

/// Settles the automatic reference, for Athenaeum's run and for the command alike: first the frame most of the group
/// registers on, then, when a search left the first frame for it, the best framed of the frames that registered on it.
///
/// `register(i)` registers the group on frame `i`. The first frame of the ranking stays, with no second try and no
/// framing pick here, when more than half of the others that could register did. Otherwise others are tried until one has
/// such a majority, every frame was tried, or [`MAX_REFERENCE_TRIES`] were. Only frames that registered on none of those
/// tried come next, because frames that register on each other mostly gather the same frames, and they are taken by turns
/// from the two orders of [`ReferenceOrder`]: a second image raises a frame's weight, so on a windy night the jumped
/// frames head the ranking, and the ranking alone could spend every try on them. When no such frame is left, the
/// best-ranked one not tried is, those of [`ReferenceOrder::last_resort`] last. The most registered wins, a tie goes to the
/// earlier in that order.
///
/// A first frame that no other beat stays, with no framing pick either: the pick is for the frame a search put in its
/// place. That frame says which frames belong together, not that it is a good one of them: it can point off the
/// others or trail. So [`two_pass_pick_among`] then picks among all the frames that registered on it and may be the
/// reference, those under the Measure-time floor included, and the median framing is theirs. The frame picked is
/// registered on too, unless it was tried before, and taken when at least as many register on it: the reference is always
/// a frame that was tried. A search costs [`MAX_REFERENCE_TRIES`] passes and that one at most. `None` for an empty ranking.
pub fn settle_reference<T, E>(
    order: &ReferenceOrder,
    could_register: &[bool],
    mut register: impl FnMut(usize) -> Result<ReferencePass<T>, E>,
) -> Result<Option<SettledReference<T>>, E> {
    let others_of = |frame: usize| (0..could_register.len()).filter(move |&i| i != frame && could_register[i]);
    let count = |frame: usize, pass: &ReferencePass<T>| others_of(frame).filter(|&i| is_placed(pass, i)).count();
    let place = |frame: usize| order.frames().position(|r| r == frame);
    let mut matched = vec![false; could_register.len()];
    let mut tries: Vec<(usize, usize)> = Vec::new();
    let mut passes: Vec<ReferencePass<T>> = Vec::new();
    while tries.len() < MAX_REFERENCE_TRIES {
        let untried = |i: &usize| !tries.iter().any(|t| t.0 == *i);
        let unmatched = |i: &usize| untried(i) && !matched.get(*i).copied().unwrap_or(false);
        let turn = if tries.len() % 2 == 1 { &order.by_second_image } else { &order.ranking };
        let next = turn.iter().copied().find(unmatched).or_else(|| order.frames().find(untried));
        let Some(frame) = next else { break };
        let pass = register(frame)?;
        others_of(frame).filter(|&i| is_placed(&pass, i)).for_each(|i| matched[i] = true);
        let registered = count(frame, &pass);
        tries.push((frame, registered));
        passes.push(pass);
        if 2 * registered > others_of(frame).count() {
            break;
        }
    }
    let better = |a: &usize, b: &usize| tries[*a].1.cmp(&tries[*b].1).then(place(tries[*b].0).cmp(&place(tries[*a].0)));
    let Some(mut settled) = (0..tries.len()).max_by(better) else {
        return Ok(None);
    };
    let (mut reference, mut registered) = tries[settled];
    let mut framing = None;
    // A first frame that no other beat keeps its place, framing and all.
    if reference != tries[0].0 {
        let on_it = &passes[settled];
        let candidates: Vec<TwoPassCandidate> = on_it
            .placed
            .iter()
            .enumerate()
            .filter_map(|(idx, p)| p.map(|p| (idx, p)))
            .map(|(idx, p)| TwoPassCandidate {
                idx,
                weight: order.weights.get(idx).copied().unwrap_or(0.0),
                rotation_deg: p.rotation_deg,
                translation: p.translation,
            })
            .collect();
        let tried_at = |frame: usize| tries.iter().position(|t| t.0 == frame);
        let may_win = |i: usize| order.ranking.contains(&i) && tried_at(i).is_none_or(|t| tries[t].1 >= registered);
        let picked = two_pass_pick_among(&candidates, reference, on_it.diagonal_px, TWO_PASS_MIN_GAIN_PX, &may_win);
        if let Some(to) = picked {
            let corner = |i| two_pass_deviation_px(&candidates, i, on_it.diagonal_px).unwrap_or(f64::NAN);
            let corner_px = (corner(reference), corner(to));
            let at = match tried_at(to) {
                Some(at) => at,
                None => {
                    passes.push(register(to)?);
                    passes.len() - 1
                }
            };
            let on_pick = count(to, &passes[at]);
            let taken = on_pick >= registered;
            framing = Some(FramingPick { from: reference, to, registered: on_pick, taken, corner_px });
            if taken {
                (settled, reference, registered) = (at, to, on_pick);
            }
        }
    }
    let others = others_of(reference).count();
    Ok(Some(SettledReference { reference, pass: passes.swap_remove(settled), tries, others, registered, framing }))
}

/// Whether frame `i` registered in `pass`.
fn is_placed<T>(pass: &ReferencePass<T>, i: usize) -> bool {
    pass.placed.get(i).is_some_and(Option::is_some)
}

// ── The two-pass registration reference (spec §4.4, ruling R-M4a-5) ─────────

/// One candidate for the two-pass registration reference (Athenaeum's spec §4.4, ruling
/// R-M4a-5): a frame of the reference's OWN group that pass 1 aligned
/// successfully, carrying that alignment's rotation and translation as
/// measured against the CURRENT reference.
///
/// `idx` is the caller's own index into that group's entries, returned verbatim by
/// [`two_pass_pick_among`]; `weight` is the frame's
/// [`FrameWeight::normalized_mean`]. The current reference is a candidate
/// too, with the identity transform (`rotation_deg = 0.0`, `translation =
/// (0.0, 0.0)`) — it has to be, or the rule below would have nothing to
/// compare it against.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoPassCandidate {
    /// The caller's index of the frame.
    pub idx: usize,
    /// Its normalized mean weight.
    pub weight: f64,
    /// Its rotation against the current reference, degrees.
    pub rotation_deg: f64,
    /// Its translation against the current reference, pixels.
    pub translation: (f64, f64),
}

/// How many of the highest-weighted candidates the two-pass pick chooses
/// among (ruling R-M4a-5). The re-pick is a tie-break among frames that are
/// ALREADY good enough to be the reference on quality grounds — it must
/// never trade a deep, sharp frame for a shallow one just because the
/// shallow one sits closer to the set's median pointing.
pub const TWO_PASS_CANDIDATES: usize = 10;

/// How much corner displacement (px) the switch has to BUY before it
/// happens (ruling R-M4a-5). Below this the current reference stays: every
/// frame in a normal set sits within a few px of the median transform, and
/// swapping the reference for a sub-pixel gain would only invalidate the
/// whole set's cached registration for nothing.
pub const TWO_PASS_MIN_GAIN_PX: f64 = 4.0;

/// The candidates whose numbers can be reasoned about at all — a non-finite
/// weight, rotation or translation component (a degenerate fit that still
/// reported success) is dropped here, BEFORE the median, so one such frame
/// cannot poison the whole set's median and cannot be picked itself.
fn two_pass_usable(candidates: &[TwoPassCandidate]) -> Vec<TwoPassCandidate> {
    candidates
        .iter()
        .copied()
        .filter(|c| {
            c.weight.is_finite()
                && c.rotation_deg.is_finite()
                && c.translation.0.is_finite()
                && c.translation.1.is_finite()
        })
        .collect()
}

fn median_of(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

/// The set's median transform: the COORDINATE-WISE median of the rotation
/// and of each translation component over every usable candidate (ruling
/// R-M4a-5 — over all of them, not only the top
/// [`TWO_PASS_CANDIDATES`] by weight: the median is what "where this set
/// actually points" means, and the weight ranking has nothing to do with
/// that). `None` on an empty set.
fn two_pass_median(usable: &[TwoPassCandidate]) -> Option<(f64, f64, f64)> {
    if usable.is_empty() {
        return None;
    }
    let mut rot: Vec<f64> = usable.iter().map(|c| c.rotation_deg).collect();
    let mut tx: Vec<f64> = usable.iter().map(|c| c.translation.0).collect();
    let mut ty: Vec<f64> = usable.iter().map(|c| c.translation.1).collect();
    Some((median_of(&mut rot), median_of(&mut tx), median_of(&mut ty)))
}

/// One candidate's corner displacement from the median transform (ruling
/// R-M4a-5):
///
/// ```text
/// d = sqrt((Δθ_rad · D/2)² + |Δt|²)
/// ```
///
/// `D` is the reference frame's diagonal in px, so `D/2` is the radius of
/// the frame's farthest pixel from its centre and `Δθ_rad · D/2` is how far
/// a rotation offset of `Δθ` moves that corner. The translation term is in
/// the same unit, so the two add in quadrature and the whole score reads as
/// "how many px of field this frame's pointing costs against the set's own
/// median".
fn two_pass_deviation(c: &TwoPassCandidate, median: (f64, f64, f64), diagonal_px: f64) -> f64 {
    let (m_rot, m_tx, m_ty) = median;
    let rot_px = (c.rotation_deg - m_rot).to_radians() * diagonal_px / 2.0;
    let dt = (c.translation.0 - m_tx).hypot(c.translation.1 - m_ty);
    rot_px.hypot(dt)
}

/// One candidate's [`two_pass_deviation`] against the same median
/// [`two_pass_pick_among`] uses — the corner-displacement number the run logs and
/// reports (`corner_px_before` / `corner_px_after`) for the frames it
/// switched between. `None` when `idx` is not a usable candidate.
pub fn two_pass_deviation_px(
    candidates: &[TwoPassCandidate],
    idx: usize,
    diagonal_px: f64,
) -> Option<f64> {
    let usable = two_pass_usable(candidates);
    let median = two_pass_median(&usable)?;
    usable
        .iter()
        .find(|c| c.idx == idx)
        .map(|c| two_pass_deviation(c, median, diagonal_px))
}

/// The two-pass registration reference re-pick (spec §4.4, ruling
/// R-M4a-5). `candidates` are the reference group's included frames that
/// pass 1 aligned successfully, the current reference among them with the
/// identity transform; `reference_idx` is that reference's own
/// [`TwoPassCandidate::idx`].
///
/// Takes the set's median transform ([`two_pass_median`]), scores the top
/// [`TWO_PASS_CANDIDATES`] frames BY WEIGHT (the registration reference is
/// a geometry/quality choice — the sky-penalized order of
/// [`sky_penalized_order`](crate::stacking::weights::sky_penalized_order) is for normalization only, ruling R-M3-17) by
/// their corner displacement from that median, and returns the argmin's
/// `idx` — but ONLY when it buys at least `min_gain_px` of corner
/// displacement over the current reference's own. `None` otherwise: no
/// usable candidate, the reference itself not among them, the reference
/// already the argmin, or the gain below the floor.
///
/// Weight ties inside the top-N cut are broken by the lower `idx`, and so
/// are deviation ties among the finalists — [`best_by_weight`](crate::stacking::weights::best_by_weight)'s own
/// star-count tie-break is not expressible here (a candidate carries no
/// star count), and a deterministic answer matters more than matching that
/// rule on an exact tie.
///
/// Only a candidate `allowed` accepts enters the top-N cut (Athenaeum's plan 6b-2 C15). The median and the current
/// reference's deviation still span every usable candidate, because where the set points does not depend on who may win.
pub fn two_pass_pick_among(
    candidates: &[TwoPassCandidate],
    reference_idx: usize,
    diagonal_px: f64,
    min_gain_px: f64,
    allowed: &dyn Fn(usize) -> bool,
) -> Option<usize> {
    if !diagonal_px.is_finite() || diagonal_px <= 0.0 {
        return None;
    }
    let mut usable = two_pass_usable(candidates);
    let median = two_pass_median(&usable)?;
    let reference_px = usable
        .iter()
        .find(|c| c.idx == reference_idx)
        .map(|c| two_pass_deviation(c, median, diagonal_px))?;

    // Plan 6b-2 C15: the median and the reference's own deviation span every
    // usable frame; only an allowed one enters the top-N cut and can win.
    usable.retain(|c| c.idx == reference_idx || allowed(c.idx));
    usable.sort_by(|a, b| b.weight.total_cmp(&a.weight).then(a.idx.cmp(&b.idx)));
    usable.truncate(TWO_PASS_CANDIDATES);

    let best = usable.iter().min_by(|a, b| {
        two_pass_deviation(a, median, diagonal_px)
            .total_cmp(&two_pass_deviation(b, median, diagonal_px))
            .then(a.idx.cmp(&b.idx))
    })?;
    if best.idx == reference_idx {
        return None;
    }
    let best_px = two_pass_deviation(best, median, diagonal_px);
    if reference_px - best_px >= min_gain_px {
        Some(best.idx)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the search over a table: `families[i]` is the family of frame `i`, frames of one family register on each
    /// other, in one framing.
    fn settle(ranking: &[usize], families: &[usize]) -> SettledReference<usize> {
        settle_with(ranking, &vec![true; families.len()], |r, i| families[r] == families[i])
    }

    fn settle_with(ranking: &[usize], could: &[bool], on: impl Fn(usize, usize) -> bool) -> SettledReference<usize> {
        settle_placed(&order(ranking, ranking, could.len()), could, |r, i| (on(r, i) || r == i).then_some(0.0))
    }

    /// The weights fall with the place in the ranking.
    fn order(ranking: &[usize], by_second_image: &[usize], n: usize) -> ReferenceOrder {
        let mut weights = vec![0.0; n];
        ranking.iter().enumerate().for_each(|(k, &i)| weights[i] = 1.0 - k as f64 / (ranking.len() + 1) as f64);
        ReferenceOrder { ranking: ranking.to_vec(), by_second_image: by_second_image.to_vec(), last_resort: Vec::new(), weights }
    }

    /// `at(r, i)` is where frame `i` lies on frame `r`, pixels along x; `None` when it does not register on it.
    fn settle_placed(order: &ReferenceOrder, could: &[bool], at: impl Fn(usize, usize) -> Option<f64>) -> SettledReference<usize> {
        let settled = settle_reference(order, could, |r| {
            let placed = (0..could.len()).map(|i| at(r, i).map(|x| Placement { rotation_deg: 0.0, translation: (x, 0.0) })).collect();
            Ok::<_, std::convert::Infallible>(ReferencePass { placed, diagonal_px: 5000.0, kept: r })
        });
        let settled = settled.unwrap().unwrap();
        assert_eq!(settled.pass.kept, settled.reference, "the pass is the one on the reference");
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
        assert!(s.tries.contains(&(1, 2)) && s.tries.contains(&(2, 2)));
        assert_eq!(s.reference, 1);
    }

    #[test]
    fn a_frame_that_registered_on_a_poor_reference_is_tried_after_the_others_and_can_win() {
        // Registration is not transitive: frame 1 registers on frame 0 and gathers what frames 2 and 3 do not.
        let on = |r: usize, i: usize| (r == 0 && i == 1) || r == 1;
        let s = settle_with(&[0, 1, 2, 3], &[true; 4], on);
        assert_eq!((s.reference, s.registered), (1, 3));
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
        let nothing = |_| Ok::<_, ()>(ReferencePass { placed: vec![], diagonal_px: 1.0, kept: () });
        assert_eq!(settle_reference(&ReferenceOrder::default(), &[true; 3], nothing), Ok(None));
        let stopped = |_| Err::<ReferencePass<()>, _>("stopped");
        assert_eq!(settle_reference(&order(&[0], &[0], 3), &[true; 3], stopped), Err("stopped"));
    }

    /// Issue #163's review: a second image raises a frame's weight, so the jumped frames of a windy night head the
    /// ranking. There are more of them than tries, and none registers on anything.
    #[test]
    fn a_windy_night_of_300_frames_reaches_a_sound_frame() {
        let ranking: Vec<usize> = (0..300).collect();
        let jumped = |i: usize| i < 14;
        let mut by_light: Vec<usize> = (14..300).collect();
        by_light.extend(0..14);
        let at = |r: usize, i: usize| (r == i || !(jumped(r) || jumped(i))).then_some(0.0);
        let s = settle_placed(&order(&ranking, &by_light, 300), &[true; 300], at);
        assert_eq!((s.tries.as_slice(), s.reference, s.registered, s.others), (&[(0, 0), (14, 285)][..], 14, 285, 299));
        // By the ranking alone every try goes to a jumped frame.
        let s = settle_placed(&order(&ranking, &ranking, 300), &[true; 300], at);
        assert_eq!((s.tries.len(), s.reference, s.registered), (MAX_REFERENCE_TRIES, 0, 0));
    }

    #[test]
    fn the_two_orders_take_turns() {
        // Nothing registers: the least second image, the ranking, the least second image, ...
        let s = settle_placed(&order(&[0, 1, 2, 3, 4, 5], &[5, 4, 3, 2, 1, 0], 6), &[true; 6], |r, i| (r == i).then_some(0.0));
        assert_eq!(s.tries.iter().map(|t| t.0).collect::<Vec<_>>(), [0, 5, 1, 4, 2, 3]);
    }

    /// The one sound frame gathers nothing, the jumped ones clear of the floor find each other.
    #[test]
    fn the_last_resort_is_tried_after_the_ranking_and_can_win() {
        let mut order = order(&[0], &[0], 5);
        order.last_resort = vec![1, 2, 3, 4];
        let s = settle_placed(&order, &[true; 5], |r, i| (r == i || (r > 0 && i > 0)).then_some(0.0));
        assert_eq!((s.tries.as_slice(), s.reference, s.registered), (&[(0, 0), (1, 3)][..], 1, 3));
        // A majority on the first keeps it.
        let s = settle_placed(&order, &[true; 5], |_, i| (i < 4).then_some(0.0));
        assert_eq!((s.tries.as_slice(), s.reference), (&[(0, 3)][..], 0));
    }

    /// Frame 0 jumped; frame 1 gathers the rest and points 900 px off them; frames 2 to 6 lie within 6 px of each other.
    fn off_the_others(r: usize, i: usize) -> Option<f64> {
        const X: [f64; 7] = [0.0, 900.0, 6.0, 0.0, 1.0, -1.0, -6.0];
        (r == i || (r > 0 && i > 0)).then(|| X[i] - X[r])
    }

    #[test]
    fn after_a_search_the_best_framed_frame_of_the_family_is_taken() {
        let ranking = [0, 1, 2, 3, 4, 5, 6];
        let s = settle_placed(&order(&ranking, &ranking, 7), &[true; 7], off_the_others);
        // The median x is 0.5, half a pixel from frames 3 and 4: the lower index.
        assert_eq!((s.tries.as_slice(), s.reference, s.registered), (&[(0, 0), (1, 5)][..], 3, 5));
        let f = s.framing.unwrap();
        assert_eq!((f.from, f.to, f.registered, f.taken), (1, 3, 5, true));
        assert_eq!(f.corner_px, (899.5, 0.5));
        assert_eq!(
            s.note(|i| format!("f{i}")).unwrap(),
            "the reference f0 was left: only 0 of the other 6 frames registered on it; f3 was taken, 5 of 6 registered, and it is framed as most of them are"
        );
        // A frame that may not be the reference (it is in no order) is registered and counted, and never picked.
        let ranking = [0, 1, 2, 4, 5, 6];
        let s = settle_placed(&order(&ranking, &ranking, 7), &[true; 7], off_the_others);
        assert_eq!((s.reference, s.registered), (4, 5));
    }

    #[test]
    fn a_pick_on_which_fewer_register_is_refused() {
        let ranking = [0, 1, 2, 3, 4, 5, 6];
        // Frame 3, the best framed one, does not find frame 6.
        let at = |r: usize, i: usize| if (r, i) == (3, 6) { None } else { off_the_others(r, i) };
        let s = settle_placed(&order(&ranking, &ranking, 7), &[true; 7], at);
        assert_eq!((s.reference, s.registered), (1, 5));
        let f = s.framing.unwrap();
        assert_eq!((f.to, f.registered, f.taken), (3, 4, false));
        assert!(s.note(|i| format!("f{i}")).unwrap().ends_with("f1 was taken, 5 of 6 registered"));
    }

    /// ASI183MM_68777: 6 of 13 registered on the first frame, on no other more, and the best framed of them was a frame of
    /// 0.5 % of the group's weight.
    #[test]
    fn a_first_frame_that_no_other_beat_stays_whatever_its_framing() {
        // Frames 1 to 3 find each other, 4 to 6 too, and frame 1 points off the other two.
        let at = |r: usize, i: usize| if (r < 4) == (i < 4) { off_the_others(r, i) } else { None };
        let s = settle_placed(&order(&[1, 2, 3, 4, 5, 6], &[1, 2, 3, 4, 5, 6], 7), &[false, true, true, true, true, true, true], at);
        assert!(s.searched());
        assert_eq!((s.reference, s.registered, s.others, s.framing), (1, 2, 5, None));
        assert!(s.note(|i| format!("f{i}")).unwrap().ends_with("none was better"));
    }

    #[test]
    fn a_first_frame_that_stays_at_once_gets_no_pick_here() {
        // The first frame is 900 px off and gathers everything: the run's own two-pass pick follows, not this one.
        let s = settle_placed(&order(&[1, 2, 3, 4, 5, 6], &[1, 2, 3, 4, 5, 6], 7), &[true; 7], off_the_others);
        assert_eq!((s.reference, s.searched(), s.framing), (1, false, None));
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
        let order = reference_ranking(&m, &w, &[0; 6], &clear, &could, true);
        assert_eq!(order.ranking, [1, 3, 2]);
        assert_eq!(order.by_second_image, [3, 2, 1], "the least second image first, the weight between equals");
        assert_eq!(order.weights, [1.0, 0.06, 0.02, 0.03, 0.04, 0.01]);
        assert!(order.last_resort.is_empty(), "a jumped frame is not tried beside a sound one clear of the floor");
        let none = reference_ranking(&m, &w, &[0; 6], &[false; 6], &could, true);
        assert!(none.ranking.is_empty() && none.by_second_image.is_empty(), "no pick today");
        // Frame 1 jumped too: only jumped frames are clear of the floor. The pick is a sound frame from under it, and the
        // jumped ones clear of it are the last resort.
        let m = [frame(0.3), frame(0.1), frame(0.0), frame(0.0), frame(0.3), frame(0.0)];
        let m: Vec<&FrameMeasurement> = m.iter().collect();
        let order = reference_ranking(&m, &w, &[0; 6], &clear, &could, true);
        assert_eq!((order.ranking.as_slice(), order.last_resort.as_slice()), (&[3, 2][..], &[0, 1][..]));
        assert_eq!(order.frames().collect::<Vec<_>>(), [3, 2, 0, 1]);
        assert_eq!(reference_mask(&m, &clear, &could, true), [false, false, true, true, false, false]);
        // A frame with too few stars to be judged does not lift the floor.
        let mut sparse = frame(0.0);
        sparse.channels[0].judged = 70;
        let few = [m[0], m[1], &sparse, &sparse, m[4], m[5]];
        assert_eq!(reference_mask(&few, &clear, &could, true), [true, true, false, false, false, false]);
        // Every frame that could register jumped: as before, the ones clear of the floor, then the rest.
        let m = vec![m[0]; 6];
        let order = reference_ranking(&m, &w, &[0; 6], &clear, &could, true);
        assert_eq!((order.ranking.as_slice(), order.last_resort.as_slice()), (&[0, 1, 4, 3, 2][..], &[][..]));
    }

    /// [`two_pass_pick_among`] with every candidate allowed.
    fn two_pass_pick(
        candidates: &[TwoPassCandidate],
        reference_idx: usize,
        diagonal_px: f64,
        min_gain_px: f64,
    ) -> Option<usize> {
        two_pass_pick_among(candidates, reference_idx, diagonal_px, min_gain_px, &|_| {
            true
        })
    }

    // ── two-pass registration reference (Athenaeum's M4a Task 4, ruling R-M4a-5) ───────

    /// A deterministic uniform source, so the "N(0, sigma)" spreads below
    /// are the SAME numbers on every machine and every run — a two-pass
    /// test that occasionally flips its verdict would be worse than no
    /// test at all.
    struct Lcg(u64);

    impl Lcg {
        fn uniform(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
        /// Box-Muller, one of the two deviates kept.
        fn normal(&mut self) -> f64 {
            let u1 = self.uniform().max(1e-12);
            let u2 = self.uniform();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }

    const TEST_DIAGONAL_PX: f64 = 7211.102550927978; // hypot(6000, 4000)

    fn cand(idx: usize, weight: f64, rotation_deg: f64, tx: f64, ty: f64) -> TwoPassCandidate {
        TwoPassCandidate {
            idx,
            weight,
            rotation_deg,
            translation: (tx, ty),
        }
    }

    /// The corner displacement, recomputed independently of the shipped
    /// helpers (same formula, written out) so these tests measure the rule
    /// rather than echo the implementation.
    fn deviations(candidates: &[TwoPassCandidate], diagonal_px: f64) -> Vec<(usize, f64)> {
        let usable: Vec<&TwoPassCandidate> = candidates
            .iter()
            .filter(|c| {
                c.weight.is_finite()
                    && c.rotation_deg.is_finite()
                    && c.translation.0.is_finite()
                    && c.translation.1.is_finite()
            })
            .collect();
        let mid = |mut v: Vec<f64>| -> f64 {
            v.sort_by(f64::total_cmp);
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };
        let m_rot = mid(usable.iter().map(|c| c.rotation_deg).collect());
        let m_tx = mid(usable.iter().map(|c| c.translation.0).collect());
        let m_ty = mid(usable.iter().map(|c| c.translation.1).collect());
        usable
            .iter()
            .map(|c| {
                let rot_px =
                    (c.rotation_deg - m_rot) * std::f64::consts::PI / 180.0 * diagonal_px / 2.0;
                let dt =
                    ((c.translation.0 - m_tx).powi(2) + (c.translation.1 - m_ty).powi(2)).sqrt();
                (c.idx, (rot_px * rot_px + dt * dt).sqrt())
            })
            .collect()
    }

    /// 30 frames of a normal set plus a reference that is rotated 0.6 deg
    /// and offset (40, -25) px from them: at 6000x4000 that is ~38 px of
    /// corner displacement from the rotation alone and ~47 px from the
    /// offset, far past the 4 px floor — the pick switches, to the
    /// top-10-by-weight frame closest to the set's median transform.
    #[test]
    fn two_pass_switches_away_from_a_deviating_reference() {
        let mut rng = Lcg(0x5eed_1234);
        let mut candidates = vec![cand(0, 1.0, 0.6, 40.0, -25.0)];
        for i in 1..30usize {
            candidates.push(cand(
                i,
                1.0 - i as f64 * 0.01,
                0.05 * rng.normal(),
                3.0 * rng.normal(),
                3.0 * rng.normal(),
            ));
        }

        let picked = two_pass_pick(&candidates, 0, TEST_DIAGONAL_PX, TWO_PASS_MIN_GAIN_PX)
            .expect("a 0.6 deg / 47 px reference must be re-picked");
        assert_ne!(picked, 0, "the deviating reference must not stay");

        // The weights descend with the index, so the top 10 are 0..=9.
        assert!(
            picked < TWO_PASS_CANDIDATES,
            "picked {picked} is outside the top-{TWO_PASS_CANDIDATES} by weight"
        );

        let d = deviations(&candidates, TEST_DIAGONAL_PX);
        let d_of = |i: usize| d.iter().find(|(k, _)| *k == i).unwrap().1;
        for i in 0..TWO_PASS_CANDIDATES {
            assert!(
                d_of(picked) <= d_of(i) + 1e-12,
                "frame {i} (d={:.4}) is closer to the median than the picked {picked} (d={:.4})",
                d_of(i),
                d_of(picked)
            );
        }
        assert!(
            d_of(0) - d_of(picked) >= TWO_PASS_MIN_GAIN_PX,
            "the switch must buy at least {TWO_PASS_MIN_GAIN_PX} px: {:.3} -> {:.3}",
            d_of(0),
            d_of(picked)
        );

        // The same numbers the run logs as corner_px_before/after.
        let before = two_pass_deviation_px(&candidates, 0, TEST_DIAGONAL_PX).unwrap();
        let after = two_pass_deviation_px(&candidates, picked, TEST_DIAGONAL_PX).unwrap();
        assert!((before - d_of(0)).abs() < 1e-9);
        assert!((after - d_of(picked)).abs() < 1e-9);
    }

    /// The SAME set with a reference that is merely 0.02 deg / (1, 1) px
    /// off the median: the gain is ~2 px, below the 4 px floor, so nothing
    /// moves. Every frame of a normal set sits this close to the median —
    /// switching here would invalidate the whole set's cached registration
    /// for a sub-pixel improvement.
    #[test]
    fn two_pass_keeps_a_reference_whose_gain_is_below_the_floor() {
        let mut rng = Lcg(0x5eed_1234);
        let mut candidates = vec![cand(0, 1.0, 0.02, 1.0, 1.0)];
        for i in 1..30usize {
            candidates.push(cand(
                i,
                1.0 - i as f64 * 0.01,
                0.05 * rng.normal(),
                3.0 * rng.normal(),
                3.0 * rng.normal(),
            ));
        }

        let d = deviations(&candidates, TEST_DIAGONAL_PX);
        let d_ref = d.iter().find(|(k, _)| *k == 0).unwrap().1;
        let d_best = d
            .iter()
            .filter(|(k, _)| *k < TWO_PASS_CANDIDATES)
            .map(|(_, v)| *v)
            .fold(f64::INFINITY, f64::min);
        assert!(
            d_ref - d_best < TWO_PASS_MIN_GAIN_PX,
            "fixture invalid: the gain {:.3} px is already past the floor",
            d_ref - d_best
        );

        assert_eq!(
            two_pass_pick(&candidates, 0, TEST_DIAGONAL_PX, TWO_PASS_MIN_GAIN_PX),
            None
        );
    }

    /// The argmin is taken among the top [`TWO_PASS_CANDIDATES`] by weight
    /// ONLY: frame 10 sits exactly on the median transform (d = 0) but
    /// ranks 11th by weight, so it is never the answer — frame 1, the
    /// lowest-indexed of the nine top-weighted frames 6 px off the median,
    /// is.
    #[test]
    fn two_pass_ignores_a_perfect_frame_outside_the_top_weights() {
        let mut candidates = vec![cand(0, 1.00, 0.6, 40.0, -25.0)];
        // Nine frames at +-6 px, five of them negative so the median tx
        // lands on 0 — where frame 10 (the 11th by weight) sits.
        for i in 1..=9usize {
            let tx = if i <= 5 { -6.0 } else { 6.0 };
            candidates.push(cand(i, 0.99 - i as f64 * 0.01, 0.0, tx, 0.0));
        }
        candidates.push(cand(10, 0.10, 0.0, 0.0, 0.0));

        let d = deviations(&candidates, TEST_DIAGONAL_PX);
        let d_of = |i: usize| d.iter().find(|(k, _)| *k == i).unwrap().1;
        assert!(
            d_of(10) < 1e-12,
            "fixture invalid: frame 10 must sit on the median"
        );
        assert!(
            d.iter().all(|(_, v)| *v >= d_of(10)),
            "fixture invalid: frame 10 must be the global argmin"
        );

        let picked = two_pass_pick(&candidates, 0, TEST_DIAGONAL_PX, TWO_PASS_MIN_GAIN_PX)
            .expect("the reference deviates far past the floor");
        assert_ne!(
            picked, 10,
            "an 11th-ranked frame must not become the reference"
        );
        assert_eq!(picked, 1, "the lowest-indexed top-weighted argmin wins");
    }

    /// A candidate whose fit reported success but whose numbers are not
    /// finite is dropped before the median AND before the ranking — it can
    /// neither poison the median nor be picked, however high its weight.
    #[test]
    fn two_pass_skips_non_finite_candidates() {
        let candidates = vec![
            cand(0, 1.00, 0.6, 40.0, -25.0),
            cand(1, 0.90, 0.0, 0.0, 0.0),
            cand(2, 0.95, f64::NAN, 0.0, 0.0),
            cand(3, 0.80, 0.0, 0.0, 0.0),
            cand(4, 0.70, 0.0, 0.0, 0.0),
            cand(5, 0.96, 0.0, f64::INFINITY, 0.0),
        ];

        let picked = two_pass_pick(&candidates, 0, TEST_DIAGONAL_PX, TWO_PASS_MIN_GAIN_PX)
            .expect("the reference deviates far past the floor");
        assert_eq!(
            picked, 1,
            "the non-finite frames 2 and 5 outrank frame 1 by weight and must still be skipped"
        );
        assert!(two_pass_deviation_px(&candidates, 2, TEST_DIAGONAL_PX).is_none());
        assert!(two_pass_deviation_px(&candidates, 5, TEST_DIAGONAL_PX).is_none());
    }

    /// Degenerate inputs answer honestly rather than picking something: no
    /// candidates at all, a reference that is not among them, and a
    /// non-positive diagonal.
    #[test]
    fn two_pass_refuses_degenerate_inputs() {
        assert_eq!(
            two_pass_pick(&[], 0, TEST_DIAGONAL_PX, TWO_PASS_MIN_GAIN_PX),
            None
        );
        let candidates = vec![cand(1, 0.9, 0.0, 0.0, 0.0), cand(2, 0.8, 0.0, 1.0, 0.0)];
        assert_eq!(
            two_pass_pick(&candidates, 0, TEST_DIAGONAL_PX, TWO_PASS_MIN_GAIN_PX),
            None,
            "a reference that pass 1 never aligned cannot be compared"
        );
        assert_eq!(
            two_pass_pick(&candidates, 1, 0.0, TWO_PASS_MIN_GAIN_PX),
            None,
            "a zero diagonal makes the rotation term meaningless"
        );
    }

    /// Plan 6b-2 C15: the re-pick among WCS candidates. The median still
    /// spans every usable frame; only an allowed frame can win; with nothing
    /// allowed but the reference itself there is no switch.
    #[test]
    fn two_pass_pick_among_never_lets_a_non_candidate_win() {
        let c = |idx: usize, weight: f64, tx: f64| TwoPassCandidate {
            idx,
            weight,
            rotation_deg: 0.0,
            translation: (tx, 0.0),
        };
        // Median translation x = (1 + 2) / 2 = 1.5; deviations 38.5, 1.5, 0.5, 0.5.
        let set = [
            c(0, 1.0, 40.0),
            c(1, 0.9, 0.0),
            c(2, 0.8, 1.0),
            c(3, 0.7, 2.0),
        ];
        assert_eq!(
            two_pass_pick(&set, 0, 100.0, 4.0),
            Some(2),
            "a tie at 0.5 goes to the lower idx"
        );
        assert_eq!(two_pass_pick_among(&set, 0, 100.0, 4.0, &|_| true), Some(2));
        assert_eq!(
            two_pass_pick_among(&set, 0, 100.0, 4.0, &|i| i != 2),
            Some(3)
        );
        assert_eq!(
            two_pass_pick_among(&set, 0, 100.0, 4.0, &|i| i == 1),
            Some(1)
        );
        assert_eq!(two_pass_pick_among(&set, 0, 100.0, 4.0, &|_| false), None);
    }
}
