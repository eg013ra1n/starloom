//! How the pipeline decides that two frame paths are one frame.
//!
//! On Linux and macOS two frame paths are the same frame when they are equal as [`Path`]s: case matters, as it does to
//! those file systems' own lookups. On Windows two frame paths that differ only in letter case (the drive letter
//! included) or in `/` against `\` are the same frame, as the file system itself takes them: a user who types
//! `D:\Lights\L_01.FITS` for one stage and `d:/lights/l_01.fits` for the next names one frame twice, and no stage may
//! refuse the second spelling as a frame it has never seen.
//!
//! Every place that compares or looks up a frame path goes through this module: [`FrameKey`] (the comparable form of a
//! path), [`FrameMap`] and [`FrameSet`] (collections keyed by it), [`same_frame`] and [`same_file`]. A collection keeps
//! the spelling it was first given, so the paths a stage writes to the manifest and to its reports are spelled as the
//! stage that first recorded them spelled them, and a later stage given another spelling of the same frame finds the
//! entry and writes nothing new for it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The comparable form of a frame path: equal keys are one frame. On Windows it is the path folded by
/// [`windows_key`] (an approximation of NTFS's upcase table); elsewhere it is the path itself, so the order of a map keyed by it is the order of a `Path`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FrameKey(Folded);

#[cfg(windows)]
type Folded = String;
#[cfg(not(windows))]
type Folded = PathBuf;

impl FrameKey {
    /// The key of `path`.
    pub fn new(path: &Path) -> FrameKey {
        #[cfg(windows)]
        {
            FrameKey(windows_key(&path.to_string_lossy()))
        }
        #[cfg(not(windows))]
        {
            FrameKey(path.to_path_buf())
        }
    }
}

/// The Windows rule for one path, as text. It is the rule [`FrameKey`] applies on Windows, written over text so every
/// platform can test it:
///
/// - the separators `/` and `\` are one, and runs of them and `.` segments count for nothing;
/// - a verbatim prefix is dropped before anything else: `\\?\D:\Lights\a.fit` is `D:\Lights\a.fit`, and
///   `\\?\UNC\server\share\a.fit` is `\\server\share\a.fit`;
/// - a path that begins with two separators (a network share) keeps that mark, so `\\server\share` is never taken for
///   the relative `server\share`;
/// - every character is folded by [`fold_char`], which approximates the upcase table NTFS compares names with.
pub fn windows_key(path: &str) -> String {
    let path = path.replace('/', "\\");
    let verbatim_share = path.get(..8).is_some_and(|p| p.eq_ignore_ascii_case("\\\\?\\UNC\\"));
    let rest: String = if verbatim_share {
        format!("\\\\{}", &path[8..])
    } else if let Some(r) = path.strip_prefix("\\\\?\\") {
        r.to_string()
    } else {
        path
    };
    // `rest` begins with two separators for a share, whichever prefix it had.
    let mut key = String::with_capacity(rest.len());
    if rest.starts_with("\\\\") && !rest.starts_with("\\\\\\") {
        key.push_str("\\\\");
    }
    let mut first = true;
    for segment in rest.split('\\').filter(|s| !s.is_empty() && *s != ".") {
        if !first {
            key.push('\\');
        }
        first = false;
        key.extend(segment.chars().map(fold_char));
    }
    key
}

/// One character as the Windows rule compares it: its simple uppercase when that is one character, else itself.
///
/// NTFS compares names by an upcase table that maps one character to one character and never changes the length of a
/// name; this approximates it with Unicode's uppercase where that is one-to-one. A character with no one-to-one
/// uppercase stays as it is (`\u{df}` `ß`, whose uppercase is `SS`), and a character that is already upper case stays
/// apart from the letter it lowers to (the Kelvin sign `\u{212a}` is not `k`, `\u{130}` is not `i`). It is an
/// approximation: the table's own version is the file system's.
fn fold_char(c: char) -> char {
    let mut upper = c.to_uppercase();
    match (upper.next(), upper.next()) {
        (Some(u), None) => u,
        _ => c,
    }
}

/// Whether two paths name one frame by the platform's rule ([`FrameKey`]).
pub fn same_frame(a: &Path, b: &Path) -> bool {
    FrameKey::new(a) == FrameKey::new(b)
}

/// Whether two paths name one file: one frame by [`same_frame`], or as the file system resolves them (a symlink, a
/// relative spelling).
pub fn same_file(a: &Path, b: &Path) -> bool {
    same_frame(a, b) || matches!((a.canonicalize(), b.canonicalize()), (Ok(x), Ok(y)) if x == y)
}

/// A map keyed by frame, holding the path as it was first inserted beside each value.
#[derive(Debug, Clone)]
pub struct FrameMap<V>(BTreeMap<FrameKey, (PathBuf, V)>);

impl<V> Default for FrameMap<V> {
    fn default() -> Self {
        FrameMap(BTreeMap::new())
    }
}

impl<V> FrameMap<V> {
    /// An empty map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the value of the frame `path` names. A frame already in the map keeps the spelling it has; the old value is
    /// returned.
    pub fn insert(&mut self, path: PathBuf, value: V) -> Option<V> {
        match self.0.entry(FrameKey::new(&path)) {
            std::collections::btree_map::Entry::Occupied(mut e) => Some(std::mem::replace(&mut e.get_mut().1, value)),
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert((path, value));
                None
            }
        }
    }

    /// The value of the frame `path` names.
    pub fn get(&self, path: &Path) -> Option<&V> {
        self.0.get(&FrameKey::new(path)).map(|(_, v)| v)
    }

    /// Whether the frame `path` names has a value.
    pub fn contains(&self, path: &Path) -> bool {
        self.0.contains_key(&FrameKey::new(path))
    }

    /// The frames and their values, in key order, each with the spelling it was first given.
    pub fn iter(&self) -> impl Iterator<Item = (&PathBuf, &V)> {
        self.0.values().map(|(p, v)| (p, v))
    }

    /// The number of frames.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the map is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// `map[&path]`: the value of the frame `path` names; a frame that is not in the map panics, as `BTreeMap` does.
impl<V, P: AsRef<Path> + ?Sized> std::ops::Index<&P> for FrameMap<V> {
    type Output = V;

    fn index(&self, path: &P) -> &V {
        self.get(path.as_ref()).expect("the frame is in the map")
    }
}

impl<V> Extend<(PathBuf, V)> for FrameMap<V> {
    fn extend<I: IntoIterator<Item = (PathBuf, V)>>(&mut self, iter: I) {
        for (path, value) in iter {
            self.insert(path, value);
        }
    }
}

impl<V> FromIterator<(PathBuf, V)> for FrameMap<V> {
    fn from_iter<I: IntoIterator<Item = (PathBuf, V)>>(iter: I) -> Self {
        let mut map = FrameMap::new();
        map.extend(iter);
        map
    }
}

impl<V> IntoIterator for FrameMap<V> {
    type Item = (PathBuf, V);
    type IntoIter = std::vec::IntoIter<(PathBuf, V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_values().collect::<Vec<_>>().into_iter()
    }
}

/// A set of frames: [`FrameMap`] without values.
#[derive(Debug, Clone, Default)]
pub struct FrameSet(FrameMap<()>);

impl FrameSet {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds the frame `path` names; returns whether it was new.
    pub fn insert(&mut self, path: &Path) -> bool {
        self.0.insert(path.to_path_buf(), ()).is_none()
    }

    /// Whether the frame `path` names is in the set.
    pub fn contains(&self, path: &Path) -> bool {
        self.0.contains(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_windows_rule_folds_case_the_drive_letter_and_the_separators() {
        let key = windows_key(r"D:\Lights\L_01.FITS");
        assert_eq!(key, windows_key("d:/lights/l_01.fits"));
        assert_eq!(key, windows_key(r"d:\\lights\.\L_01.fits"));
        assert_ne!(key, windows_key(r"D:\Lights\L_02.FITS"));
        assert_ne!(key, windows_key(r"E:\Lights\L_01.FITS"));
        assert_ne!(key, windows_key(r"D:\Lights\sub\L_01.FITS"));
        assert_eq!(windows_key("C:/\u{c9}T\u{c9}/a.fit"), windows_key("c:\\\u{e9}t\u{e9}\\A.FIT"));
    }

    #[test]
    fn the_fold_is_a_one_to_one_upcase_not_a_lowercase() {
        // The Kelvin sign is its own upper-case letter: NTFS keeps it apart from `k`.
        assert_ne!(windows_key("a\\\u{212a}.fit"), windows_key("a\\k.fit"));
        assert_ne!(windows_key("a\\\u{212a}.fit"), windows_key("a\\K.fit"));
        assert_eq!(windows_key("a\\k.fit"), windows_key("a\\K.fit"));
        // The dotted capital I is not `i`.
        assert_ne!(windows_key("\u{130}.fit"), windows_key("i.fit"));
        assert_eq!(windows_key("\u{130}.fit"), windows_key("\u{130}.FIT"));
        // `\u{df}` has no one-character upper case, so it stays; `SS` is another name.
        assert_ne!(windows_key("stra\u{df}e.fit"), windows_key("STRASSE.fit"));
        assert_eq!(windows_key("stra\u{df}e.fit"), windows_key("STRA\u{df}E.FIT"));
    }

    #[test]
    fn a_verbatim_prefix_is_dropped_and_a_share_keeps_its_mark() {
        let plain = windows_key(r"D:\Lights\L_01.FITS");
        assert_eq!(plain, windows_key(r"\\?\D:\Lights\L_01.FITS"));
        assert_eq!(plain, windows_key("//?/d:/lights/l_01.fits"));
        let share = windows_key(r"\\server\share\a.fit");
        assert_eq!(share, windows_key(r"\\?\UNC\server\share\a.fit"));
        assert_eq!(share, windows_key(r"\\?\unc\SERVER\Share\A.FIT"));
        assert_eq!(share, windows_key("//server/share/a.fit"));
        // A share is not the relative path of the same segments.
        assert_ne!(share, windows_key(r"server\share\a.fit"));
        assert!(share.starts_with(r"\\SERVER"), "{share}");
    }

    /// The platform's own rule: case counts on Linux and macOS, and does not on Windows.
    #[test]
    fn a_path_in_another_case_is_one_frame_on_windows_only() {
        let upper = Path::new("D:/Lights/L_01.FITS");
        let lower = Path::new("d:/lights/l_01.fits");
        assert_eq!(same_frame(upper, lower), cfg!(windows));
        assert!(same_frame(upper, upper));
        assert!(!same_frame(upper, Path::new("D:/Lights/L_02.FITS")));
        assert_eq!(FrameKey::new(upper) == FrameKey::new(lower), cfg!(windows));
    }

    #[test]
    fn a_map_keeps_the_first_spelling_and_finds_a_frame_by_any_spelling_the_platform_equates() {
        let mut map: FrameMap<u32> = FrameMap::new();
        assert_eq!(map.insert(PathBuf::from("D:/Lights/L_01.FITS"), 1), None);
        assert_eq!(map.insert(PathBuf::from("D:/Lights/L_01.FITS"), 2), Some(1));
        assert_eq!(map.insert(PathBuf::from("d:/lights/l_01.fits"), 3).is_some(), cfg!(windows));
        assert_eq!(map.len(), if cfg!(windows) { 1 } else { 2 });
        assert_eq!(map.get(Path::new("D:/Lights/L_01.FITS")), Some(&if cfg!(windows) { 3 } else { 2 }));
        assert!(map.get(Path::new("d:/lights/l_01.fits")).is_some());
        assert!(map.contains(Path::new("D:/Lights/L_01.FITS")));
        assert!(!map.contains(Path::new("D:/Lights/L_09.FITS")));
        let first = map.iter().next().unwrap().0.clone();
        assert_eq!(first, PathBuf::from("D:/Lights/L_01.FITS"));
        assert!(!map.is_empty());
    }

    #[test]
    fn a_set_says_whether_a_frame_was_new() {
        let mut set = FrameSet::new();
        assert!(set.insert(Path::new("a/L_01.fit")));
        assert!(!set.insert(Path::new("a/L_01.fit")));
        assert!(set.contains(Path::new("a/L_01.fit")));
        assert!(!set.contains(Path::new("a/L_02.fit")));
        assert_eq!(set.insert(Path::new("A/l_01.FIT")), !cfg!(windows));
    }

    #[test]
    fn a_map_iterates_in_path_order_and_collects_from_pairs() {
        let map: FrameMap<u8> =
            [("b/2.fit", 2u8), ("a/1.fit", 1), ("c/3.fit", 3)].into_iter().map(|(p, v)| (PathBuf::from(p), v)).collect();
        let order: Vec<u8> = map.iter().map(|(_, v)| *v).collect();
        assert_eq!(order, [1, 2, 3]);
        let owned: Vec<(PathBuf, u8)> = map.into_iter().collect();
        assert_eq!(owned.len(), 3);
    }

    #[test]
    fn two_spellings_of_one_file_are_the_same_file_when_it_exists() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("L_01.fit");
        std::fs::write(&file, b"x").unwrap();
        let dotted = dir.path().join(".").join("L_01.fit");
        assert!(same_file(&file, &dotted));
        assert!(!same_file(&file, &dir.path().join("L_02.fit")));
    }
}
