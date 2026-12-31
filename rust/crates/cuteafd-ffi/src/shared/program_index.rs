//! Finding the programs of a package's `PROGRAMS.json` by name.
//!
//! The checks of a memory plan ask for the same few hundred programs again for every weight matrix, and the file lists
//! more than ten thousand. A caller with a loop builds one [`ProgramIndex`] ahead of it; one with a single question
//! passes the parsed file, which is then searched from front to back.
use serde_json::Value;
use std::{collections::{hash_map::Entry, HashMap}, ops::Deref};

/// The parsed `PROGRAMS.json`, with or without an index over its programs.
pub trait ProgramManifest {
    fn document(&self) -> &Value;
    /// `None`: the file has no list of programs.
    fn programs(&self) -> Option<ProgramList<'_>>;
    fn lists(&self, name: &str) -> bool { self.programs().is_some_and(|all| all.find(name) != Match::Missing) }
}

/// The programs that a manifest lists.
#[derive(Clone, Copy)]
pub enum ProgramList<'a> {
    Listed(&'a [Value]),
    Indexed(&'a HashMap<&'a str, Match<'a>>),
}

/// What a manifest lists under one name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Match<'a> { Missing, One(&'a Value), Duplicate }

impl<'a> ProgramList<'a> {
    pub fn find(self, name: &str) -> Match<'a> {
        match self {
            Self::Listed(entries) => {
                #[cfg(any(test, feature = "test-support"))]
                SEARCHES.with(|count| count.set(count.get() + 1));
                let mut matches = entries.iter().filter(|entry| entry["name"].as_str() == Some(name));
                match (matches.next(), matches.next()) {
                    (None, _) => Match::Missing,
                    (Some(entry), None) => Match::One(entry),
                    (Some(_), Some(_)) => Match::Duplicate,
                }
            }
            Self::Indexed(index) => index.get(name).copied().unwrap_or(Match::Missing),
        }
    }
}

impl ProgramManifest for Value {
    fn document(&self) -> &Value { self }
    fn programs(&self) -> Option<ProgramList<'_>> { self["programs"].as_array().map(|entries| ProgramList::Listed(entries)) }
}

/// A manifest whose programs are found without a search. It reads like the parsed file itself.
pub struct ProgramIndex<'a> {
    document: &'a Value,
    by_name: Option<HashMap<&'a str, Match<'a>>>,
}

impl<'a> ProgramIndex<'a> {
    pub fn new(document: &'a Value) -> Self {
        let by_name = document["programs"].as_array().map(|entries| {
            let mut by_name = HashMap::with_capacity(entries.len());
            for entry in entries {
                let Some(name) = entry["name"].as_str() else { continue };
                match by_name.entry(name) {
                    Entry::Vacant(slot) => { slot.insert(Match::One(entry)); }
                    Entry::Occupied(mut slot) => { slot.insert(Match::Duplicate); }
                }
            }
            by_name
        });
        Self { document, by_name }
    }
}

impl Deref for ProgramIndex<'_> {
    type Target = Value;
    fn deref(&self) -> &Value { self.document }
}

impl ProgramManifest for ProgramIndex<'_> {
    fn document(&self) -> &Value { self.document }
    fn programs(&self) -> Option<ProgramList<'_>> { self.by_name.as_ref().map(ProgramList::Indexed) }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! { static SEARCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// How often this thread has searched the whole list of a manifest for one name.
#[cfg(any(test, feature = "test-support"))]
pub fn searches() -> usize { SEARCHES.with(std::cell::Cell::get) }

/// Fails if `resolve` searches the list. It takes 0.6 ms in a full export, and a core has hundreds of matrices.
#[cfg(any(test, feature = "test-support"))]
pub fn without_search<T>(resolve: impl FnOnce() -> T) -> T {
    let before = searches();
    let resolved = resolve();
    assert_eq!(searches(), before, "searched the whole program list for a name");
    resolved
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn index_answers_like_the_search() {
        let manifest = json!({"programs": [{"name": "a", "x": 1}, {"name": "b", "x": 2}, {"x": 3}, {"name": "b", "x": 4},
            {"name": "c", "x": 5}, {"name": "b", "x": 6}, {"name": 7}]});
        let index = ProgramIndex::new(&manifest);
        assert_eq!(index["programs"], manifest["programs"]);
        assert!(index.lists("b") && !index.lists("d"));
        let before = searches();
        for name in ["a", "b", "c", "d", ""] {
            assert_eq!(index.programs().unwrap().find(name), manifest.programs().unwrap().find(name), "{name}");
        }
        assert_eq!(searches() - before, 5, "only the plain manifest is searched");
        assert_eq!(index.programs().unwrap().find("a"), Match::One(&manifest["programs"][0]));
        assert_eq!(index.programs().unwrap().find("b"), Match::Duplicate);
        assert_eq!(index.programs().unwrap().find("d"), Match::Missing);
        for none in [json!({}), json!({"programs": {}}), Value::Null] {
            assert!(none.programs().is_none() && ProgramIndex::new(&none).programs().is_none());
        }
    }
}
