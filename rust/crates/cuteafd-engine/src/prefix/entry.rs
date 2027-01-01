//! A retained snapshot on the device and what follows it.
use super::marks::MarkSlot;
use cuteafd_core::prefix::SnapshotKind;
use cuteafd_hostcache::cache::StoreTicket;
use std::sync::Arc;

pub type EntryId = u64;

/// What follows a snapshot: the first token after an exact-length restore needs no forward
/// (every generic engine needs at least one row to prefill). `greedy` is the argmax where it is
/// known; `logits` the last row, so a sampled request is served too.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct After {
    pub greedy: Option<u32>,
    pub logits: Option<Arc<[f32]>>,
}

impl After {
    /// From the row that follows the snapshot: its argmax (lowest index of the largest non-NaN
    /// value, 0 when every value is NaN) and, with `keep`, the row itself.
    pub fn from_logits(logits: &[f32], keep: bool) -> Self {
        Self { greedy: Some(greedy(logits)), logits: keep.then(|| Arc::from(logits)) }
    }
    /// Whether a request resuming exactly at the snapshot gets its first token without a forward.
    pub fn serves(&self, sampled: bool) -> bool {
        if sampled { self.logits.is_some() } else { self.greedy.is_some() || self.logits.is_some() }
    }
    pub fn host_bytes(&self) -> usize {
        self.logits.as_ref().map_or(0, |l| l.len() * 4)
    }
}

pub fn greedy(logits: &[f32]) -> u32 {
    let mut best: Option<(f32, usize)> = None;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_nan() && best.is_none_or(|(b, _)| v > b) {
            best = Some((v, i));
        }
    }
    best.map_or(0, |(_, i)| i as u32)
}

/// Where a snapshot's positional mark lives ([`super::MarkStore`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mark {
    /// A slot of the family's device arena.
    Slot(MarkSlot),
    /// Pool pages the snapshot owns alone (never shared), in ascending order, which is the
    /// order the family lays the mark out in.
    Pages(Vec<u32>),
}

/// A device snapshot: `tokens.len()` rows of `pages` (every page immutable: full pages are
/// shared with their writer, the partial tail is the entry's own copy), its mark and the
/// family's metadata for it.
pub(crate) struct Entry<M> {
    pub session: Option<String>,
    pub tokens: Vec<u32>,
    pub media: Vec<cuteafd_core::MediaSpan>,
    pub kind: SnapshotKind,
    pub pages: Vec<u32>,
    /// Lazily shared by every vaulted suffix anchored here. These identities never pin pages.
    pub resident_ids: std::sync::OnceLock<std::sync::Arc<[cuteafd_hostcache::snapshot::DevicePageId]>>,
    pub mark: Option<Mark>,
    pub after: After,
    pub meta: M,
    /// First row whose state may differ from an exact prefill (an approximate replay's taint
    /// row, inherited by descendants); positional state is then approximate throughout.
    pub approximate_from: Option<usize>,
    pub draft: Option<super::DraftPageAttachment>,
    pub last_use: u64,
    pub order: Order,
    /// The host tier's write-behind copy, when one was issued.
    pub ticket: Option<StoreTicket>,
    /// Host-only mark; if the host evicts this key, restoring it is a cache miss.
    pub host_mark: Option<cuteafd_hostcache::snapshot::Key>,
    /// True once this entry's pages have landed cleanly on the host tier (so elastic VMM
    /// pressure evicts host-mirrored prefix entries ahead of idle sidecars and device-only
    /// prefix entries).
    pub host_mirrored: bool,
    /// The family's identity when the snapshot was captured: its bytes restore only into a
    /// family of the same identity, on the device and from the host.
    pub identity: cuteafd_core::PrefixIdentity,
}

/// What the marks of one conversation say about each other, for the time when marks run out.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Order {
    /// Spare while this snapshot is retained: the newer prompt of its conversation, or the better one of its pair.
    pub yields_to: Option<EntryId>,
    /// It yields to a newer prompt, not to the other one of its pair.
    pub older_turn: bool,
    /// When it was stored or a request last resumed from it. Unknown for a copy from the host of a snapshot long gone.
    pub since: Option<u64>,
    /// The longest it lay idle before a request resumed from it, until a prompt that goes on from it is stored. `None`:
    /// no request did.
    pub idle: Option<u64>,
    /// A later prompt went on from here.
    pub continued: bool,
    /// Exact ancestor resumes whose request continued past this snapshot (`tokens.len() > self.len()`).
    /// Reaching 2 promotes the snapshot to `shared` even for intermediate points (`!ends_prompt()`)
    /// and before concurrent continuations finish capturing.
    pub continues: u32,
    /// More than one did (a system prompt, a fork, an edited message): never spare for being an older turn.
    pub shared: bool,
    /// The request of this prompt snapshot resumed from an answer, so the next one probably does too.
    pub after_answer: bool,
    /// The earlier copy of the same snapshot, until the marks that yield to it know this one.
    pub replaces: Option<EntryId>,
}

impl<M> Entry<M> {
    /// A request resumed from it at `clock`. `continued` is true when an exact ancestor restore
    /// continues past this snapshot (`tokens.len() > self.len()`).
    pub fn resumed(&mut self, clock: u64, continued: bool) {
        if let Some(since) = self.order.since.replace(clock) { self.order.idle = self.order.idle.max(Some(clock - since)); }
        if continued {
            self.order.continues = self.order.continues.saturating_add(1);
            if self.order.continues >= 2 {
                self.order.shared = true;
                self.order.yields_to = None;
            }
        }
    }
    /// The end of a request's prompt. A point inside one, or a cancelled prefill, has nothing that follows it.
    pub fn ends_prompt(&self) -> bool {
        self.kind == SnapshotKind::Prompt && self.after.serves(false)
    }
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    /// The pool pages of a pool-page mark (none for an arena slot).
    pub fn mark_pages(&self) -> &[u32] {
        match &self.mark {
            Some(Mark::Pages(pages)) => pages,
            _ => &[],
        }
    }
}

/// Which snapshot the device evicts next: least recently used; at equal use a prompt snapshot
/// before a turn snapshot (a prompt snapshot shares its pages with its conversation's turn, so
/// evicting it first frees its mark and keeps the longer state); then the oldest id.
/// hughmadden/glm53f-afd `victim`: prompts-before-turns deleted fresh prompt snapshots under page
/// pressure and made retries prefill from cold.
pub fn victim(entries: impl Iterator<Item = (EntryId, SnapshotKind, u64)>) -> Option<EntryId> {
    entries.min_by_key(|&(id, kind, last)| (last, kind == SnapshotKind::Turn, id)).map(|(id, _, _)| id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn victim_is_least_recent_then_prompt_first() {
        use SnapshotKind::*;
        assert_eq!(victim([(1, Turn, 3), (2, Prompt, 9), (3, Turn, 10)].into_iter()), Some(1));
        assert_eq!(victim([(1, Turn, 5), (2, Prompt, 5)].into_iter()), Some(2));
        assert_eq!(victim(std::iter::empty()), None);
    }

    #[test]
    fn after_serves_greedy_and_sampled_requests() {
        let after = After::from_logits(&[0.5, f32::NAN, 2.0, 2.0], false);
        assert_eq!(after.greedy, Some(2));
        assert!(after.serves(false) && !after.serves(true));
        assert!(After::from_logits(&[1.0], true).serves(true));
        assert!(!After::default().serves(false));
        assert_eq!(greedy(&[f32::NAN, f32::NAN]), 0);
    }
}
