//! The prefix cache every generic family shares (PLAN.md "Prefix cache for every family").
//!
//! Keys are raw token ids (`cuteafd_core::prefix::Retention` with a per-family
//! `ReuseRule`). A snapshot is `len` rows of refcounted device pages ([`RefPagePool`]) plus a
//! copied positional "mark" ([`Mark`]: in a device arena, [`MarkArena`], or in pages of the same
//! pool, [`MarkStore::Pool`]) and what follows it ([`After`]).
//! Families plug in through [`PrefixFamily`]; [`PrefixCache`] does lookup, fork, restore,
//! capture, eviction and the pinned host tier (`cuteafd-hostcache`, generalized by
//! [`FamilyLayout::host_layout`], pages identified by a 64-token hash chain).
mod admission;
mod cache;
mod chain;
mod draft;
mod entry;
mod family;
mod marks;
mod pages;
mod points;
mod returns;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod context_tests;

pub use admission::{AdmissionPoll, AdmissionStats, DeferredAdmission};
pub use cache::{Admitted, Captured, EvictableSnapshot, Hit, HostPayload, PrefixCache, PrefixConfig, PrefixError, PrefixStats, SlabReclaimer, SnapshotEntryMeta, Source, UnmarkedTurn};
pub use chain::{content_id, page_chain, CONTENT_CLASS};
pub use cuteafd_core::prefix::{
    canonical_kv_tier_family_id, family_kv_tier_descriptor, family_kv_tier_summary_reason,
    kv_tier_unqualified_warning, FamilyKvTierDescriptor, FamilyKvTierSpec, KvTierBackingSupport,
    KvTierEligibility, KvTierPageKind, OpenPageRows, ReuseRule, SnapshotKind,
    ALL_FAMILY_KV_TIER_DESCRIPTORS, KV_TIER_UNQUALIFIED_AREA,
};
pub use draft::{DraftBinding, DraftPageAttachment, DraftPageError, DraftPageId, DraftPagePool,
    DraftReservation, DraftSnapshot, DRAFT_PAGE_ROWS};
pub use entry::{greedy, victim, After, EntryId, Mark};
pub use family::{
    validate_family_kv_tier_spec, BoxError, CaptureTicket, Eviction, FamilyLayout, LaggedState,
    MarkStore, PageOwners, PrefixFamily, RestoreCandidate, RestoreContext, RestoreFidelity,
    RestorePlan,
};
pub use marks::{ArenaExhausted, MarkArena, MarkSlot};
pub use pages::{Fork, FreedPage, Need, PoolExhausted, RefPagePool, TailCopy};
pub use points::{first_header, plan as plan_points, plan_media as plan_media_points,
    plan_shared as plan_shared_points, PointPlan, PointPolicy, SHARED_START_MIN_TOKENS};
