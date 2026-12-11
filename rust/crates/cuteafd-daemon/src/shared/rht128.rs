//! Single-arena static device owner for per-layer `RHT_128` sign tables (Item #486, Operator
//! Decision #151, SparkInfer #424/#481).
//!
//! All active rotated layers on a physical device share ONE preplanned immutable device buffer
//! charged under the named owner [`RHT128_SIGN_TABLES_OWNER`] (`"rht128-sign-tables"`,
//! [`RHT128_SIGN_TABLES_TAG`]). Never allocates per-layer GPU buffers, never uses `"other"` scope,
//! and allocates `0` bytes (no device allocation, no staging, no stream) for unrotated plans.
use std::ffi::c_void;

use anyhow::{ensure, Result};
use cuteafd_core::memory_policy::ReserveComponent;
use cuteafd_core::{Rht128Error, Rht128Role, Rht128TablePlan, RHT128_SLICE_ALIGN};
use cuteafd_ffi::CuteafdDeviceBuffer;

use crate::shared::memory::device::{Allocation, Device, Stream};
use crate::shared::memory::{HostAllocation, Tag};

/// Named memory owner for the single per-device RHT_128 sign-table arena.
#[allow(dead_code, reason = "shared RHT_128 sign-table arena consumed by rotated BMS family wiring (#486)")]
pub(crate) use cuteafd_core::RHT128_SIGN_TABLES_OWNER;

/// Immutable allocation ledger tag for the static RHT_128 sign-table arena.
#[allow(dead_code, reason = "shared RHT_128 sign-table arena consumed by rotated BMS family wiring (#486)")]
pub(crate) const RHT128_SIGN_TABLES_TAG: Tag = Tag::tables("shared/rht128-sign-tables");

/// Named transient ledger scope & tag owner for the startup-only pinned H2D upload buffer.
#[allow(dead_code, reason = "shared RHT_128 sign-table arena consumed by rotated BMS family wiring (#486)")]
pub(crate) const RHT128_UPLOAD_SCOPE: &str = "shared/rht128-upload";

/// Immutable allocation ledger tag for the transient load-only pinned H2D upload buffer.
#[allow(dead_code, reason = "shared RHT_128 sign-table arena consumed by rotated BMS family wiring (#486)")]
pub(crate) const RHT128_UPLOAD_TAG: Tag = Tag::staging(RHT128_UPLOAD_SCOPE);

/// Typed errors for RHT_128 static device arena address resolution and sizing invariants.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[allow(dead_code, reason = "shared RHT_128 sign-table arena consumed by rotated BMS family wiring (#486)")]
pub(crate) enum Rht128ArenaError {
    #[error(transparent)]
    Plan(#[from] Rht128Error),
    #[error("RHT_128 sign-table arena base 0x{base:x} is null or not {required}-byte aligned")]
    UnalignedBase { base: u64, required: usize },
    #[error("RHT_128 sign-table device pointer arithmetic overflowed (base=0x{base:x}, offset={offset})")]
    AddressOverflow { base: u64, offset: usize },
    #[error("RHT_128 sign-table arena backing bytes ({actual}) differ from planned bytes ({expected})")]
    BackingExtentMismatch { actual: usize, expected: usize },
}

/// Device pointers for one layer's RHT_128 sign tables inside [`Rht128SignArena`].
///
/// Each active pointer is a non-null device address aligned to [`RHT128_SLICE_ALIGN`] (256 B),
/// strictly satisfying upstream `#481` `Operand(..., align=4)`. Unrotated roles are `None` with
/// `0` bytes (e.g., `k_signs == None` under `i8:i4mr`, or both `None` on unrotated layers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(dead_code, reason = "shared RHT_128 sign-table arena consumed by rotated BMS family wiring (#486)")]
pub(crate) struct Rht128LayerDevicePtrs {
    pub k_signs: Option<u64>,
    pub v_signs: Option<u64>,
    pub k_bytes: usize,
    pub v_bytes: usize,
}

#[allow(dead_code, reason = "shared RHT_128 sign-table arena consumed by rotated BMS family wiring (#486)")]
impl Rht128LayerDevicePtrs {
    /// Raw FFI pointer for `k_signs` (`None` when K is not rotated on this layer).
    pub(crate) const fn k_ptr(self) -> Option<*mut c_void> {
        match self.k_signs {
            Some(addr) => Some(addr as *mut c_void),
            None => None,
        }
    }

    /// Raw FFI pointer for `v_signs` (`None` when V is not rotated on this layer).
    pub(crate) const fn v_ptr(self) -> Option<*mut c_void> {
        match self.v_signs {
            Some(addr) => Some(addr as *mut c_void),
            None => None,
        }
    }

    pub(crate) const fn is_rotated(self) -> bool {
        self.k_signs.is_some() || self.v_signs.is_some()
    }

    pub(crate) fn require_k(self, layer_index: usize) -> Result<u64, Rht128ArenaError> {
        self.k_signs.ok_or(Rht128ArenaError::Plan(Rht128Error::UnrotatedRole {
            layer_index,
            role: Rht128Role::K,
        }))
    }

    pub(crate) fn require_v(self, layer_index: usize) -> Result<u64, Rht128ArenaError> {
        self.v_signs.ok_or(Rht128ArenaError::Plan(Rht128Error::UnrotatedRole {
            layer_index,
            role: Rht128Role::V,
        }))
    }
}

/// Pure-CPU device-address resolver shared by [`Rht128SignArena::layer_ptrs`] and unit tests.
///
/// Validates `layer_index` membership, base-address alignment (when the layer carries at least
/// one rotated role), bounds against `plan.total_bytes()`, and checked `u64` addition.
#[allow(dead_code, reason = "shared RHT_128 sign-table arena consumed by rotated BMS family wiring (#486)")]
pub(crate) fn resolve_layer_ptrs(
    plan: &Rht128TablePlan,
    base_addr: u64,
    layer_index: usize,
) -> Result<Rht128LayerDevicePtrs, Rht128ArenaError> {
    let offsets = plan.layer_offsets(layer_index)?;
    if !offsets.is_rotated() {
        return Ok(Rht128LayerDevicePtrs {
            k_signs: None,
            v_signs: None,
            k_bytes: 0,
            v_bytes: 0,
        });
    }
    if base_addr == 0 || base_addr % (RHT128_SLICE_ALIGN as u64) != 0 {
        return Err(Rht128ArenaError::UnalignedBase {
            base: base_addr,
            required: RHT128_SLICE_ALIGN,
        });
    }

    let resolve_slice = |offset: Option<usize>, bytes: usize| -> Result<Option<u64>, Rht128ArenaError> {
        let Some(offset) = offset else {
            return Ok(None);
        };
        let end = offset
            .checked_add(bytes)
            .ok_or(Rht128ArenaError::AddressOverflow { base: base_addr, offset })?;
        if end > plan.total_bytes() {
            return Err(Rht128ArenaError::BackingExtentMismatch {
                actual: plan.total_bytes(),
                expected: end,
            });
        }
        let offset_u64 = u64::try_from(offset)
            .map_err(|_| Rht128ArenaError::AddressOverflow { base: base_addr, offset })?;
        let ptr = base_addr
            .checked_add(offset_u64)
            .ok_or(Rht128ArenaError::AddressOverflow { base: base_addr, offset })?;
        Ok(Some(ptr))
    };

    Ok(Rht128LayerDevicePtrs {
        k_signs: resolve_slice(offsets.k_offset, offsets.k_bytes)?,
        v_signs: resolve_slice(offsets.v_offset, offsets.v_bytes)?,
        k_bytes: offsets.k_bytes,
        v_bytes: offsets.v_bytes,
    })
}

/// Ensures a borrowed load stream drains before temporary pinned upload staging drops on error.
struct StreamDrainGuard<'s, 'a> {
    stream: &'s Stream<'a>,
    armed: bool,
}

impl Drop for StreamDrainGuard<'_, '_> {
    fn drop(&mut self) {
        if self.armed {
            self.stream.drain_or_abort("rht128 sign-table upload");
        }
    }
}

/// One immutable per-device GPU arena holding every active layer's `RHT_128` sign tables.
///
/// When `plan.total_bytes() == 0` (no rotated layers), `backing` is `None` and zero GPU bytes are
/// allocated. Otherwise a single `Allocation` is allocated once and populated by one single
/// stream-ordered H2D copy of `plan.materialize_host_bytes()`, then drained before temporary
/// upload staging is released.
#[allow(dead_code, reason = "shared RHT_128 sign-table arena consumed by rotated BMS family wiring (#486)")]
pub(crate) struct Rht128SignArena<'a> {
    plan: Rht128TablePlan,
    backing: Option<Allocation<'a>>,
    base_addr: u64,
}

#[allow(dead_code, reason = "shared RHT_128 sign-table arena consumed by rotated BMS family wiring (#486)")]
impl<'a> Rht128SignArena<'a> {
    /// Zero-allocation constructor for unrotated plans (`plan.total_bytes() == 0`).
    pub(crate) fn empty(plan: Rht128TablePlan) -> Result<Self, Rht128ArenaError> {
        if !plan.is_empty() {
            return Err(Rht128ArenaError::BackingExtentMismatch {
                actual: 0,
                expected: plan.total_bytes(),
            });
        }
        Ok(Self {
            plan,
            backing: None,
            base_addr: 0,
        })
    }

    /// Allocate ONE static device buffer on `device` (or 0 bytes if `plan.is_empty()`) and
    /// populate it via a single stream-ordered H2D upload on a dedicated load-only stream.
    pub(crate) fn load(device: Device<'a>, plan: Rht128TablePlan) -> Result<Self> {
        if plan.is_empty() {
            return Ok(Self::empty(plan)?);
        }
        let stream = Stream::new_named(device, RHT128_SIGN_TABLES_OWNER)?;
        let arena = Self::load_on_stream(device, &stream, plan)?;
        stream.destroy()?;
        Ok(arena)
    }

    /// Allocate ONE static device buffer on `device` (or 0 bytes if `plan.is_empty()`) and
    /// populate it via a single stream-ordered H2D upload on `stream`, draining `stream` before
    /// temporary pinned upload staging is freed.
    pub(crate) fn load_on_stream(
        device: Device<'a>,
        stream: &Stream<'a>,
        plan: Rht128TablePlan,
    ) -> Result<Self> {
        if plan.is_empty() {
            return Ok(Self::empty(plan)?);
        }
        ensure!(
            stream.device.id == device.id && std::ptr::eq(stream.device.library, device.library),
            "rht128 sign-table upload stream device mismatch (stream GPU {}, arena GPU {})",
            stream.device.id,
            device.id,
        );

        let total_bytes = plan.total_bytes();
        let allocation = {
            let _scope = cuteafd_ffi::memory_ledger::scope(RHT128_SIGN_TABLES_OWNER);
            let _owner = cuteafd_ffi::memory_ledger::owner(RHT128_SIGN_TABLES_OWNER);
            Allocation::new(device, total_bytes, RHT128_SIGN_TABLES_TAG)?
        };
        if allocation.buffer.bytes != total_bytes {
            return Err(Rht128ArenaError::BackingExtentMismatch {
                actual: allocation.buffer.bytes,
                expected: total_bytes,
            }
            .into());
        }
        let base_addr = allocation.buffer.ptr as u64;
        if base_addr == 0 || base_addr % (RHT128_SLICE_ALIGN as u64) != 0 {
            return Err(Rht128ArenaError::UnalignedBase {
                base: base_addr,
                required: RHT128_SLICE_ALIGN,
            }
            .into());
        }

        let host_bytes = plan.materialize_host_bytes();
        debug_assert_eq!(host_bytes.len(), total_bytes);
        let mut staging = {
            let _upload_scope = cuteafd_ffi::memory_ledger::scope(RHT128_UPLOAD_SCOPE);
            let _upload_owner = cuteafd_ffi::memory_ledger::owner(RHT128_UPLOAD_SCOPE);
            HostAllocation::new(device.library, total_bytes, RHT128_UPLOAD_TAG)?
        };
        staging.bytes_mut().copy_from_slice(&host_bytes);

        let mut guard = StreamDrainGuard { stream, armed: true };
        device.run(|| {
            // SAFETY: `allocation` lives on `device` and `staging` is pinned host memory of exact
            // length `total_bytes`. `guard` and the explicit `stream.drain()` below guarantee the
            // queued single H2D copy finishes before `staging` or `allocation` can be dropped.
            unsafe {
                device.library.copy_host_buffer_h2d_async(
                    allocation.buffer,
                    staging.buffer,
                    total_bytes,
                    stream.raw,
                )
            }
        })?;
        stream.drain()?;
        guard.armed = false;
        drop(guard);
        drop(staging);

        Ok(Self {
            plan,
            backing: Some(allocation),
            base_addr,
        })
    }

    /// Exact device bytes owned by this arena (`0` for unrotated plans).
    pub(crate) const fn bytes(&self) -> usize {
        self.plan.total_bytes()
    }

    /// Whether this arena holds zero device bytes.
    pub(crate) const fn is_empty(&self) -> bool {
        self.plan.is_empty()
    }

    /// Canonical memory-admission owner name (`"rht128-sign-tables"`).
    pub(crate) const fn owner_name(&self) -> &'static str {
        RHT128_SIGN_TABLES_OWNER
    }

    /// Named memory-admission reserve component (`bytes == self.bytes()`, zero margin).
    pub(crate) fn reserve_component(&self) -> ReserveComponent {
        self.plan.owner()
    }

    pub(crate) const fn plan(&self) -> &Rht128TablePlan {
        &self.plan
    }

    /// Underlying physical device buffer (`None` when `self.bytes() == 0`).
    pub(crate) fn buffer(&self) -> Option<CuteafdDeviceBuffer> {
        self.backing.as_ref().map(|allocation| allocation.buffer)
    }

    /// Record this static arena in startup memory receipts (no-op when `self.bytes() == 0`).
    pub(crate) fn inventory(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
    ) -> Result<()> {
        self.inventory_as(inventory, RHT128_SIGN_TABLES_OWNER)
    }

    /// Record this static arena under an explicit family-prefixed receipt name
    /// (no-op when `self.bytes() == 0`).
    pub(crate) fn inventory_as(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        if let Some(backing) = &self.backing {
            backing.inventory(inventory, name)?;
        }
        Ok(())
    }

    /// Resolve per-layer device pointers for `layer_index`.
    ///
    /// Fails closed with [`Rht128ArenaError::Plan`] (`UnknownLayer`) if `layer_index` was not in
    /// the plan, and returns `None` for any unrotated role (e.g., `k_signs: None` on `i8:i4mr`).
    pub(crate) fn layer_ptrs(&self, layer_index: usize) -> Result<Rht128LayerDevicePtrs, Rht128ArenaError> {
        resolve_layer_ptrs(&self.plan, self.base_addr, layer_index)
    }

    /// Resolve a required K sign-table device pointer, failing closed if K is unrotated or unknown.
    pub(crate) fn require_k_ptr(&self, layer_index: usize) -> Result<u64, Rht128ArenaError> {
        self.layer_ptrs(layer_index)?.require_k(layer_index)
    }

    /// Resolve a required V sign-table device pointer, failing closed if V is unrotated or unknown.
    pub(crate) fn require_v_ptr(&self, layer_index: usize) -> Result<u64, Rht128ArenaError> {
        self.layer_ptrs(layer_index)?.require_v(layer_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{rht128_sign_words, GqaBmsKvLayout, Rht128LayerSpec};
    use std::sync::Mutex;

    /// Serializes tests that inspect process-global `memory_ledger` events for RHT_128 tags.
    static RHT128_LEDGER_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn pure_cpu_unrotated_arena_allocates_zero_bytes_and_refuses_unknown_layers() {
        let plan = Rht128TablePlan::from_bms_layers(&[
            (0, None, 128, 128),
            (1, Some(GqaBmsKvLayout::I4m), 128, 128),
            (2, Some(GqaBmsKvLayout::I8I4m), 256, 256),
        ])
        .unwrap();
        let arena = Rht128SignArena::empty(plan).unwrap();
        assert_eq!(arena.bytes(), 0);
        assert!(arena.is_empty());
        assert_eq!(arena.owner_name(), "rht128-sign-tables");
        assert_eq!(arena.reserve_component().name, "rht128-sign-tables");
        assert_eq!(arena.reserve_component().bytes, 0);
        assert!(arena.buffer().is_none());

        for layer in 0..3 {
            let ptrs = arena.layer_ptrs(layer).unwrap();
            assert!(!ptrs.is_rotated());
            assert_eq!(ptrs.k_signs, None);
            assert_eq!(ptrs.v_signs, None);
            assert_eq!(ptrs.k_ptr(), None);
            assert_eq!(ptrs.v_ptr(), None);
            assert_eq!(
                arena.require_k_ptr(layer),
                Err(Rht128ArenaError::Plan(Rht128Error::UnrotatedRole {
                    layer_index: layer,
                    role: Rht128Role::K,
                }))
            );
            assert_eq!(
                arena.require_v_ptr(layer),
                Err(Rht128ArenaError::Plan(Rht128Error::UnrotatedRole {
                    layer_index: layer,
                    role: Rht128Role::V,
                }))
            );
        }
        assert_eq!(
            arena.layer_ptrs(99),
            Err(Rht128ArenaError::Plan(Rht128Error::UnknownLayer { layer_index: 99 }))
        );
    }

    #[test]
    fn empty_constructor_refuses_nonempty_plan_and_offset_math_checks_alignment_and_overflow() {
        let plan = Rht128TablePlan::from_bms_layers(&[
            (0, Some(GqaBmsKvLayout::I4mr), 128, 128),
            (1, Some(GqaBmsKvLayout::I8I4mr), 192, 128),
            (2, None, 128, 128),
        ])
        .unwrap();
        assert_eq!(plan.total_bytes(), 3 * RHT128_SLICE_ALIGN);
        assert_eq!(
            Rht128SignArena::empty(plan.clone()).err(),
            Some(Rht128ArenaError::BackingExtentMismatch {
                actual: 0,
                expected: 3 * RHT128_SLICE_ALIGN,
            })
        );

        // Valid 256B-aligned base address
        let base = 0x7000_0000_0000u64;
        let l0 = resolve_layer_ptrs(&plan, base, 0).unwrap();
        assert_eq!(l0.k_signs, Some(base));
        assert_eq!(l0.v_signs, Some(base + RHT128_SLICE_ALIGN as u64));
        assert_eq!((l0.k_bytes, l0.v_bytes), (16, 16));
        assert_eq!(l0.require_k(0), Ok(base));
        assert_eq!(l0.require_v(0), Ok(base + RHT128_SLICE_ALIGN as u64));

        // i8:i4mr layer: V rotated, K explicitly None + refused by require_k
        let l1 = resolve_layer_ptrs(&plan, base, 1).unwrap();
        assert_eq!(l1.k_signs, None);
        assert_eq!(l1.k_bytes, 0);
        assert_eq!(l1.v_signs, Some(base + 2 * RHT128_SLICE_ALIGN as u64));
        assert_eq!(l1.v_bytes, 16);
        assert_eq!(
            l1.require_k(1),
            Err(Rht128ArenaError::Plan(Rht128Error::UnrotatedRole {
                layer_index: 1,
                role: Rht128Role::K,
            }))
        );

        // Unrotated layer works even with base=0
        let l2 = resolve_layer_ptrs(&plan, 0, 2).unwrap();
        assert!(!l2.is_rotated());

        // Null and unaligned base refused for rotated layers
        for bad_base in [0u64, 4, 16, 128, 0x1004] {
            assert_eq!(
                resolve_layer_ptrs(&plan, bad_base, 0),
                Err(Rht128ArenaError::UnalignedBase {
                    base: bad_base,
                    required: RHT128_SLICE_ALIGN,
                })
            );
        }

        // Address overflow checked cleanly
        let near_max = u64::MAX - (RHT128_SLICE_ALIGN as u64 - 1);
        assert_eq!(near_max % RHT128_SLICE_ALIGN as u64, 0);
        assert_eq!(
            resolve_layer_ptrs(&plan, near_max, 0),
            Err(Rht128ArenaError::AddressOverflow {
                base: near_max,
                offset: RHT128_SLICE_ALIGN,
            })
        );
    }

    #[test]
    fn single_static_arena_allocates_once_uploads_on_stream_and_matches_sign_words() -> Result<()> {
        let _ledger_guard = RHT128_LEDGER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::shared::memory::receipts::Inventory;
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader::placement::planner::{CoordinatorDevices, Lifetime, Phase};

        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };

        // 1. Unrotated plan allocates 0 GPU bytes and creates 0 streams.
        let unrotated_plan = Rht128TablePlan::from_bms_layers(&[
            (0, Some(GqaBmsKvLayout::I4m), 128, 128),
            (1, Some(GqaBmsKvLayout::I8I4m), 256, 256),
        ])?;
        let unrotated_arena = Rht128SignArena::load(device, unrotated_plan)?;
        assert_eq!(unrotated_arena.bytes(), 0);
        assert!(unrotated_arena.buffer().is_none());
        assert_eq!(fixture.events()?.matches('D').count(), 0, "unrotated plan must not allocate");
        drop(unrotated_arena);

        // 2. Multi-layer rotated plan allocates EXACTLY ONE static device arena across all layers.
        let specs = vec![
            Rht128LayerSpec::unrotated(0),
            Rht128LayerSpec::rotated_kv(1, 128, 128),
            Rht128LayerSpec::rotated_v_only(3, 256),
            Rht128LayerSpec::rotated_kv(7, 512, 256),
            Rht128LayerSpec::rotated_kv(63, 256, 256),
        ];
        let plan = Rht128TablePlan::new(&specs)?;
        let expected_host = plan.materialize_host_bytes();
        let arena = Rht128SignArena::load(device, plan.clone())?;

        assert_eq!(arena.bytes(), plan.total_bytes());
        assert_eq!(arena.bytes(), 7 * RHT128_SLICE_ALIGN);
        assert_eq!(arena.owner_name(), "rht128-sign-tables");
        assert_eq!(arena.reserve_component().bytes, arena.bytes() as u64);
        assert_eq!(
            fixture.events()?.matches('D').count(),
            1,
            "all rotated layers must live in exactly one static device arena"
        );

        let buffer = arena.buffer().expect("non-empty arena owns a device buffer");
        assert_eq!(buffer.bytes, arena.bytes());
        assert_eq!(buffer.ptr as usize % RHT128_SLICE_ALIGN, 0);
        assert_eq!(
            cuteafd_ffi::memory_ledger::tag_of(buffer.ptr as usize),
            Some(RHT128_SIGN_TABLES_TAG)
        );

        // Verify inventory receipt records exact single backing under named owner.
        let mut inventory = Inventory::new(
            CoordinatorDevices::new(&[0])?,
            "rht128",
            Lifetime { first: Phase::Load, last: Phase::Growth },
            Category::Tables,
            RHT128_SIGN_TABLES_OWNER,
        );
        arena.inventory(&mut inventory)?;
        assert_eq!(inventory.receipts.len(), 1);
        assert_eq!(inventory.receipts[0].address, buffer.ptr as u64);
        assert_eq!(inventory.receipts[0].allocation.bytes, arena.bytes() as u64);

        // Read back the uploaded arena via a stream-ordered D2H copy and verify bit-exact parity.
        let readback_stream = Stream::new(device)?;
        let mut device_bytes = vec![0xAAu8; arena.bytes()];
        readback_stream.copy_d2h(&mut device_bytes, buffer)?;
        readback_stream.destroy()?;
        assert_eq!(device_bytes, expected_host);

        // Check every layer's resolved device pointer offset and uploaded words.
        let base = buffer.ptr as u64;
        for &(layer, role, dim) in &[
            (1, Rht128Role::K, 128),
            (1, Rht128Role::V, 128),
            (3, Rht128Role::V, 256),
            (7, Rht128Role::K, 512),
            (7, Rht128Role::V, 256),
            (63, Rht128Role::K, 256),
            (63, Rht128Role::V, 256),
        ] {
            let ptrs = arena.layer_ptrs(layer)?;
            let ptr = match role {
                Rht128Role::K => ptrs.require_k(layer)?,
                Rht128Role::V => ptrs.require_v(layer)?,
            };
            assert_eq!(ptr % RHT128_SLICE_ALIGN as u64, 0);
            let off = (ptr - base) as usize;
            let slice_bytes = dim / 8;
            let got_words: Vec<u32> = device_bytes[off..off + slice_bytes]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(got_words, rht128_sign_words(layer, role, dim)?);
        }
        assert!(arena.require_k_ptr(3).is_err(), "v-only layer must refuse K pointer");
        assert!(arena.layer_ptrs(128).is_err(), "unknown layer must fail closed");

        // Also verify `load_on_stream` on a caller-owned stream and refusal on mismatched device.
        let caller_stream = Stream::new(device)?;
        let bms_plan = Rht128TablePlan::from_bms_layers(&[
            (0, Some(GqaBmsKvLayout::I4mr), 256, 256),
            (2, Some(GqaBmsKvLayout::I8I4mr), 192, 128),
        ])?;
        let arena2 = Rht128SignArena::load_on_stream(device, &caller_stream, bms_plan.clone())?;
        assert_eq!(arena2.bytes(), 3 * RHT128_SLICE_ALIGN);
        let mut device_bytes2 = vec![0x55u8; arena2.bytes()];
        caller_stream.copy_d2h(&mut device_bytes2, arena2.buffer().unwrap())?;
        assert_eq!(device_bytes2, bms_plan.materialize_host_bytes());
        assert_eq!(arena2.layer_ptrs(2)?.k_signs, None);
        assert!(arena2.require_k_ptr(2).is_err());
        assert!(arena2.require_v_ptr(2).is_ok());

        let other_device = Device { library: &library, id: 1 };
        assert!(Rht128SignArena::load_on_stream(other_device, &caller_stream, bms_plan).is_err());
        caller_stream.destroy()?;

        // Dropping the arena frees its backing cleanly from memory_ledger.
        let addr = buffer.ptr as usize;
        drop(arena);
        drop(arena2);
        assert_eq!(cuteafd_ffi::memory_ledger::tag_of(addr), None);
        Ok(())
    }

    #[test]
    fn upload_staging_uses_named_ledger_scope_and_leaves_zero_steady_state_bytes() -> Result<()> {
        use cuteafd_ffi::memory_ledger::{self, AllocationAudit, AllocationEvent, Space};

        let _ledger_guard = RHT128_LEDGER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };

        // Even with an enclosing caller scope active, transient upload staging MUST bind strictly
        // to `shared/rht128-upload` and leave 0 B live once upload returns.
        let _outer_scope = memory_ledger::scope("outer-caller-load-scope");

        // 1. Unrotated plans record 0 upload staging events and 0 residual bytes (both `load` and `load_on_stream`).
        let unrotated_plan = Rht128TablePlan::from_bms_layers(&[
            (0, None, 128, 128),
            (1, Some(GqaBmsKvLayout::I4m), 256, 256),
            (2, Some(GqaBmsKvLayout::I8I4m), 256, 256),
        ])?;
        let audit_unrotated = AllocationAudit::begin();
        let unrotated_a = Rht128SignArena::load(device, unrotated_plan.clone())?;
        let caller_stream = Stream::new(device)?;
        let unrotated_b = Rht128SignArena::load_on_stream(device, &caller_stream, unrotated_plan)?;
        let history_unrotated = audit_unrotated.finish();
        assert!(
            history_unrotated.events.iter().all(|event| {
                let rec = match event {
                    AllocationEvent::Allocated(r)
                    | AllocationEvent::Freed(r)
                    | AllocationEvent::Enriched(r)
                    | AllocationEvent::UnobservedRelease(r) => r,
                };
                rec.key.tag != RHT128_UPLOAD_TAG
                    && rec.key.scope != RHT128_UPLOAD_SCOPE
                    && rec.key.tag != RHT128_SIGN_TABLES_TAG
            }),
            "unrotated plans must emit zero upload staging or sign-table ledger events"
        );
        assert_eq!(
            memory_ledger::snapshot().by_scope(Space::Pinned, -1).get(RHT128_UPLOAD_SCOPE),
            None
        );
        drop(unrotated_a);
        drop(unrotated_b);

        // 2. Rotated plan via `load`: transient pinned upload buffer is attributed to
        //    `shared/rht128-upload`, freed before `load` returns, and leaves 0 B steady-state.
        let rotated_plan = Rht128TablePlan::from_bms_layers(&[
            (0, None, 256, 256),
            (3, Some(GqaBmsKvLayout::I4mr), 256, 256),
            (7, Some(GqaBmsKvLayout::I8I4mr), 192, 128),
        ])?;
        let expected_bytes = rotated_plan.total_bytes();
        assert_eq!(expected_bytes, 3 * RHT128_SLICE_ALIGN);

        let audit_load = AllocationAudit::begin();
        let arena = Rht128SignArena::load(device, rotated_plan.clone())?;
        let history_load = audit_load.finish();

        let upload_allocs: Vec<_> = history_load
            .events
            .iter()
            .filter_map(|event| match event {
                AllocationEvent::Allocated(r) if r.key.tag == RHT128_UPLOAD_TAG => Some(*r),
                _ => None,
            })
            .collect();
        let upload_frees: Vec<_> = history_load
            .events
            .iter()
            .filter_map(|event| match event {
                AllocationEvent::Freed(r) if r.key.tag == RHT128_UPLOAD_TAG => Some(*r),
                _ => None,
            })
            .collect();
        assert_eq!(upload_allocs.len(), 1, "expected exactly one transient upload staging alloc");
        assert_eq!(upload_frees.len(), 1, "expected transient upload staging to free before load returns");
        assert_eq!(upload_allocs[0].key.space, Space::Pinned);
        assert_eq!(upload_allocs[0].key.scope, RHT128_UPLOAD_SCOPE);
        assert_eq!(upload_allocs[0].key.owner, Some(RHT128_UPLOAD_SCOPE));
        assert_eq!(upload_allocs[0].key.tag, RHT128_UPLOAD_TAG);
        assert_eq!(upload_allocs[0].bytes, expected_bytes);
        assert_eq!(upload_frees[0].address, upload_allocs[0].address);
        assert_eq!(upload_frees[0].bytes, expected_bytes);
        assert_eq!(upload_frees[0].key.scope, RHT128_UPLOAD_SCOPE);

        // Steady-state after `load` returns (while `arena` is still alive): 0 B in upload scope & owner!
        let live_upload_bytes: usize = history_load
            .final_allocations
            .iter()
            .filter(|r| r.key.scope == RHT128_UPLOAD_SCOPE || r.key.tag == RHT128_UPLOAD_TAG)
            .map(|r| r.bytes)
            .sum();
        assert_eq!(live_upload_bytes, 0, "0 B must remain charged to shared/rht128-upload after load");
        assert_eq!(
            memory_ledger::snapshot().by_scope(Space::Pinned, -1).get(RHT128_UPLOAD_SCOPE),
            None
        );
        assert_eq!(
            memory_ledger::snapshot().by_owner(Space::Pinned, -1).get(RHT128_UPLOAD_SCOPE),
            None
        );

        let backing_addr = arena.buffer().expect("live device arena").ptr as usize;
        let live_device = history_load
            .final_allocations
            .iter()
            .find(|r| r.address == backing_addr)
            .expect("static device arena must remain live in ledger");
        assert_eq!(live_device.key.space, Space::Device);
        assert_eq!(live_device.key.scope, RHT128_SIGN_TABLES_OWNER);
        assert_eq!(live_device.key.owner, Some(RHT128_SIGN_TABLES_OWNER));
        assert_eq!(live_device.key.tag, RHT128_SIGN_TABLES_TAG);
        assert_eq!(live_device.bytes, expected_bytes);
        assert_eq!(
            memory_ledger::snapshot().by_owner(Space::Device, 0).get(RHT128_SIGN_TABLES_OWNER),
            Some(&expected_bytes)
        );

        // 3. Same guarantee for `load_on_stream`.
        let audit_stream = AllocationAudit::begin();
        let arena_stream = Rht128SignArena::load_on_stream(device, &caller_stream, rotated_plan)?;
        let history_stream = audit_stream.finish();
        let stream_upload_allocs: Vec<_> = history_stream
            .events
            .iter()
            .filter_map(|event| match event {
                AllocationEvent::Allocated(r) if r.key.tag == RHT128_UPLOAD_TAG => Some(*r),
                _ => None,
            })
            .collect();
        let stream_upload_frees: Vec<_> = history_stream
            .events
            .iter()
            .filter_map(|event| match event {
                AllocationEvent::Freed(r) if r.key.tag == RHT128_UPLOAD_TAG => Some(*r),
                _ => None,
            })
            .collect();
        assert_eq!(stream_upload_allocs.len(), 1);
        assert_eq!(stream_upload_frees.len(), 1);
        assert_eq!(stream_upload_allocs[0].key.scope, RHT128_UPLOAD_SCOPE);
        assert_eq!(stream_upload_allocs[0].bytes, expected_bytes);
        assert_eq!(stream_upload_frees[0].address, stream_upload_allocs[0].address);
        assert_eq!(
            memory_ledger::snapshot().by_scope(Space::Pinned, -1).get(RHT128_UPLOAD_SCOPE),
            None
        );

        caller_stream.destroy()?;
        drop(arena_stream);
        drop(arena);
        Ok(())
    }
}
