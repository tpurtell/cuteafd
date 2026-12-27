//! Private build integration of the prewarmed fused selector with real index waves.
use super::*;
#[cfg(test)]
use cuteafd_ffi::v41_selection::Module;
use cuteafd_ffi::v41_selection::{Binding, Mode, Plan};

/// Call only on prefill storage. A single follower launch plus the upload
/// falls below graph admission's three-node minimum. Keep the existing
/// graph for that shape, including its first eager invocation.
pub(super) fn eligible(
    width: usize,
    tiles: usize,
    follower: bool,
    audit: bool,
    forced_eager: bool,
    groups: usize,
) -> bool {
    !audit
        && !causal_only(width, tiles, follower, false)
        && (!follower || forced_eager || groups > 1)
}

#[test]
fn prefill_preserves_audits_causal_bypass_and_follower_graphs() {
    for eager in [false, true] {
        assert!(!eligible(512, 1, false, false, eager, 1));
        assert!(!eligible(1024, 1, false, true, eager, 1));
        assert!(eligible(1024, 1, false, false, eager, 1));
        assert!(eligible(WIDTH, 2, false, false, eager, 1));
        assert_eq!(eligible(WIDTH, 2, true, false, eager, 1), eager);
        assert!(eligible(WIDTH, 2, true, false, eager, 2));
        assert!(!eligible(WIDTH, 2, true, true, eager, 2));
    }
}

fn window(
    mut b: CuteafdDeviceBuffer,
    group: &ScoreGroup,
    pitch: usize,
) -> Result<CuteafdDeviceBuffer> {
    let offset = group
        .offset
        .checked_mul(pitch)
        .context("index offset overflow")?;
    let bytes = group
        .rows
        .checked_mul(pitch)
        .context("index extent overflow")?;
    ensure!(
        !b.ptr.is_null() && offset <= b.bytes && bytes <= b.bytes - offset,
        "selection group exceeds row plane"
    );
    b.ptr = b.ptr.cast::<u8>().wrapping_add(offset).cast();
    b.bytes = bytes;
    Ok(b)
}

fn plan(
    query: &IndexQueryGeometry,
    p: IndexScoreGeometry,
    group: &ScoreGroup,
    shared: Option<CuteafdDeviceBuffer>,
    width: usize,
    follower: bool,
    buffer: impl Fn(usize) -> CuteafdDeviceBuffer,
) -> Result<Plan> {
    ensure!(group.binding == p.binding(), "score group owner differs");
    ensure!(
        p.pool_rows.bytes > 0 && p.pool_rows.bytes % 8 == 0 && p.packed.bytes % 64 == 0,
        "invalid fused pool extent"
    );
    let slots = p.pool_rows.bytes / 8;
    ensure!(
        p.pool_pages.bytes % (slots * 4) == 0,
        "invalid fused page table"
    );
    let mode = if follower {
        ensure!(
            query.layer > 20 && width == WIDTH,
            "invalid follower geometry"
        );
        Mode::Follower
    } else if query.layer == 20 {
        Mode::Source
    } else {
        Mode::Tokens
    };
    let blocks = match mode {
        Mode::Source => window(buffer(12), group, 8192)?,
        Mode::Follower => window(
            shared.context("missing retained source blocks")?,
            group,
            8192,
        )?,
        Mode::Tokens => CuteafdDeviceBuffer::default(),
    };
    // Group launches are ordered on one writer stream. Bases and packed
    // scratch start at offset zero. Only the retained planes are windowed.
    let bases = if follower {
        CuteafdDeviceBuffer::default()
    } else {
        buffer(2)
    };
    let packed = if mode == Mode::Source {
        buffer(4)
    } else {
        CuteafdDeviceBuffer::default()
    };
    Ok(Plan {
        mode,
        rows: group.rows.try_into()?,
        width: width.try_into()?,
        slots: slots.try_into()?,
        stride: (p.pool_pages.bytes / (slots * 4)).try_into()?,
        capacity: (p.packed.bytes / 64).try_into()?,
        proposal_capacity: p.capacity.try_into()?,
        q: window(query.packed, group, 2048)?,
        qs: window(query.scales, group, 128)?,
        weights: window(query.head_weights, group, 64)?,
        keys: p.packed,
        ks: p.scales,
        pages: p.pool_pages,
        lengths: p.pool_rows,
        metadata: window(buffer(0), group, 48)?,
        proposals: p.proposal_packed,
        ps: p.proposal_scales,
        tokens: window(buffer(9), group, 2048)?,
        blocks,
        bases,
        packed,
    })
}

impl IndexSelectionWave<'_> {
    pub(super) unsafe fn enqueue_fused(
        &self,
        binding: &Binding<'_>,
        query: &IndexQueryGeometry,
        sources: &[IndexScoreGeometry],
        groups: &[ScoreGroup],
        shared: Option<CuteafdDeviceBuffer>,
        rows: usize,
        tiles: usize,
        width: usize,
        follower: bool,
        stream: *mut c_void,
    ) -> Result<()> {
        let width = if follower {
            WIDTH
        } else {
            width.checked_mul(tiles).context("index width overflow")?
        };
        ensure!(
            query.layer != 20 || self.storage.retained_blocks,
            "L20 requires retained block storage"
        );
        let mut end = 0;
        for group in groups {
            ensure!(
                group.offset == end && group.rows > 0 && group.rows <= rows - end,
                "invalid fused group range"
            );
            end += group.rows;
            let p = *sources
                .get(group.request)
                .context("missing fused source owner")?;
            let descriptor = plan(query, p, group, shared, width, follower, |i| self.b(i))?;
            // SAFETY: enqueue holds the validated leases and scratch guard.
            // Native checks extents and aliases before launching each group.
            unsafe { binding.launch(&descriptor, stream)? };
            static FIRST: [std::sync::Once; 3] = [const { std::sync::Once::new() }; 3];
            FIRST[descriptor.mode as usize].call_once(|| {
                tracing::info!(mode = ?descriptor.mode, "private Top-512 enqueue");
            });
        }
        ensure!(end == rows, "incomplete fused score group coverage");
        Ok(())
    }
}

#[test]
fn grouped_windows_reuse_admitted_planes() -> Result<()> {
    check_windows(None)
}

#[test]
#[ignore = "requires matching private selector DSO and its runtime, no GPU"]
fn grouped_windows_pass_native_abi() -> Result<()> {
    let path = std::env::var_os("CUTEAFD_V41_SELECTION_TEST_LIB")
        .context("missing test selector library")?;
    // SAFETY: the private test job verifies and retains the matching DSO.
    let module = unsafe { Module::load(path.as_ref())? };
    check_windows(Some(&module))
}

#[cfg(test)]
fn check_windows(module: Option<&Module>) -> Result<()> {
    // Use distinct live host spans for descriptor checks only. Never launch
    // a kernel with these pointers, or allocate a second device workspace.
    let (reserve, unit) = (48, 16);
    let mut spans = Vec::new();
    let mut allocate = |bytes: usize| {
        let mut span = Vec::<u64>::with_capacity(bytes.div_ceil(8));
        let ptr = span.as_mut_ptr().cast();
        spans.push(span);
        CuteafdDeviceBuffer {
            ptr,
            bytes,
            device_id: 0,
            flags: 0,
        }
    };
    let mut sizes = IndexSelectionWave::sizes(unit)?;
    sizes[9] = reserve * 2048;
    sizes[12] = reserve * 8192;
    assert_eq!(
        sizes.iter().sum::<usize>(),
        IndexSelectionWave::storage_bytes(reserve, unit)?
    );
    let planes = sizes.map(&mut allocate);
    let follower_tokens = allocate(sizes[9]);
    assert_eq!(
        IndexSelectionWave::follower_storage_bytes(reserve, unit)?,
        follower_tokens.bytes + unit * 8192
    );
    let rows = RowWindow::rows(16..29);
    let source = |i| selection_view(&rows, true, i, planes[i]);
    let reindex = |i| {
        if i == 9 {
            selection_view(&rows, false, i, follower_tokens)
        } else {
            assert_ne!(i, 12);
            planes[i]
        }
    };
    let mut query = IndexQueryGeometry {
        layer: 20,
        packed: allocate(13 * 2048),
        scales: allocate(13 * 128),
        head_weights: allocate(13 * 64),
    };
    let input = IndexScoreGeometry {
        packed: allocate(512 * 64),
        scales: allocate(512 * 4),
        pool_pages: allocate(2 * 128 * 4),
        pool_rows: allocate(2 * 8),
        proposal_packed: allocate(unit * 64),
        proposal_scales: allocate(unit * 4),
        capacity: unit,
    };
    let other = IndexScoreGeometry {
        proposal_packed: allocate(unit * 64),
        ..input
    };
    let mut groups = Vec::new();
    extend_score_groups(&mut groups, 0, 5, input.binding());
    extend_score_groups(&mut groups, 1, 8, other.binding());
    let first = plan(&query, input, &groups[0], None, 2 * WIDTH, false, source)?;
    let mut last = plan(&query, other, &groups[1], None, 2 * WIDTH, false, source)?;
    assert_eq!(last.mode, Mode::Source);
    assert_eq!(last.tokens.ptr as usize, planes[9].ptr as usize + 21 * 2048);
    assert_eq!(
        last.blocks.ptr as usize,
        planes[12].ptr as usize + 21 * 8192
    );
    assert_eq!(last.metadata.ptr as usize, planes[0].ptr as usize + 5 * 48);
    assert_eq!(last.q.ptr as usize, query.packed.ptr as usize + 5 * 2048);
    assert_eq!(last.bases.ptr, first.bases.ptr);
    assert_eq!(last.packed.ptr, first.packed.ptr);
    assert_eq!(last.packed.ptr, planes[4].ptr);
    assert!(plan(&query, input, &groups[1], None, WIDTH, false, source).is_err());
    query.layer = 24;
    let follower = plan(
        &query,
        other,
        &groups[1],
        Some(source(12)),
        WIDTH,
        true,
        reindex,
    )?;
    assert_eq!(follower.mode, Mode::Follower);
    assert_eq!(follower.blocks.ptr, last.blocks.ptr);
    assert_eq!(
        follower.tokens.ptr as usize,
        follower_tokens.ptr as usize + 21 * 2048
    );
    assert!(plan(&query, other, &groups[1], None, WIDTH, true, reindex).is_err());
    let tokens = plan(&query, other, &groups[1], None, 1024, false, reindex)?;
    assert_eq!(tokens.mode, Mode::Tokens);
    if let Some(module) = module {
        for view in [&first, &last, &follower, &tokens] {
            module.validate(view)?;
        }
        last.packed.bytes = 8 * 10240 - 1;
        assert!(module.validate(&last).is_err());
        last.packed = first.packed;
        last.tokens.ptr = last.blocks.ptr;
        assert!(module.validate(&last).is_err());
    }
    query.packed.bytes -= 1;
    assert!(plan(&query, other, &groups[1], None, WIDTH, false, reindex).is_err());
    Ok(())
}
