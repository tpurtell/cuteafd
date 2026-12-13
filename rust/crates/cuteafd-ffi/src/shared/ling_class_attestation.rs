//! Additive Ling routed-class query. Legacy load/query ABIs are untouched.
use super::sealed_library::SealedLibrary;
use anyhow::{ensure, Result};

fn check_exl3_descriptor(expected: &[u32]) -> Result<()> {
    ensure!(expected.len() == 8 && expected[0..2] == [1, 1]
        && matches!(&expected[2..5], [1, 0, 0] | [2, 1, 0x41200000])
        && [128, 256, 384, 512, 640, 1280].contains(&expected[5])
        && matches!(&expected[6..8], [1, 80] | [0, 2752]), "invalid expected Ling EXL3 class descriptor");
    Ok(())
}

fn check(exl3: bool, expected: &[u32], class: Option<&[u32]>, legacy: &[u32]) -> Result<()> {
    if exl3 {
        check_exl3_descriptor(expected)?;
        ensure!(class == Some(expected), "Ling EXL3 class symbol is missing or differs");
        ensure!(legacy.len() == 16 && legacy[0] == 2 && legacy[1] == 4096
            && legacy[2] == expected[5] && legacy[3..7] == [512, expected[7], 8, 2]
            && legacy[7..11].iter().all(|n| (1..=64).contains(n))
            && legacy[11..16] == [4, 5, 0, 0, 2], "Ling EXL3 legacy info disagrees with class");
    } else {
        ensure!(expected.len() == 20 && expected == legacy && class.is_none()
            && matches!(expected[0], 0x01060107 | 0x01020107)
            && expected[1] == 4096 && expected[3..6] == [512, 8, 1280]
            && expected[9..11] == [1, 64] && expected[11..18] == [0; 7]
            && expected[18..20] == [0x3f800000, 0]
            && match expected[0] { 0x01060107 => expected[8] == 0,
                _ => expected[8] == 0x41200000 },
            "Ling FP8 native info disagrees with class");
    }
    Ok(())
}

/// Static class query on the exact sealed image that later executes; no device
/// context creation. Proves the class contract only, not numerical correctness.
///
/// # Safety
/// `library` must have been opened from trusted release provenance; the static
/// query entry points must implement the documented fixed-size word ABI.
pub unsafe fn verify_ling_decode_info(library: &SealedLibrary, exl3: bool, expected: &[u32]) -> Result<()> {
    type Query = unsafe extern "C" fn(*mut u32, u32) -> i32;
    if exl3 {
        check_exl3_descriptor(expected)?;
    } else {
        check(false, expected, None, expected)?;
    }
    let library = library.library();
    // SAFETY: the caller trusts the sealed image's static ABI; the queries
    // write at most the fixed array lengths passed and do no device work.
    if exl3 {
        let query = unsafe { *library.get::<Query>(b"cuteafd_exl3_class_info_v1")? };
        let legacy_query = unsafe { *library.get::<Query>(b"cuteafd_exl3_info")? };
        let (mut class, mut legacy) = ([0u32; 8], [0u32; 16]);
        ensure!(unsafe { query(class.as_mut_ptr(), 8) == 0
            && legacy_query(legacy.as_mut_ptr(), 16) == 0 }, "Ling EXL3 class metadata query failed");
        check(true, expected, Some(&class), &legacy)
    } else {
        let query = unsafe { *library.get::<Query>(b"cuteafd_fp8moe_info")? };
        let mut legacy = [0u32; 20];
        ensure!(unsafe { query(legacy.as_mut_ptr(), 20) } == 0, "Ling FP8 metadata query failed");
        check(false, expected, None, &legacy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ling_static_queries_refuse_missing_wrong_and_legacy_aliases() {
        let once = [1, 1, 1, 0, 0, 384, 1, 80];
        let post = [1, 1, 2, 1, 0x41200000, 384, 1, 80];
        let legacy = [2, 4096, 384, 512, 80, 8, 2, 16, 4, 4, 2, 4, 5, 0, 0, 2];
        check(true, &once, Some(&once), &legacy).unwrap();
        check(true, &post, Some(&post), &legacy).unwrap();
        let mut wide = post;
        wide[6..8].copy_from_slice(&[0, 2752]);
        let mut wide_legacy = legacy;
        wide_legacy[4] = 2752;
        check(true, &wide, Some(&wide), &wide_legacy).unwrap();
        assert!(check(true, &wide, Some(&wide), &legacy).is_err());
        assert!(check(true, &post, Some(&wide), &wide_legacy).is_err());
        wide[6] = 1;
        assert!(check(true, &wide, Some(&wide), &wide_legacy).is_err());
        assert!(check(true, &once, None, &legacy).is_err());
        assert!(check(true, &once, Some(&post), &legacy).is_err());
        for (slot, value) in [(2, 512), (4, 128), (11, 3), (15, 4)] {
            let mut bad = legacy;
            bad[slot] = value;
            assert!(check(true, &once, Some(&once), &bad).is_err());
        }
        let mut fp8 = [0x01060107, 4096, 384, 512, 8, 1280, 3, 7, 0, 1, 64, 0, 0, 0, 0, 0, 0, 0, 0x3f800000, 0];
        check(false, &fp8, None, &fp8).unwrap();
        for (slot, value) in [(0, 0x01020107), (8, 0x80000000), (2, 512), (6, 4), (7, 1), (10, 80)] {
            let mut bad = fp8;
            bad[slot] = value;
            assert!(check(false, &fp8, None, &bad).is_err());
        }
        fp8[0] = 0x01020107;
        assert!(check(false, &fp8, None, &fp8).is_err()); // byte2+zero legacy is not once0
        fp8[8] = 0x41200000;
        check(false, &fp8, None, &fp8).unwrap();
    }
}
