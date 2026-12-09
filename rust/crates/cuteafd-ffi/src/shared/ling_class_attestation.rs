//! Additive decode-class query. Legacy load/query ABIs are untouched.
use anyhow::{ensure, Result};
use libloading::Library;
use std::path::Path;

fn check(exl3: bool, expected: &[u32], class: Option<&[u32]>, legacy: &[u32]) -> Result<()> {
    if exl3 {
        ensure!(expected.len() == 8 && expected[0..2] == [1, 1]
            && matches!(&expected[2..5], [1, 0, 0] | [2, 1, 0x41200000])
            && expected[6..8] == [1, 80]
            && class == Some(expected), "Ling EXL3 class symbol is missing or differs");
        ensure!(legacy.len() == 16 && legacy[0] == 2 && legacy[1] == 4096
            && legacy[2] == expected[5] && legacy[3..7] == [512, 80, 8, 2]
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

/// Query only metadata from a trusted immutable library, before any context
/// creation. This does not register or instantiate a native decode bank.
///
/// # Safety
/// The library must be trusted, raw-digest-attested generated code. Loading
/// executable code may run its static constructors. The caller retains
/// immutable package storage and does not use this query as numerical proof.
pub unsafe fn verify_ling_decode_info(path: &Path, exl3: bool, expected: &[u32]) -> Result<()> {
    type Query = unsafe extern "C" fn(*mut u32, u32) -> i32;
    // SAFETY: caller provides trusted immutable generated code; queried
    // functions write only the fixed-sized arrays supplied below.
    let library = unsafe { Library::new(path)? };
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
