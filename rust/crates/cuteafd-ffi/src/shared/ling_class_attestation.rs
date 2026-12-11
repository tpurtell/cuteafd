//! Additive decode-class query. Legacy load/query ABIs are untouched.
use anyhow::{ensure, Context, Result};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::{fs::File, io::{self, Seek, SeekFrom}, os::fd::{AsRawFd, FromRawFd}, path::Path};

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

/// Copy the candidate to a private anonymous file, make it permanently
/// immutable, then authenticate precisely the bytes that dlopen would map.
/// The source path never reaches the native loader.
fn verified_snapshot(path: &Path, expected_sha256: &str) -> Result<File> {
    ensure!(expected_sha256.len() == 64 && expected_sha256.bytes().all(|b|
        b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "invalid Ling trusted SHA256");
    let mut source = File::open(path).context("open Ling library candidate")?;
    ensure!(source.metadata()?.is_file(), "Ling library must be a regular file");
    // SAFETY: NUL-terminated static name; flags create a unique private fd.
    let fd = unsafe { libc::memfd_create(c"cuteafd-ling-class".as_ptr(),
        libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
    if fd < 0 { return Err(io::Error::last_os_error()).context("create Ling sealed snapshot"); }
    // SAFETY: memfd_create returned a new owned descriptor, closed by File.
    let mut snapshot = unsafe { File::from_raw_fd(fd) };
    ensure!(io::copy(&mut source, &mut snapshot)? > 0, "empty Ling library snapshot");
    let seals = libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
    // SAFETY: live private fd, F_ADD_SEALS accepts an integer bitmask.
    if unsafe { libc::fcntl(snapshot.as_raw_fd(), libc::F_ADD_SEALS, seals) } < 0 {
        return Err(io::Error::last_os_error()).context("seal Ling library snapshot");
    }
    snapshot.seek(SeekFrom::Start(0))?;
    let mut sha = Sha256::new();
    io::copy(&mut snapshot, &mut sha)?;
    ensure!(format!("{:x}", sha.finalize()) == expected_sha256, "Ling sealed library SHA256 mismatch");
    Ok(snapshot)
}

/// Query metadata only from the exact authenticated sealed bytes; no device
/// context creation. Does not authorize a subsequent runtime path load.
///
/// # Safety
/// The expected digest must come from trusted release provenance. Loading
/// authentic executable code may run constructors; the caller also trusts
/// its dynamic dependency resolution environment. No claim of sandboxing or
/// numerical correctness.
pub unsafe fn verify_ling_decode_info(path: &Path, expected_sha256: &str,
    exl3: bool, expected: &[u32]) -> Result<()> {
    type Query = unsafe extern "C" fn(*mut u32, u32) -> i32;
    if exl3 {
        ensure!(expected.len() == 8 && expected[0..2] == [1, 1]
            && matches!(&expected[2..5], [1, 0, 0] | [2, 1, 0x41200000])
            && [128, 256, 384, 512, 640, 1280].contains(&expected[5])
            && expected[6..8] == [1, 80], "invalid expected Ling EXL3 class descriptor");
    } else {
        check(false, expected, None, expected)?;
    }
    let snapshot = verified_snapshot(path, expected_sha256)?;
    // SAFETY: a private sealed file is held through Library drop; the digest
    // was checked over those exact immutable bytes before loading. The caller
    // trusts the code and dependencies. Static queries write fixed arrays.
    let library = unsafe { Library::new(format!("/proc/self/fd/{}", snapshot.as_raw_fd()))? };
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
    fn authenticated_snapshot_is_sealed_before_any_loader_use() {
        use std::io::{Read, Write};
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("metadata-byte-fixture");
        let bytes = b"non-executable receipt bytes";
        std::fs::write(&path, bytes).unwrap();
        let expected = format!("{:x}", Sha256::digest(bytes));
        assert!(verified_snapshot(&path, &"0".repeat(64)).is_err());
        let mut owned = verified_snapshot(&path, &expected).unwrap();
        let seals = libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
        // SAFETY: live private fd and F_GET_SEALS has no additional argument.
        assert_eq!(unsafe { libc::fcntl(owned.as_raw_fd(), libc::F_GET_SEALS) } & seals, seals);
        owned.seek(SeekFrom::Start(0)).unwrap();
        let mut got = Vec::new();
        owned.read_to_end(&mut got).unwrap();
        assert_eq!(got, bytes);
        assert!(owned.write_all(b"x").is_err());
        assert!(owned.set_len(0).is_err());
    }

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
