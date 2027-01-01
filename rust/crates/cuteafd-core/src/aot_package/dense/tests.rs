use super::*;
use serde_json::json;

const NAME: &str = "dense_trellis_k6_trellis_glimmer_q_fitq_q4k6";
const SOURCE: &str = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
const METADATA: &[u8] = br#"{"schema":1,"capability":[12,0],"programs":[{
    "name":"dense_trellis_k6_trellis_glimmer_q_fitq_q4k6",
    "family":"dense_trellis_k6","capacity_rows":64
}]}"#;

fn request(metadata: &[u8]) -> DenseObjectRequest<'_> {
    DenseObjectRequest {
        source_key: SOURCE,
        python: Path::new("/nonexistent/python"),
        tools: Path::new("."),
        metadata,
        program: NAME,
        build_args: &[],
    }
}

#[test]
fn identity_is_per_program_and_rejects_conflicting_options() -> io::Result<()> {
    let original = request(METADATA).identity()?;
    let mut union = json!({"capability":[12,0],"schema":1,"programs":[
        {"name":"other"},
        {"capacity_rows":64,"family":"dense_trellis_k6","name":NAME}
    ]});
    let selectors = ["--geometry".into(), "dense_trellis_k6".into()];
    let encoded = serde_json::to_vec_pretty(&union)?;
    let mut req = request(&encoded);
    req.build_args = &selectors;
    assert_eq!(req.identity()?, original);
    req.source_key = &original.0;
    assert_ne!(req.identity()?.0, original.0);
    union["programs"][1]["capacity_rows"] = json!(128);
    assert_ne!(
        request(&serde_json::to_vec(&union)?).identity()?.0,
        original.0
    );
    union["programs"][0]["name"] = json!(NAME);
    assert!(request(&serde_json::to_vec(&union)?).identity().is_err());
    for (path, bad) in [
        ("/schema", json!(2)),
        ("/capability", json!([12, 1])),
        ("/programs", json!([])),
        ("/programs/0/family", json!("fp8")),
        ("/programs/0/name", json!("other")),
    ] {
        let mut plan: Value = serde_json::from_slice(METADATA)?;
        *plan.pointer_mut(path).unwrap() = bad;
        assert!(
            request(&serde_json::to_vec(&plan)?).identity().is_err(),
            "{path}"
        );
    }
    for field in ["entry", "object_sha256", "card_plans"] {
        let mut plan: Value = serde_json::from_slice(METADATA)?;
        plan["programs"][0][field] = Value::Null;
        assert!(request(&serde_json::to_vec(&plan)?).identity().is_err());
    }
    for program in [
        "dense_trellis_k6_",
        "dense_trellis_k6_../bad",
        "fp8",
        &"dense_trellis_k6_".repeat(8),
    ] {
        let bad = DenseObjectRequest {
            program,
            ..request(METADATA)
        };
        assert!(bad
            .identity()
            .unwrap_err()
            .to_string()
            .contains("program name"));
    }
    for flag in [
        "--program=other",
        "--record-dense-inputs",
        "--record-dense",
        "--cap=121",
        "--output-d",
        "--compile-dense",
        "--compare-prog",
        "--verify-meta",
        "--only",
        "--ergo-bms-only",
        "--allow-nondeterministic-dsa-topk",
        "--runtime",
        "--cuda-driver",
        "--role",
        "--stage-dir",
    ] {
        let args = [flag.to_owned()];
        let bad = DenseObjectRequest {
            build_args: &args,
            ..request(METADATA)
        };
        assert!(bad.identity().is_err(), "{flag}");
    }
    Ok(())
}

#[test]
fn misses_leave_no_staging_tree() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let req = request(METADATA);
    let miss = req.resolve_local(root.path(), true).unwrap_err();
    assert!(miss.to_string().contains("offline AOT object miss"));
    assert!(miss.to_string().contains(NAME));
    assert_eq!(
        req.resolve_local(root.path(), false).unwrap_err().kind(),
        io::ErrorKind::NotFound
    );
    assert_eq!(fs::read_dir(root.path().join(".tmp"))?.count(), 0);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
mod coordinator {
    use super::*;
    use crate::aot_pin::{pin_launch, with_gc_exclusion};
    use std::os::unix::fs::symlink;
    use std::time::UNIX_EPOCH;

    // Exercise storage with the host toolchain's real ET_REL object and
    // C header bytes. The dev-image Python gate exercises CuTe codegen.
    fn stage(package: &Path, mut record: Value) -> io::Result<Value> {
        fs::create_dir_all(package)?;
        let [object, header, table] = members(record["name"].as_str().unwrap());
        let path = package.join(object);
        let crt = Command::new("cc").arg("-print-file-name=crti.o").output()?;
        assert!(crt.status.success());
        fs::copy(std::str::from_utf8(&crt.stdout).unwrap().trim(), &path)?;
        let abi = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../native/shared/include/cuteafd_dsv4_programs.h");
        for file in [header, table] {
            fs::copy(&abi, package.join(file))?;
        }
        record["entry"] = json!("_init");
        record["object_sha256"] = json!(digest(File::open(path)?)?);
        let compiled = json!({"schema":1,"capability":[12,0],"programs":[record]});
        fs::write(
            package.join("dsv4_programs.json"),
            serde_json::to_vec(&compiled)?,
        )?;
        Ok(compiled)
    }

    fn publish(l1: &Path) -> io::Result<ResolvedObject> {
        publish_request(l1, request(METADATA))
    }

    fn publish_request(l1: &Path, req: DenseObjectRequest<'_>) -> io::Result<ResolvedObject> {
        let (key, plan) = req.identity()?;
        resolve_tree(
            l1,
            Candidate::Entry(&key),
            |tree| {
                let package = tree.join("package");
                stage(&package, plan.clone())?;
                let manifest = seal(&package, req.program, plan)?;
                assert!(!package.join("dsv4_programs.json").exists());
                fs::write(tree.join("manifest.sha256"), checksum(&key, &manifest))
            },
            |tree| verify_entry(l1, tree, &key, req.program, SOURCE),
        )?;
        req.resolve_local(l1, true)
    }

    #[test]
    fn link_pins_verified_members_and_seals_only_private_outputs() -> io::Result<()> {
        let root = tempfile::tempdir()?;
        let l1 = root.path();
        let stage = l1.join("output");
        let scripts = l1.join("scripts/build");
        fs::create_dir_all(&scripts)?;
        fs::create_dir(l1.join("share"))?;
        fs::write(
            l1.join("share/AOT_TOOLCHAIN_IDENTITY.json"),
            serde_json::to_vec(&json!({
                "schema":2, "host_machine":"x86_64", "arch_sm":"sm_120f",
                "toolchain_key":SOURCE, "link_kit_sha256":SOURCE
            }))?,
        )?;
        let names = [
            "dense_trellis_k6_v41_h128_ingress_bf16",
            "dense_trellis_k6_mul1_decode_k6_s1_i4096_o154880_f32",
        ];
        let mut plan: Value = serde_json::from_slice(METADATA)?;
        let mut record = plan["programs"][0].clone();
        plan["programs"][0]["name"] = json!(names[0]);
        record["name"] = json!(names[1]);
        plan["programs"].as_array_mut().unwrap().push(record);
        let bytes = serde_json::to_vec(&plan)?;
        let req = |program| DenseObjectRequest {
            program,
            ..request(&bytes)
        };
        assert!(req(names[0]).resolve_local(l1, true).is_err());
        let objects = [
            publish_request(l1, req(names[0]))?,
            publish_request(l1, req(names[1]))?,
        ];
        let mut requests = [req(names[0]), req(names[1])];
        let discover = |requests: &[DenseObjectRequest<'_>]| {
            DenseGroup::discover(l1, l1, requests, |request, key, _| {
                Ok(request.object(l1, key.to_owned()))
            })
        };
        assert!(discover(&[]).is_err());
        let key = discover(&requests)?.group_key().to_owned();
        requests.reverse();
        let group = discover(&requests)?;
        assert_eq!(group.group_key(), key);
        let expected = json!([
            "cuteafd dense group sm120 v1",
            [
                [names[1], objects[1].entry_key()],
                [names[0], objects[0].entry_key()]
            ],
            SOURCE,
            SOURCE,
            "sm_120f"
        ]);
        assert_eq!(key, digest(serde_json::to_vec(&expected)?.as_slice())?);

        // Simulate GC winning twice between publication and pin acquisition.
        let tree = objects[0].directory().parent().unwrap();
        let evicted = l1.join("evicted");
        fs::rename(tree, &evicted)?;
        let mut calls = 0;
        let pin = link::retry_inputs(|recover| {
            if recover {
                calls += 1;
                fs::rename(&evicted, tree)?;
                if calls < 3 {
                    fs::rename(tree, &evicted)?;
                }
            }
            group.pin_inputs("repin")
        })?;
        assert_eq!(calls, 3);
        with_gc_exclusion(l1, |gc| {
            for object in &objects {
                assert!(!gc.may_evict(Candidate::Entry(object.entry_key()), UNIX_EPOCH));
            }
            Ok(())
        })?;
        drop(pin);
        fs::rename(tree, &evicted)?;
        let mut attempts = 0;
        assert!(link::retry_inputs(|recover| {
            attempts += usize::from(recover);
            group.pin_inputs("repin")
        })
        .is_err());
        assert_eq!(attempts, 3);
        let mut errors = 0;
        assert!(link::retry_inputs::<()>(|_| {
            errors += 1;
            Err(io::ErrorKind::NotFound.into())
        })
        .is_err());
        assert_eq!(errors, 1);
        fs::rename(evicted, tree)?;

        let link = || group.link(Path::new("python3"), "test-link", &stage);
        assert!(link().is_err());
        let clean = tempfile::tempdir_in(l1)?;
        symlink(clean.path(), &stage)?;
        assert!(link().is_err());
        fs::remove_file(&stage)?;
        fs::create_dir(&stage)?;
        fs::create_dir(stage.join("stray"))?;
        assert!(link().unwrap_err().to_string().contains("empty"));
        fs::remove_dir(stage.join("stray"))?;
        // This probe exercises the Rust staging boundary with a host DSO.
        // The installed-image test checks real CuTe inputs and programs-check.
        fs::write(
            scripts.join("aot_link_kit.py"),
            r#"
import fcntl, json, pathlib, shutil, subprocess, sys
build = pathlib.Path(sys.argv[-1])
root = build.parent.parent
doc = json.loads((build / "dsv4_programs.json").read_bytes())
with (root / "pins/test-link.pin").open("rb") as pin:
    assert sorted(json.load(pin)["entry_keys"]) == sorted(k for n, k in doc["group"]["entries"])
    try:
        fcntl.flock(pin, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("missing pin")
out = build / doc["group"]["library"]
mode = (root / "mode").read_text()
if mode == "symlink": out.symlink_to(root / "mode")
elif mode == "hardlink": out.hardlink_to(root / "mode")
elif mode == "empty": out.touch()
elif mode == "tamper": (build / "dsv4_programs.json").write_text("{}")
else: shutil.copyfile(subprocess.check_output(["cc", "-print-file-name=libc.so.6"], text=True).strip(), out)
"#,
        )?;
        for mode in ["symlink", "hardlink", "empty", "tamper"] {
            fs::write(l1.join("mode"), mode)?;
            assert!(link().is_err(), "{mode}");
            assert_eq!(fs::read_dir(&stage)?.count(), 0);
            assert_eq!(fs::read_dir(l1.join(".tmp"))?.count(), 0);
        }
        fs::write(l1.join("mode"), "good")?;
        let path = objects[0].directory().join("dsv4_programs.h");
        let saved = fs::read(&path)?;
        fs::write(&path, "changed")?;
        assert_eq!(link().unwrap_err().kind(), io::ErrorKind::InvalidData);
        fs::remove_file(&path)?;
        let mut retried = false;
        link::retry_inputs(|recover| {
            if recover {
                retried = true;
                return Ok(());
            }
            link()
        })?;
        assert!(retried, "missing header must trigger rediscovery");
        symlink(l1.join("mode"), &path)?;
        let mut attempts = 0;
        assert!(link::retry_inputs(|_| {
            attempts += 1;
            link()
        })
        .is_err());
        assert_eq!(attempts, 1, "refused symlink is not cache damage");
        fs::remove_file(&path)?;
        fs::write(&path, saved)?;
        // A publication interrupted between entry and receipt replacement
        // needs fresh discovery before it can safely use the snapshot.
        let stale = DenseGroup::discover(l1, l1, &requests, |request, key, _| {
            let mut object = request.object(l1, key.to_owned());
            object.recorded_sha256 = Some(SOURCE.to_owned());
            Ok(object)
        })?;
        let mut recovered = false;
        link::retry_inputs(|recover| {
            if recover {
                recovered = true;
                link()
            } else {
                stale.link(Path::new("python3"), "test-link", &stage)
            }
        })?;
        assert!(recovered);
        let bytes = fs::read(stage.join("package/manifest.json"))?;
        let doc: Value = serde_json::from_slice(&bytes)?;
        assert_eq!(
            doc["families"]["dense_trellis_k6"],
            json!({
                "mul1_programs":["mul1_decode_k6_s1_i4096_o154880_f32"],
                "v41_programs":["v41_h128_ingress_bf16"]
            })
        );
        assert_eq!(
            fs::read_to_string(stage.join("manifest.sha256"))?,
            checksum(&key, &bytes)
        );
        assert_eq!(fs::read_dir(l1.join(".tmp"))?.count(), 0);
        Ok(())
    }

    #[test]
    fn seal_rejects_wrong_target_plan_digest_and_elf() -> io::Result<()> {
        let root = tempfile::tempdir()?;
        let package = root.path();
        let (_, plan) = request(METADATA).identity()?;
        let compiled = stage(package, plan.clone())?;
        let path = package.join("dsv4_programs.json");
        for (pointer, bad) in [
            ("/schema", json!(2)),
            ("/capability", json!([12, 1])),
            ("/programs", json!([])),
            ("/programs/0/entry", json!(" ")),
            ("/programs/0/capacity_rows", json!(128)),
            ("/programs/0/object_sha256", json!(SOURCE)),
        ] {
            let mut changed = compiled.clone();
            *changed.pointer_mut(pointer).unwrap() = bad;
            fs::write(&path, serde_json::to_vec(&changed)?)?;
            assert!(seal(package, NAME, plan.clone()).is_err(), "{pointer}");
            assert!(!package.join("manifest.json").exists());
        }
        fs::write(path, serde_json::to_vec(&compiled)?)?;
        let mut header = [0u8; 20];
        File::open(std::env::current_exe()?)?.read_exact(&mut header)?;
        fs::write(package.join(format!("{NAME}.o")), header)?;
        assert!(seal(package, NAME, plan)
            .unwrap_err()
            .to_string()
            .contains("relocatable"));
        Ok(())
    }

    #[test]
    fn valid_receipt_cannot_bypass_manifest_invariants() -> io::Result<()> {
        let root = tempfile::tempdir()?;
        let object = publish(root.path())?;
        let package = object.directory();
        let path = package.join("manifest.json");
        let manifest: Value = serde_json::from_reader(File::open(&path)?)?;
        let reject = |changed: Value| -> io::Result<()> {
            let bytes = serde_json::to_vec(&changed)?;
            fs::write(&path, &bytes)?;
            fs::write(
                package.parent().unwrap().join("manifest.sha256"),
                checksum(object.entry_key(), &bytes),
            )?;
            assert_eq!(
                object.revalidate().unwrap_err().kind(),
                io::ErrorKind::Other
            );
            assert!(request(METADATA).resolve_local(root.path(), true).is_err());
            assert!(package.is_dir());
            Ok(())
        };
        for (path, bad) in [
            ("/program", Value::Null),
            ("/program/name", json!("other")),
            ("/program/family", json!("fp8")),
            ("/program/entry", json!(" ")),
            ("/program/capacity_rows", json!(128)),
            ("/program/object_sha256", json!(SOURCE)),
            ("/files/dsv4_programs.h/bytes", json!(0)),
            ("/files", json!({})),
        ] {
            let mut changed = manifest.clone();
            *changed.pointer_mut(path).unwrap() = bad;
            reject(changed)?;
        }
        let mut extra = manifest.clone();
        extra["files"]["extra"] = manifest["files"]["dsv4_programs.h"].clone();
        reject(extra)?;
        for name in members(NAME) {
            fs::remove_file(package.join(name))?;
        }
        reject(json!({"program":null,"files":{}}))
    }

    #[test]
    fn entry_pin_guards_damaged_object_and_rechecks_before_link() -> io::Result<()> {
        let root = tempfile::tempdir()?;
        let l1 = root.path();
        let object = publish(l1)?;
        let key = object.entry_key();
        let package = object.directory();
        let req = request(METADATA);
        let resolve = || req.resolve_local(l1, true);
        assert_eq!(resolve()?.entry_key(), key);
        let pin = pin_launch(l1, "linker", &[], &[key], || object.revalidate())?;
        let check_gc = |expected: bool| {
            with_gc_exclusion(l1, |gc| {
                assert_eq!(gc.may_evict(Candidate::Entry(key), UNIX_EPOCH), expected);
                Ok(())
            })
        };
        check_gc(false)?;
        let path = package.join(format!("{NAME}.o"));
        let saved = l1.join("saved");
        fs::rename(&path, &saved)?;
        symlink(&saved, &path)?;
        assert!(object.revalidate().is_err());
        assert!(resolve().is_err());
        fs::remove_file(&path)?;
        fs::rename(saved, &path)?;
        object.revalidate()?;
        let mut bytes = fs::read(&path)?;
        bytes[0] ^= 1;
        fs::write(path, bytes)?;
        assert_eq!(
            object.revalidate().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(resolve().unwrap_err().to_string().contains("is pinned"));
        assert!(package.is_dir());
        drop(pin);
        let _group = pin_launch(l1, "group", &[key], &[], || fs::metadata(l1).map(drop))?;
        check_gc(true)?;
        assert!(resolve()
            .unwrap_err()
            .to_string()
            .contains("offline AOT object miss"));
        assert!(!package.exists());
        assert!(pin_launch(l1, "retry", &[], &[key], || object.revalidate()).is_err());
        Ok(())
    }
}
