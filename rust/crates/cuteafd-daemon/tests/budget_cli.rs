//! CPU-only end-to-end budget parsing and deployment/launcher contracts.
use std::process::Command;

fn test_command(binary: impl AsRef<std::ffi::OsStr>) -> Command {
    cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().plan_command(binary)
}

/// A process that starts a launcher: no live root setting, and HOME and TMPDIR inside `private`.
fn launcher_command(binary: impl AsRef<std::ffi::OsStr>, private: &tempfile::TempDir) -> Command {
    cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().launcher_command(binary, private.path())
}

/// Seconds `timeout` lets a planner subprocess run: a hang guard only. Concurrent CPU gates
/// share the host, so wall time is no measure of a plan's cost; budgets use CPU time
/// ([`output_with_cpu`]).
const HANG_GUARD_SECONDS: &str = "300";

/// [`Command::output`], plus the CPU time (user + system) the child used, its own and that of
/// every descendant it waited for (a `timeout`-wrapped plan included). Unlike wall time, this
/// does not grow while concurrently running gates keep the process off a CPU.
fn output_with_cpu(command: &mut Command) -> (std::process::Output, std::time::Duration) {
    use std::io::Read;
    use std::os::unix::process::ExitStatusExt;
    let mut child = command.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped()).spawn().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let stderr = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stderr.read_to_end(&mut bytes).map(|_| bytes)
    });
    let mut stdout = Vec::new();
    child.stdout.take().unwrap().read_to_end(&mut stdout).unwrap();
    let stderr = stderr.join().unwrap().unwrap();
    // Reaped here, not by `Child::wait` (which reports no resource usage); never waited again.
    let pid = child.id() as libc::pid_t;
    let mut status = 0;
    // SAFETY: an all-zero rusage is a valid value; wait4 overwrites it on success.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    loop {
        // SAFETY: `pid` is this process's own unreaped child; both out-pointers are live locals.
        if unsafe { libc::wait4(pid, &mut status, 0, &mut usage) } == pid { break; }
        let error = std::io::Error::last_os_error();
        assert_eq!(error.kind(), std::io::ErrorKind::Interrupted, "wait4: {error}");
    }
    let time = |value: libc::timeval| std::time::Duration::from_secs(value.tv_sec as u64)
        + std::time::Duration::from_micros(value.tv_usec as u64);
    let cpu = time(usage.ru_utime) + time(usage.ru_stime);
    (std::process::Output { status: std::process::ExitStatus::from_raw(status), stdout, stderr }, cpu)
}

/// Bounded worker count for independent subprocess sweeps within a single test.
/// Honors explicit `RUST_TEST_THREADS` (e.g. `1` stays serial) and caps at 8 so
/// nested subprocesses never oversubscribe smaller hosts.
fn budget_cli_workers() -> usize {
    if let Ok(raw) = std::env::var("RUST_TEST_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n > 0 {
                return n.min(8);
            }
        }
    }
    std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8))
}

fn run_bounded_parallel<T: Sync, F: Fn(&T) + Sync>(workers: usize, items: &[T], f: F) {
    let lanes = workers.clamp(1, items.len().max(1));
    if lanes <= 1 || items.len() <= 1 {
        for item in items {
            f(item);
        }
        return;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..lanes)
            .map(|_| {
                scope.spawn(|| loop {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    f(&items[idx]);
                })
            })
            .collect();
        for handle in handles {
            if let Err(payload) = handle.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
}

#[test]
fn plan_accepts_the_global_memory_policy_and_refuses_removed_budget_flags() {
    for (flag, value, accepted) in [
        ("--gpu-memory-cap", "31.8GiB", true), ("--spark-memory-cap", "100GiB", true),
        ("--gpu-reserve", "3GiB", true), ("--spark-reserve", "512MiB", true), ("--family-reserve", "1GiB", true),
        ("--kv-target-tokens", "1048576", true), ("--kv-min-tokens", "65536", true), ("--kv-max-tokens", "4194304", true),
        ("--coordinator-weight-budget-gib", "31.8", true),
        ("--gpu-memory-cap", "97%", false), ("--coordinator-gpu-budget-gib", "31.8", false),
        ("--rtx-budget-gib", "31.8", false), ("--rtx-gib", "31.8", false), ("--headroom-gib", "2", false),
        ("--graph-budget-mib", "512", false), ("--spark-budget-gib", "100", false),
    ] {
        let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
            .args(["plan", "/budget-cli-missing-snapshot", "--layout", flag, value])
            .output().unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        // Missing checkpoint fails after policy resolution, not at command admission.
        assert!(!output.status.success());
        assert!(!stderr.contains("applies only"), "{stderr}");
        assert_eq!(!stderr.contains("unexpected argument") && !stderr.contains("invalid value"), accepted,
            "{flag} {value}: {stderr}");
        assert!(!stderr.contains("deprecated"), "{stderr}");
    }
}

#[test]
fn unknown_config_keys_do_not_change_settings() {
    let snapshot = tempfile::tempdir().unwrap();
    std::fs::write(snapshot.path().join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
    for key in ["DFLASH", "MTP", "UNRECOGNIZED_KEY"] {
        let config = snapshot.path().join("launch.config");
        std::fs::write(&config, format!("SPECULATOR=off\n{key}=on\n")).unwrap();
        let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
            .args(["plan", snapshot.path().to_str().unwrap(), "--resolve-settings-only", "--config"])
            .arg(&config).output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(value["speculator"], "off");
    }
}

#[test]
fn settings_query_rejects_shared_replay_before_placement() {
    let snapshot = tempfile::tempdir().unwrap();
    std::fs::write(snapshot.path().join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
    let config = snapshot.path().join("launch.config");
    std::fs::write(&config, "GLM5_FLASH_REPLAY_RECORDS=shared\n").unwrap();
    let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
        .args(["plan", snapshot.path().to_str().unwrap(), "--resolve-settings-only", "--rtx", "2", "--config"])
        .arg(&config).output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("serve it without a head split"));
}

#[test]
fn mimo_automatic_drafter_uses_contents_not_repository_identity() {
    let snapshot = tempfile::tempdir().unwrap();
    std::fs::write(snapshot.path().join("config.json"), r#"{"model_type":"mimo_v2"}"#).unwrap();
    for present in [false, true] {
        if present { std::fs::create_dir(snapshot.path().join("dflash")).unwrap(); }
        for id in ["XiaomiMiMo/MiMo-V2.6-Flash-MOPD", "XiaomiMiMo/MiMo-V2.6-Pro-MOPD", "community/lookalike"] {
            let expected = if present { "dflash2" } else { "off" };
            let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
                .args(["plan", snapshot.path().to_str().unwrap(), "--resolve-settings-only", "--checkpoint-model-id", id])
                .output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(value["speculator"], expected, "{id}, directory={present}");
        }
    }
}

/// #595: run-family and the planner read one drafter override, SPECULATOR_MODEL_ID/REVISION.
#[test]
fn speculator_model_override_resolves_one_drafter_snapshot_in_launcher_and_plan() {
    use cuteafd_loader::plan::testing;
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
    let checkpoint = tempfile::tempdir().unwrap();
    testing::write_snapshot(checkpoint.path(), &testing::mimo_flash_config(), &testing::mimo_flash_tensors(), None);
    std::fs::create_dir(checkpoint.path().join("dflash")).unwrap();
    std::fs::write(checkpoint.path().join("dflash/config.json"), "{}").unwrap();
    let temporary = tempfile::tempdir().unwrap();
    let interpreter = std::env::var_os("CUTEAFD_TEST_PYTHON")
        .expect("CUTEAFD_TEST_PYTHON must name the gate's venv Python for launcher checks");
    let private = tempfile::tempdir().unwrap();
    let output = launcher_command(interpreter, &private).args(["-I", "-c", r#"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts/tests'))
from test_run_family_dispatch import capture_speculator_override_parity
capture_speculator_override_parity(*map(Path, sys.argv[2:]))
"#]).arg(&root).arg(checkpoint.path()).arg(env!("CARGO_BIN_EXE_cuteafd")).arg(temporary.path())
        .output().unwrap();
    assert!(output.status.success(), "drafter override parity: {}", String::from_utf8_lossy(&output.stderr));
}

#[test]
fn settings_query_reports_final_explicit_speculator_overrides() {
    for family in ["glm5_next", "mimo_v2"] {
        let snapshot = tempfile::tempdir().unwrap();
        std::fs::write(snapshot.path().join("config.json"), serde_json::json!({"model_type": family}).to_string()).unwrap();
        let config = snapshot.path().join("launch.config");
        for (configured, flag, expected) in [("dflash2", "--no-speculator", "off"),
            ("off", "--include-speculator", if family == "glm5_next" { "dflash2" } else { "mtp" })] {
            std::fs::write(&config, format!("SPECULATOR={configured}\n")).unwrap();
            let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
                .args(["plan", snapshot.path().to_str().unwrap(), "--resolve-settings-only", "--config"])
                .arg(&config).arg(flag).output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(value["speculator"], expected);
            assert_eq!(value["resolved_settings"]["speculator"]["value"], expected);
            assert_eq!(value["resolved_settings"]["speculator"]["provenance"], "explicit");
        }
    }
}

#[test]
fn settings_only_needs_config_not_checkpoint_inventory() {
    let snapshot = tempfile::tempdir().unwrap();
    std::fs::write(snapshot.path().join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
    // A malformed MC manifest and absent tensor index prove this never selects a view.
    std::fs::write(snapshot.path().join("cuteafd-mc.json"), "not json").unwrap();
    let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
        .args(["plan", snapshot.path().to_str().unwrap(), "--resolve-settings-only", "--speculator", "off"])
        .output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let settings: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(settings["resolved_settings"]["index_cache"]["value"], "compact");
    assert_eq!(settings["resolved_settings"]["draft_linear"]["value"], "w8a16");
}

#[test]
fn budgeted_inventory_plans_carry_their_host_across_crate_boundaries() {
    use cuteafd_loader::{plan::testing, plan::testing::BudgetedPlanInput};
    use cuteafd_loader_plan::{plan, plan::testing::SimulatedHost};
    let snapshot = tempfile::tempdir().unwrap();
    let mut config = testing::qwen4_config(4);
    config["text_config"]["ple_layer_ids"] = serde_json::json!([2]);
    config["text_config"]["ple_embed_dim"] = serde_json::json!(2560);
    let mut tensors = testing::qwen4_coordinator(&config, false);
    let (experts, storage) = testing::qwen4_exl3(4, 4);
    tensors.extend(experts);
    let stem = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
    tensors.push(testing::t(format!("{stem}.shard_0.weight"), "F8_E4M3", &[16, 160]));
    tensors.push(testing::t(format!("{stem}.weight_scale"), "BF16", &[16, 1]));
    testing::write_snapshot(snapshot.path(), &config, &tensors, None);
    testing::write_quantize_config(snapshot.path(), &storage);
    let options = plan::PlanOptions { vision: plan::MediaMode::Off, audio: plan::MediaMode::Off,
        ..Default::default() };
    assert!(options.layout.is_none());
    for available in [0, 4 << 30] {
        let host = SimulatedHost { host_ram: (20 << 30, available), ..SimulatedHost::raptor() };
        let expected = available.saturating_sub(host.host_ram.0 / 10);
        let report = BudgetedPlanInput::open_on(snapshot.path(), host.clone()).unwrap().plan(&options).unwrap();
        assert!(report.mapped_placement.scale_bytes > 0, "fixture must exercise mapped-scale host sampling");
        assert_eq!(report.mapped_placement.host_budget_bytes, expected,
            "inventory-only plan sampled live RAM instead of the owned fixture");
        let output = host.plan_command(env!("CARGO_BIN_EXE_cuteafd"))
            .arg("plan").arg(snapshot.path()).args(["--vision", "off", "--audio", "off", "--json"])
            .env("HF_HOME", snapshot.path()).output().unwrap();
        let binary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|error|
            panic!("invalid plan JSON: {error}; {}", String::from_utf8_lossy(&output.stderr)));
        assert_eq!(binary["mapped_placement"]["host_budget_bytes"], expected,
            "real binary ignored the injected inventory host");
        if available > 0 { assert!(report.mapped_placement.host_budget_bytes > 0); }
    }
    let report = BudgetedPlanInput::open(snapshot.path()).unwrap().plan(&options).unwrap();
    let (total, available) = SimulatedHost::raptor().host_ram;
    assert_eq!(report.mapped_placement.host_budget_bytes, available - total / 10);
}

#[test]
fn direct_family_concurrency_matches_logical_capacity_and_explicit_launcher_input() {
    let snapshot = tempfile::tempdir().unwrap();
    std::fs::write(snapshot.path().join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
    for family in ["serve-glmf", "serve-glm", "serve-mimo"] {
        // Selected-view validation precedes concurrency for the GLM target.
        let config = if family == "serve-glm" {
            cuteafd_loader_placement::plan::testing::glm5_config()
        } else {
            serde_json::json!({"model_type": "glm5_next"})
        };
        if family == "serve-glm" {
            cuteafd_loader_placement::plan::testing::write_snapshot(snapshot.path(), &config,
                &cuteafd_loader_placement::plan::testing::glm5_tensors(|name, n, k|
                    cuteafd_loader_placement::plan::testing::fp8(name, n, k, None)), None);
        } else {
            std::fs::write(snapshot.path().join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        }
        for gib in [30u64, 32, 96] {
            let expected = cuteafd_core::serving_capacity::default_concurrency(gib << 30);
            for explicit in [None, Some(expected), Some(4)] {
                let mut command = test_command(env!("CARGO_BIN_EXE_cuteafd"));
                command.args([family, "--snapshot", snapshot.path().to_str().unwrap(), "--native-lib", "/unused",
                    "--gpu-memory-cap", &format!("{gib}GiB"), "--vision", "off", "--audio", "off"]);
                if let Some(value) = explicit { command.args(["--max-sequences", &value.to_string()]); }
                let output = command.env("RUST_LOG", "info")
                    .output().unwrap();
                assert!(!output.status.success());
                let stderr = String::from_utf8_lossy(&output.stderr);
                let resolved = stderr.lines().find(|line| line.contains("resolved boot-time serving concurrency"))
                    .unwrap_or_else(|| panic!("{family} at {gib} GiB: {stderr}"));
                assert!(resolved.contains(&format!("concurrency={}", explicit.unwrap_or(expected))), "{resolved}");
                assert!(!stderr.contains("/unused"), "explicit logical budget must not load CUDA: {stderr}");
            }
        }
    }
}

#[test]
fn global_resident_weight_limit_survives_real_binary_family_forwarding() {
    for command in ["serve", "golden"] {
        for inner in [false, true] {
            let mut process = test_command(env!("CARGO_BIN_EXE_cuteafd"));
            process.args(["--coordinator-weight-budget-gib", if inner { "73" } else { "0" },
                "--vision", "off", "--audio", "off", command, "--family", "qwen3_5",
                "--snapshot", "/budget-cli-missing-snapshot", "--native-lib", "/budget-cli-missing-native.so"]);
            if command == "golden" { process.args(["--golden", "/budget-cli-missing-golden"]); }
            if inner { process.args(["--coordinator-weight-budget-gib", "0"]); }
            let output = process.output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success());
            assert!(stderr.contains("--coordinator-weight-budget-gib: 0 GiB is not a finite positive size"),
                "{command}, inner={inner}: {stderr}");
            assert!(!stderr.contains("unexpected argument"), "{stderr}");
        }
    }
}

#[test]
fn global_resident_weight_flag_reaches_plan_admission() {
    use cuteafd_loader::plan::testing;
    let snapshot = tempfile::tempdir().unwrap();
    testing::write_kimi_snapshot(snapshot.path(), true);
    let package = tempfile::tempdir().unwrap();
    let manifest = testing::write_kimi_installed_inventory(package.path(), false);
    run_bounded_parallel(budget_cli_workers().min(2), &[("1", false)], |&(gib, accepted)| {
        let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
            .args(["--coordinator-weight-budget-gib", gib, "plan"])
            .arg(snapshot.path()).arg("--workspace-manifest").arg(&manifest)
            .args(["--layout", "--rtx", "2", "--spark-ranks", "6", "--spark-memory-cap", "256GiB",
                "--speculator", "off", "--attention-placement", "heads", "--rtx-expert-layers", "0", "--max-context-tokens", "262144",
                "--pool-tokens", "262144", "--concurrency", "2", "--prefix-slots", "0",
                "--host-cache-bytes", "0", "--prefill-rows", "2048", "--prefill-waves", "2",
                "--vision", "off", "--audio", "off", "--json", "--require-ready"])
            
            .env("HF_HOME", snapshot.path()).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        let report: serde_json::Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|error| panic!("invalid plan JSON: {error}; {stderr}"));
        assert_eq!(output.status.success(), accepted, "{gib} GiB: {stderr}");
        if accepted {
            assert_eq!(report["fits"], true, "{report}");
            assert_eq!(report["memory_layout"]["pool_tokens"], 262144);
        } else {
            assert_eq!(report["fits"], false, "{report}");
            assert!(stderr.contains("resident weights need") && stderr.contains("1073741824 byte weight budget"), "{stderr}");
        }
    });
}

#[test]
fn simulated_host_reaches_the_real_plan_binary() {
    use cuteafd_loader::plan::testing;
    use cuteafd_loader_plan::plan::testing::SimulatedHost;
    let snapshot = tempfile::tempdir().unwrap();
    testing::write_kimi_snapshot(snapshot.path(), true);
    let package = tempfile::tempdir().unwrap();
    let manifest = testing::write_kimi_installed_inventory(package.path(), false);
    let cases = [
        (SimulatedHost::raptor(), true),
        (SimulatedHost { host_ram: (1 << 30, 0), ..SimulatedHost::raptor() }, false),
    ];
    run_bounded_parallel(budget_cli_workers().min(2), &cases, |(host, accepted)| {
        let accepted = *accepted;
        let output = host.plan_command(env!("CARGO_BIN_EXE_cuteafd"))
            .arg("plan").arg(snapshot.path()).arg("--workspace-manifest").arg(&manifest)
            .args(["--layout", "--rtx", "2", "--spark-ranks", "6", "--spark-memory-cap", "256GiB",
                "--speculator", "off", "--attention-placement", "heads", "--rtx-expert-layers", "0",
                "--max-context-tokens", "262144", "--pool-tokens", "262144", "--concurrency", "2",
                "--prefix-slots", "0", "--host-cache-bytes", "0", "--prefill-rows", "2048", "--prefill-waves", "2",
                "--vision", "off", "--audio", "off", "--json", "--require-ready"])
            .env("HF_HOME", snapshot.path()).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        let report: serde_json::Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|error| panic!("invalid plan JSON: {error}; {stderr}"));
        assert_eq!(report["fits"], accepted, "test binary ignored simulated host {host:?}: {stderr}; {report}");
        assert_eq!(output.status.success(), accepted, "{stderr}");
        if !accepted { assert!(stderr.contains("host"), "{stderr}"); }
    });
}

#[test]
fn global_gpu_storage_flag_reaches_inventory_and_full_layout_admission() {
    use cuteafd_loader::plan::testing;
    let snapshot = tempfile::tempdir().unwrap();
    testing::write_snapshot(snapshot.path(), &testing::mimo_flash_config(),
        &testing::mimo_flash_tensors(), Some(1));
    // The refused arm only has to sit below the fixture's accounted footprint;
    // MiMo charges named owners instead of a post-Ready allowance, so the old
    // 2 GiB boundary now fits.
    for layout in [false, true] {
        for (gib, accepted) in [("95.5", true), ("1", false)] {
            let mut command = test_command(env!("CARGO_BIN_EXE_cuteafd"));
            command.args(["--gpu-memory-cap", &format!("{gib}GiB"),
                "--coordinator-weight-budget-gib", "80", "plan"]).arg(snapshot.path())
                .args(["--spark-ranks", "4", "--spark-memory-cap", "100GiB", "--speculator", "off",
                    "--max-context-tokens", "262144", "--concurrency", "8", "--prefill-rows", "2048",
                    "--prefill-waves", "2", "--vision", "off", "--audio", "off", "--json", "--require-ready"]);
            if layout { command.args(["--layout", "--rtx", "2"]); }
            let output = command
                .env("HF_HOME", snapshot.path()).output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            let report: serde_json::Value = serde_json::from_slice(&output.stdout)
                .unwrap_or_else(|error| panic!("invalid plan JSON: {error}; {stderr}"));
            assert_eq!(output.status.success(), accepted, "layout={layout}, {gib} GiB: {stderr}; {report}");
            assert_eq!(report["placement_supported"], accepted, "{report}");
            assert_eq!(report["memory_layout"].is_object(), layout, "{report}");
            if layout && accepted {
                assert_eq!(report["planning_inputs"]["typical_card_baseline_beyond_tables_bytes"], 68 << 20);
                assert!(report["memory_policy_lines"][0].as_str().unwrap()
                    .contains("typical card baseline beyond the tables 68MiB"), "{}", report["memory_policy_lines"]);
            }
            if !accepted {
                assert!(stderr.contains("is not servable"), "{stderr}");
                assert!(report["hints"].as_array().unwrap().iter().any(|h| h["what"].as_str()
                    .is_some_and(|h| h.contains("MiMo placement") && h.contains("memory budget 'rtx0'"))), "{report}");
            }
        }
    }
    let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
        .args(["--gpu-memory-cap", "95.5GiB", "--coordinator-weight-budget-gib", "0.125", "plan"])
        .arg(snapshot.path()).args(["--layout", "--rtx", "2", "--spark-ranks", "4",
            "--spark-memory-cap", "100GiB", "--speculator", "off", "--max-context-tokens", "262144",
            "--concurrency", "8", "--prefill-rows", "2048", "--prefill-waves", "2",
            "--vision", "off", "--audio", "off", "--json", "--require-ready"])
        .env("HF_HOME", snapshot.path()).output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(!output.status.success(), "resident cap must refuse despite roomy storage");
    assert_eq!(report["fits"], false, "{report}");
    assert!(report["hints"].as_array().unwrap().iter().any(|h| h["what"].as_str().is_some_and(|h|
        h.contains("resident weights need") && h.contains("134217728 byte weight budget"))),
        "{stderr}; {report}");
}

#[test]
fn plan_json_keeps_info_tracing_on_stderr() {
    let snapshot = tempfile::tempdir().unwrap();
    std::fs::write(snapshot.path().join("config.json"), br#"{"model_type":"unknown"}"#).unwrap();
    std::fs::write(snapshot.path().join("model.safetensors.index.json"), br#"{"weight_map":{}}"#).unwrap();
    let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
        .arg("plan").arg(snapshot.path()).arg("--json")
        .env("RUST_LOG", "info").env("HF_HOME", snapshot.path())
        .output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("invalid JSON: {error}: {}", String::from_utf8_lossy(&output.stdout)));
    assert_eq!(report["fits"], false);
    assert!(stderr.contains("planner phase durations"), "{stderr}");
}

#[test]
fn deployment_rejects_conflicting_modes_and_retired_topology_flags() {
    for flags in [
        vec!["--deployment", "--files"],
        vec!["--deployment", "--role", "coordinator"],
        vec!["--deployment", "--spark-tp", "2"],
        vec!["--deployment", "--spark-ep", "2"],
        vec!["--deployment-peers", "worker:9200"],
    ] {
        let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
            .args(["plan", "/deployment-cli-missing-snapshot"])
            .args(&flags).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{flags:?}: {}",
            String::from_utf8_lossy(&output.stderr));
    }
}

#[test]
fn deployment_validates_admission_before_checkpoint_access() {
    for (flag, invalid) in [("--kv-pool-size", "-1GiB"), ("--gpu-memory-cap", "101%")] {
        let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
            .args(["plan", "/deployment-cli-missing-snapshot", "--deployment"])
            .arg(format!("{flag}={invalid}")).output().unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!stderr.contains("unexpected argument"), "{stderr}");
        assert!(!stderr.contains("missing config.json"), "{stderr}");
    }
}

fn release_accepts_prefill(deployment: &[u8]) -> serde_json::Value {
    let value: serde_json::Value = serde_json::from_slice(deployment).unwrap();
    for field in ["prefill_unit_rows", "prefill_waves"] {
        assert!(value[field].as_u64().is_some_and(|n| n > 0), "{field}: {value}");
    }
    assert!(value.get("prefill_slots").is_none(), "{value}");
    // Exercise the launcher's actual consumer, not a copied jq predicate or a
    // fabricated plan. Sourcing the whole launcher would start containers.
    let source = include_str!("../../../../scripts/lib/family-keys.sh");
    let function = |name: &str| {
        let start = source.find(&format!("{name}() {{\n")).unwrap();
        let end = source[start..].find("\n}\n").unwrap() + start + 3;
        &source[start..end]
    };
    let script = format!("set -euo pipefail\nrelease_die() {{ echo \"$*\" >&2; exit 1; }}\n{}\n{}\nrelease_prefill_shape \"$(cat \"$1\")\" \"$2\"\nprintf '%s %s\\n' \"$PREFILL_ROWS\" \"$PREFILL_WAVES\"",
        function("family_prefill_mode"), function("release_prefill_shape"));
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), deployment).unwrap();
    let result = test_command("bash").args(["-c", &script, "prefill-contract"])
        .arg(file.path()).arg(value["family"].as_str().unwrap()).output().unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(String::from_utf8_lossy(&result.stdout).ends_with(&format!("{} {}\n",
        value["prefill_unit_rows"], value["prefill_waves"])));
    value
}

#[test]
fn mimo_pro_max_plan_deployment_is_accepted_by_release_prefill_shape() {
    use cuteafd_loader::plan::testing;
    let snapshot = tempfile::tempdir().unwrap();
    testing::write_snapshot(snapshot.path(), &testing::mimo_pro_config(),
        &testing::mimo_pro_tensors(), Some(8));
    let manifest = snapshot.path().join("PROGRAMS.json");
    std::fs::write(&manifest, br#"{"capacities":{"prefill_rows":4096}}"#).unwrap();
    use cuteafd_loader_plan::{plan::deployment::DeploymentOptions, plan::deployment::DeploymentSpec, plan::layout::LayoutOptions, plan::MediaMode, plan::PlanInput, plan::PlanOptions};
    let example = include_str!("../../../../examples/configs/mimo-v26-pro-mxfp4-max.config");
    let config = example.lines().filter_map(|line| line.split_once('=')).collect::<std::collections::BTreeMap<_, _>>();
    let gpus = config["RTX_GPUS"].parse::<usize>().unwrap();
    let ranks = config["SPARK_COUNT"].parse::<usize>().unwrap();
    let options = PlanOptions {
        vision: MediaMode::Off, audio: MediaMode::Off,
        layout: Some(LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
            prefill_rows: 2752, workspace_manifest: Some(manifest), ..Default::default()
        }), ..Default::default()
    };
    let report = cuteafd_loader::plan::open(snapshot.path()).unwrap().plan_spark_count(&options, ranks, Some(ranks)).unwrap();
    let launch = DeploymentOptions { rtx_gpus: gpus, speculator: "off".into(), ..Default::default() };
    let deployment = release_accepts_prefill(&serde_json::to_vec(
        &DeploymentSpec::from_report(&report, &launch).unwrap()).unwrap());
    assert_eq!(deployment["family"], "mimo_v2");
    assert_eq!(deployment["rtx_gpus"], 2);
    assert_eq!(deployment["spark_ranks"], 6);
    assert_eq!(deployment["prefill_unit_rows"], 2752);
    assert_eq!(deployment["prefill_waves"], 3);
    assert!(deployment.get("prefill_slots").is_none());
}

#[test]
fn glm53_max_deployment_runs_three_2752_row_units() {
    use cuteafd_loader::plan::testing;
    let snapshot = tempfile::tempdir().unwrap();
    testing::write_snapshot(snapshot.path(), &testing::glm5_config(),
        &testing::glm5_tensors(|name, n, k| testing::fp8(name, n, k, None)), None);
    let manifest = snapshot.path().join("PROGRAMS.json");
    std::fs::write(&manifest, testing::glm5_native_programs().to_string()).unwrap();
    // The default drafter's geometry from a fixture, never the shared HF home: a
    // stalled network mount under gate load is not this contract (#35).
    let drafter = snapshot.path().join("drafter");
    testing::write_glm5_dflash2_drafter(&drafter);
    use cuteafd_loader_plan::{plan::deployment::DeploymentOptions, plan::deployment::DeploymentSpec, plan::layout::LayoutOptions, plan::MediaMode, plan::PlanInput, plan::PlanOptions};
    let input = cuteafd_loader::plan::open(snapshot.path()).unwrap();
    let mut options = PlanOptions {
        vision: MediaMode::Off, audio: MediaMode::Off,
        layout: Some(LayoutOptions {
            // Shape contracts must not depend on the test runner's live cgroup.
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            head_split: true, workspace_manifest: Some(manifest), glm5_drafter_snapshot: Some(drafter),
            ..Default::default()
        }), ..Default::default()
    };
    let launch = DeploymentOptions { rtx_gpus: 2, speculator: "off".into(), ..Default::default() };
    let report = input.plan_spark_count(&options, 6, Some(6)).unwrap();
    assert!(report.executable(), "{}", cuteafd_loader_plan::plan::render(&report));
    let deployment = release_accepts_prefill(&serde_json::to_vec(
        &DeploymentSpec::from_report(&report, &launch).unwrap()).unwrap());
    // The fixed depth: three units of the 8192-row reserve.
    assert_eq!(deployment["prefill_unit_rows"], 2752);
    assert_eq!(deployment["prefill_waves"], 3);
    assert_eq!(deployment["prefill_span_rows"], 8256);

    options.layout.as_mut().unwrap().host_memory = Some((20 << 30, 15 << 30));
    let capped = input.plan_spark_count(&options, 6, Some(6)).unwrap();
    // Whole-process load RSS plus physical headroom cannot fit, even with tiny
    // prefill units. The former workspace-only host ledger missed this owner.
    assert!(!capped.executable());
    assert!(capped.hints.iter().any(|hint| hint.what.contains("coordinator host RAM")
        && hint.what.contains("checkpoint loading")), "{:?}", capped.hints);
    assert!(!DeploymentSpec::from_report(&capped, &launch).unwrap().executable);

    options.layout.as_mut().unwrap().prefill_rows = 2752;
    let refused = input.plan_spark_count(&options, 6, Some(6)).unwrap();
    assert_eq!(refused.prefill_unit_rows, Some(2752));
    assert!(!refused.executable());
    assert!(refused.hints.iter().any(|hint| hint.what.contains("coordinator host RAM")));
}

fn installed_example_snapshot(model_id: &str, revision: Option<&str>, hf_home: &std::path::Path)
    -> Option<std::path::PathBuf> {
    let cache = cuteafd_loader_io::model_cache_dir(hf_home, model_id);
    let snapshots = cache.join("snapshots");
    // Inventory keys spell an unpinned example "main". The loader resolves refs/main
    // in default-revision mode. Without a ref, retain the exact snapshot lookup.
    let revision = match revision {
        Some("main") if cache.join("refs/main").try_exists().expect("checking installed refs/main") => None,
        revision => revision,
    };
    if !snapshots.is_dir() || revision.is_some_and(|revision| !snapshots.join(revision).is_dir()) {
        return None;
    }
    cuteafd_loader_io::resolve_snapshot_at_revision(model_id, Some(hf_home), revision)
        .unwrap_or_else(|error| panic!("{model_id}: {error:#}")).snapshot_path
}

#[test]
fn installed_example_inventory_detects_absent_checkpoints_and_revisions() {
    let home = tempfile::tempdir().unwrap();
    let model = "test/installed";
    assert!(installed_example_snapshot(model, None, home.path()).is_none());
    assert!(installed_example_snapshot(model, Some("missing"), home.path()).is_none());
    let cache = cuteafd_loader_io::model_cache_dir(home.path(), model);
    let snapshot = cache.join("snapshots/present");
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(cache.join("snapshots/unreferenced")).unwrap();
    assert!(installed_example_snapshot(model, Some("main"), home.path()).is_none());
    std::fs::create_dir_all(cache.join("refs")).unwrap();
    std::fs::write(cache.join("refs/main"), "present\n").unwrap();
    assert_eq!(installed_example_snapshot(model, Some("main"), home.path()), Some(snapshot.clone()));
    assert_eq!(installed_example_snapshot(model, None, home.path()), Some(snapshot.clone()));
    assert_eq!(installed_example_snapshot(model, Some("present"), home.path()), Some(snapshot));
    assert!(installed_example_snapshot(model, Some("missing"), home.path()).is_none());
    std::fs::write(cache.join("refs/main"), "missing\n").unwrap();
    assert!(std::panic::catch_unwind(|| installed_example_snapshot(model, Some("main"), home.path())).is_err());
    assert!(std::panic::catch_unwind(|| installed_example_snapshot(model, None, home.path())).is_err(),
        "a broken installed main ref is not an absent-checkpoint skip");
}

fn installed_builds_root(home: &std::path::Path) -> std::path::PathBuf {
    let same_home = std::env::var_os("HOME").as_deref() == Some(home.as_os_str());
    cuteafd_core::paths::builds_root_with(&cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon"), |key| {
        if key == "HOME" {
            Some(home.as_os_str().to_os_string())
        } else if same_home {
            std::env::var_os(key)
        } else {
            None
        }
    }).expect("HOME is supplied, so the builds root resolves")
}

fn installed_example_programs(override_path: Option<std::path::PathBuf>, home: &std::path::Path) -> std::path::PathBuf {
    let manifest = override_path.unwrap_or_else(||
        installed_builds_root(home).join("placement-inputs/current/share/PROGRAMS.json"));
    cuteafd_loader_placement::plan::inputs::validate_placement_inputs(&manifest)
        .unwrap_or_else(|error| panic!("{error:#}"));
    manifest
}

/// GLM-5.4 in both packages on every layout, with the scratch and the programs of a real build in `programs`.
fn assert_glm54_plans(programs: &std::path::Path) {
    use cuteafd_loader_plan::plan::{layout::LayoutOptions, testing::SimulatedHost, ExpertPlacement, PlanOptions};
    let packages: [(&str, fn(usize) -> &'static str); 2] = [("fq4", |_| "fq4"), ("fq3", |_| "fq3")];
    for (label, code) in packages {
        let dir = tempfile::tempdir().unwrap();
        let drafter = cuteafd_loader::plan::testing::write_glm54_planner_inputs(dir.path(), code).drafter;
        let input = cuteafd_loader::plan::open(dir.path()).unwrap();
        for (gpus, ranks) in [(1, 2), (1, 4), (2, 2), (2, 4)] {
            let report = input.plan(&PlanOptions { placement: ExpertPlacement::from_spark_ranks(ranks),
                layout: Some(LayoutOptions {
                    rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                    host_memory: Some(SimulatedHost::raptor().host_ram), workspace_manifest: Some(programs.to_owned()),
                    glm5_drafter_snapshot: Some(drafter.clone()), expert_usage: true, ..Default::default() }),
                ..Default::default() }).unwrap_or_else(|error| panic!("{label} GPUs={gpus} Sparks={ranks}: {error:#}"));
            let layout = format!("{label} GPUs={gpus} Sparks={ranks}: {:?}", report.hints);
            // The 4-bit package needs more than one card and two Sparks.
            assert_eq!(report.fits, (label, gpus, ranks) != ("fq4", 1, 2), "{layout}");
            if report.fits {
                let pool = report.solver_placement.as_ref().unwrap().pool_tokens;
                eprintln!("{label} GPUs={gpus} Sparks={ranks}: {pool} tokens");
                assert!(report.decode_rows == 64 && pool >= 262_144, "{layout}, {pool} tokens");
            }
        }
        // BMS pages: one card, one unit at a time and no graphs. Everything else is refused, and says what to change.
        use cuteafd_core::MlaKvLayout::{I4m, I4mRopeI8};
        for (kv, gpus, waves, graphs, refusal) in [(I4m, 1, 0, false, None), (I4mRopeI8, 1, 1, false, None),
            (I4m, 2, 0, false, Some("#1239")), (I4m, 1, 3, false, Some("PREFILL_WAVES=1")), (I4m, 1, 0, true, Some("DECODE_GRAPHS=off"))] {
            let planned = input.plan(&PlanOptions { placement: ExpertPlacement::from_spark_ranks(4),
                layout: Some(LayoutOptions {
                    rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                    host_memory: Some(SimulatedHost::raptor().host_ram), workspace_manifest: Some(programs.to_owned()),
                    glm5_drafter_snapshot: Some(drafter.clone()), expert_usage: true,
                    mla_kv: kv, prefill_lanes: waves, decode_graphs: graphs, ..Default::default() }),
                ..Default::default() });
            let said = match &planned { Ok(report) => format!("{:?}", report.hints), Err(error) => format!("{error:#}") };
            let layout = format!("{label} {kv} GPUs={gpus} waves={waves} graphs={graphs}: {said}");
            match refusal {
                None => {
                    let report = planned.unwrap_or_else(|_| panic!("{layout}"));
                    assert!(report.fits && report.prefill_waves == Some(1), "{layout}");
                    eprintln!("{label} {kv}: {} tokens", report.solver_placement.as_ref().unwrap().pool_tokens);
                }
                Some(what) => assert!(!planned.is_ok_and(|report| report.fits) && said.contains(what), "{layout}"),
            }
        }
    }
}

#[test]
fn installed_example_programs_plan_glm54() {
    assert_glm54_plans(&installed_example_programs(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into),
        std::path::Path::new(&std::env::var_os("HOME").expect("HOME"))));
}

/// Ling-3.3-flash in both packages on layouts that hold them and on some that don't, and in every KV record with decode
/// graphs, with the programs of a real build.
fn assert_ling33_plans(programs: &std::path::Path) {
    use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4, I4RopeI8, I4m, I4mRopeI8, I8, I8RopeI8};
    use cuteafd_loader::plan::testing::{ling33_dense_code_4bpw, ling33_expert_code_4bpw, ling33_full_dense_ladder_code,
        write_ling33_planner_inputs};
    use cuteafd_loader_plan::plan::{layout::LayoutOptions, testing::SimulatedHost, ExpertPlacement, PlanOptions};
    let (small, large) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    // The 2-bit package's experts have codes from 0.75 to 3 bits, up to four in a layer: slot class M, as builds have it.
    write_ling33_planner_inputs(small.path(), ling33_full_dense_ladder_code, |expert| ["fq0p75", "fq1p5", "fq2", "fq3"][expert % 4]);
    write_ling33_planner_inputs(large.path(), ling33_dense_code_4bpw, ling33_expert_code_4bpw);
    let cells = [(1, 0, false), (1, 1, true), (2, 0, true), (2, 4, true)].map(|cell| ("2 bits", &small, cell, Fp8, false)).into_iter()
        .chain([(1, 1, false), (1, 2, true), (2, 0, false), (2, 2, true)].map(|cell| ("4 bits", &large, cell, Fp8, false)))
        .chain([Fp8, Bf16, I8, I8RopeI8, I4, I4RopeI8].map(|kv| ("2 bits", &small, (2, 0, true), kv, true)))
        // BMS pages have no graphs.
        .chain([I4m, I4mRopeI8].map(|kv| ("2 bits", &small, (2, 0, true), kv, false))).collect::<Vec<_>>();
    run_bounded_parallel(budget_cli_workers(), &cells, |&(label, dir, (gpus, ranks, fits), kv, graphs)| {
        let layout = format!("{label} GPUs={gpus} Sparks={ranks} {kv} graphs={graphs}");
        let report = cuteafd_loader::plan::open(dir.path()).unwrap().plan(&PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(ranks),
            layout: Some(LayoutOptions {
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                host_memory: Some(SimulatedHost::raptor().host_ram), workspace_manifest: Some(programs.to_owned()),
                mla_kv: kv, decode_graphs: graphs, expert_usage: true, ..Default::default() }),
            ..Default::default() }).unwrap_or_else(|error| panic!("{layout}: {error:#}"));
        assert_eq!(report.fits, fits, "{layout}: {:?}", report.hints);
        if !fits {
            // For want of memory, not of a program.
            assert!(report.hints.iter().any(|hint| hint.what.contains(" lacks ")), "{layout}: {:?}", report.hints);
            return;
        }
        let pool = report.solver_placement.as_ref().unwrap().pool_tokens;
        eprintln!("{layout}: {pool} tokens");
        assert!(report.decode_rows == 64 && pool >= 262_144, "{layout}, {pool} tokens");
    });
}

#[test]
fn installed_example_programs_plan_ling33() {
    assert_ling33_plans(&installed_example_programs(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into),
        std::path::Path::new(&std::env::var_os("HOME").expect("HOME"))));
}

#[test]
fn installed_example_programs_fail_on_missing_override_or_published_default() {
    let home = tempfile::tempdir().unwrap();
    let absent = home.path().join("absent/share/PROGRAMS.json");
    for path in [None, Some(absent.clone())] {
        let failed = std::panic::catch_unwind(|| installed_example_programs(path, home.path()));
        let error = failed.unwrap_err();
        let message = error.downcast_ref::<String>().unwrap();
        assert!(message.contains("PROGRAMS.json missing"), "{message}");
        assert!(message.contains("export-placement-inputs.py"), "{message}");
    }
    std::fs::create_dir_all(absent.parent().unwrap()).unwrap();
    std::fs::write(&absent, r#"{"schema":1,"programs":[]}"#).unwrap();
    let failed = std::panic::catch_unwind(|| installed_example_programs(Some(absent.clone()), home.path()));
    let error = failed.unwrap_err();
    assert!(error.downcast_ref::<String>().unwrap().contains("missing placement provenance"));
}

fn require_installed_hf_home(test_name: &str, hf_home: Option<std::ffi::OsString>) -> std::path::PathBuf {
    let Some(hf_home) = hf_home.filter(|value| !value.is_empty()).map(std::path::PathBuf::from) else {
        panic!("{test_name}: CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required (use --skip-live-planners only for an explicit opt-out)");
    };
    assert!(hf_home.is_dir(), "{test_name}: CUTEAFD_DEPLOYMENT_TEST_HF_HOME is not a directory: {}",
        hf_home.display());
    hf_home
}

fn require_installed_snapshot(scope: &str, model_id: &str, revision: Option<&str>,
    hf_home: &std::path::Path) -> std::path::PathBuf {
    installed_example_snapshot(model_id, revision, hf_home).unwrap_or_else(|| panic!(
        "{scope}: required checkpoint not installed in {}: {model_id}@{}",
        hf_home.display(), revision.unwrap_or("main")))
}

/// Program families that only a family's opt-in AOT scope exports
/// (`CUTEAFD_ENABLE_<FAMILY>_AOT`, off in the stock roles and the placement inputs).
const OPT_IN_PROGRAMS: &[(&str, &[&str])] = &[("qwen4_moe", &["qwen4moe"])];

/// Why the installed sweeps cannot exercise an example config yet, if they cannot:
/// - it pins no `MODEL_REVISION` (an unpublished draft) and no snapshot is installed;
/// - `programs` (when the sweep plans against one) lacks an opt-in program family its
///   installed checkpoint needs. The planner refuses such a launch; the reason names
///   what is missing.
///
/// A pinned config whose checkpoint is missing is never exempt, and an installed
/// checkpoint is always tested once its programs are there.
fn draft_config_exemption(config: &std::collections::BTreeMap<&str, &str>, hf_home: &std::path::Path,
    programs: Option<&std::path::Path>) -> Option<String> {
    let (model, revision) = (config["MODEL_ID"], config.get("MODEL_REVISION").copied());
    let Some(snapshot) = installed_example_snapshot(model, revision, hf_home) else {
        return revision.is_none().then(|| format!("{model}: unpinned draft checkpoint is not installed"));
    };
    opt_in_exemption(model, revision, installed_checkpoint_family(&snapshot), programs)
}

fn opt_in_exemption(model: &str, revision: Option<&str>, family: &str,
    programs: Option<&std::path::Path>) -> Option<String> {
    let (_, required) = OPT_IN_PROGRAMS.iter().find(|(id, _)| *id == family)?;
    let programs = programs?;
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(programs).unwrap()).unwrap();
    let present = manifest["programs"].as_array().into_iter().flatten()
        .filter_map(|program| program["family"].as_str()).collect::<std::collections::BTreeSet<_>>();
    let missing = required.iter().filter(|name| !present.contains(*name)).collect::<Vec<_>>();
    (!missing.is_empty()).then(|| format!("{model}@{}: {} needs opt-in programs {missing:?} absent from {}",
        revision.unwrap_or("main"), family, programs.display()))
}

#[test]
fn draft_config_exemption_covers_an_absent_checkpoint_only_when_unpinned() {
    let home = tempfile::tempdir().unwrap();
    let config = |pairs: &[(&'static str, &'static str)]| pairs.iter().copied()
        .collect::<std::collections::BTreeMap<_, _>>();
    assert!(draft_config_exemption(&config(&[("MODEL_ID", "test/draft")]), home.path(), None).is_some());
    // A pinned checkpoint that is missing stays a failure, never an exemption.
    assert!(draft_config_exemption(&config(&[("MODEL_ID", "test/live"), ("MODEL_REVISION", "abc")]),
        home.path(), None).is_none());
}

#[test]
fn qwen4_moe_exemption_names_the_missing_opt_in_programs() {
    let home = tempfile::tempdir().unwrap();
    let model = "Qwen/Qwen4-35B-A3B-FP8";
    let revision = "96ea0a8503cae69ab63ba4710bce595e50d2998e";
    let config = [("MODEL_ID", model), ("MODEL_REVISION", revision)]
        .into_iter().collect::<std::collections::BTreeMap<_, _>>();
    let snapshot = cuteafd_loader_io::model_cache_dir(home.path(), model).join("snapshots").join(revision);
    // A pinned missing checkpoint must not be exempt.
    assert!(draft_config_exemption(&config, home.path(), None).is_none());
    std::fs::create_dir_all(&snapshot).unwrap();
    // This is only the existing official config fixture, not a model/role receipt.
    std::fs::write(snapshot.join("config.json"),
        include_str!("../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json")).unwrap();
    assert!(draft_config_exemption(&config, home.path(), None).is_none());
    let manifest = home.path().join("PROGRAMS.json");
    std::fs::write(&manifest, r#"{"programs":[{"family":"qwen4"}]}"#).unwrap();
    let reason = draft_config_exemption(&config, home.path(), Some(&manifest)).unwrap();
    assert!(reason.contains(r#"qwen4_moe needs opt-in programs ["qwen4moe"] absent from"#));
    // Presence only removes the exemption; the actual installed sweep still
    // validates the bound ProgramKit and all runtime/placement contracts.
    std::fs::write(&manifest, r#"{"programs":[{"family":"qwen4moe"}]}"#).unwrap();
    assert!(draft_config_exemption(&config, home.path(), Some(&manifest)).is_none());
}

#[test]
fn installed_qwen_hybrid_min_sim_and_dual_publish_exact_layer_homes() {
    use cuteafd_loader::plan::testing::BudgetedPlanInput;
    use cuteafd_loader_placement::{placement::ExpertHome, placement::OnboardSetting};
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::MediaMode, plan::PlanOptions};
    let home = std::path::PathBuf::from(std::env::var_os("HOME").unwrap());
    let hf_home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").map(std::path::PathBuf::from)
        .unwrap_or_else(|| home.join(".cache/huggingface"));
    let programs = installed_example_programs(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into), &home);
    let snapshot = require_installed_snapshot("installed Qwen hybrid",
        "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1",
        Some("73a050c27b8c488c65acd6d1c74e45ff02be5fab"), &hf_home);
    let input = BudgetedPlanInput::open(&snapshot).unwrap();
    for (gpus, capacity, onboard) in [(1, 95u64 << 30, OnboardSetting::All),
        (1, 34_145_991_884, OnboardSetting::Auto), (2, 95u64 << 30, OnboardSetting::Layers(5)),
        (2, 95u64 << 30, OnboardSetting::Layers(0))] {
        let report = input.plan(&PlanOptions { placement: ExpertPlacement::Sparks { ranks: 4 },
            attention_placement: (gpus == 2).then_some(cuteafd_loader_placement::placement::AttentionPlacement::Layers),
            vision: MediaMode::Off, audio: MediaMode::Off,
            layout: Some(LayoutOptions { rtx_bytes: vec![capacity; gpus], head_split: gpus == 2,
                onboard: Some(onboard), native_mtp_layers: 0, host_cache_bytes: Some(0),
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), workspace_manifest: Some(programs.clone()),
                ..Default::default() }), ..Default::default() }).unwrap();
        assert!(report.executable(), "{}", cuteafd_loader_plan::plan::render(&report));
        let placement = report.solver_placement.as_ref().expect("admitted layer homes");
        let expected = match onboard { OnboardSetting::All => 48, OnboardSetting::Layers(count) => count,
            OnboardSetting::Auto => placement.onboard_layers };
        assert_eq!(placement.onboard_layers, expected);
        assert_eq!(placement.layers.len(), 48);
        assert_eq!(placement.layers.iter().filter(|layer| layer.experts == ExpertHome::Spark).count(), 48 - expected);
        for (layer, assignment) in placement.layers.iter().enumerate() {
            assert_eq!(assignment.experts, if layer >= expected { ExpertHome::Spark }
                else if gpus == 2 { ExpertHome::RtxTp2 } else { ExpertHome::RtxWhole { gpu: 0 } });
        }
        if expected == 0 && gpus == 2 {
            for rank in 0..2 {
                let owners = placement.items[rank].iter().filter(|item| item.group == "Qwen terminal exchange").collect::<Vec<_>>();
                assert_eq!(owners.len(), 1);
                assert_eq!(owners[0].bytes, if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() { 1024 } else { 768 });
            }
        }
    }
}

/// Drive one shipped config through the real launcher and the real planner;
/// only hardware and payload execution are stubbed.
fn installed_real_planner_launch(root: &std::path::Path, capture: &str, snapshot: &std::path::Path,
    example: &std::path::Path, programs: &std::path::Path, hf_home: &std::path::Path) {
    let temporary = tempfile::tempdir().unwrap();
    let interpreter = std::env::var_os("CUTEAFD_TEST_PYTHON")
        .expect("CUTEAFD_TEST_PYTHON must name the gate's venv Python for launcher checks");
    let private = tempfile::tempdir().unwrap();
    let output = launcher_command(interpreter, &private).args(["-I", "-c", r#"
import importlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts/tests'))
getattr(importlib.import_module('test_run_family_dispatch'), sys.argv[2])(*map(Path, sys.argv[3:]))
"#]).arg(root).arg(capture).arg(snapshot).arg(example).arg(env!("CARGO_BIN_EXE_cuteafd"))
        .arg(programs).arg(hf_home).arg(temporary.path()).output().unwrap();
    assert!(output.status.success(), "{} real launcher: {}", example.display(),
        String::from_utf8_lossy(&output.stderr));
}

/// The successful min-card smoke's native package must keep the same local prefix.
/// Called by the full-tier installed-example sweep, never an ignored/optional test.
fn installed_mimo_min_onboarding_matches_smoke(root: &std::path::Path,
    snapshot: &std::path::Path, example: &std::path::Path, programs: &std::path::Path) {
    let manifest = root.join("rust/crates/cuteafd-loader/tests/fixtures/mimo-flash-min-native-manifest.json");
    assert!(manifest.is_file(), "required MiMo native manifest fixture missing: {}", manifest.display());
    let output = test_command("timeout").args([HANG_GUARD_SECONDS, env!("CARGO_BIN_EXE_cuteafd"), "plan"])
        .arg(snapshot).args(["--deployment", "--config"]).arg(example)
        .args(["--rtx", "1", "--spark-ranks", "2", "--pool-tokens", "0", "--native-mtp-layers", "0",
            "--speculator", "dflash2", "--vision", "auto", "--audio", "auto", "--workspace-manifest"])
        .arg(programs).arg("--mimo-expert-manifest").arg(manifest)
        .output().unwrap();
    assert!(output.status.success(), "MiMo min installed native plan: {}", String::from_utf8_lossy(&output.stderr));
    let deployment: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(deployment["report"]["fits"], true, "{deployment}");
    // 15 layers under the retired 97% ceiling; the one-cap policy (#1440) admits a 16th
    // with the measured 575 MiB baseline and the named Ready owners charged.
    assert_eq!(deployment["report"]["onboard_layers"], 16, "measured min-card local prefix must not drift");
    assert!(deployment["memory_layout"]["pool_tokens"].as_u64().unwrap() >= 2_097_152);
    assert_eq!(deployment["prefill_unit_rows"], 2752);
    assert_eq!(deployment["prefill_waves"], 3);
    let lead = deployment["memory_layout"]["devices"].as_array().unwrap().iter()
        .find(|device| device["kind"] == "rtx" && device["index"] == 0).unwrap();
    let admitted = lead["items"].as_array().unwrap().iter()
        .map(|item| item["bytes"].as_u64().unwrap()).sum::<u64>();
    // Check named attribution, not a claim that one observed peak bounds traffic.
    let items = lead["items"].as_array().unwrap();
    assert!(items.iter().any(|item| item["group"] == "context+modules"
        && item["bytes"] == 575u64 << 20), "observer-subtracted baseline missing");
    // Post-Ready owners are named, not an opaque growth allowance: one driver
    // stream slab per rank and the portable driver page tables of the pinned
    // host prefix (ceil(32 GiB / 512 B) = 64 MiB), both charged once.
    assert!(items.iter().any(|item| item["bytes"] == 4u64 << 20
        && item["basis"] == "calibrated"
        && item["group"].as_str().is_some_and(|group| group.starts_with("mimo/driver-stream-slabs/gpu0"))),
        "driver stream slab missing");
    assert!(items.iter().any(|item| item["group"] == "driver page tables"
        && item["bytes"] == 64u64 << 20), "pinned prefix driver page tables missing");
    assert!(!items.iter().any(|item| item["group"].as_str()
        .is_some_and(|group| group.contains("post-ready runtime growth"))),
        "opaque post-Ready allowance returned");
    assert!(admitted <= lead["capacity_bytes"].as_u64().unwrap());
}

fn assert_unique_deployment_devices(deployment: &serde_json::Value, name: &str) {
    let devices = deployment["memory_layout"]["devices"].as_array().expect("device ledger");
    let mut identities = std::collections::BTreeSet::new();
    for device in devices {
        let identity = (device["kind"].as_str().unwrap(), device["index"].as_u64().unwrap());
        assert!(identities.insert(identity), "{name}: duplicate device ledger {identity:?}");
    }
    let report = &deployment["report"];
    let admitted = report["fits"] == true && report["placement_supported"] == true
        && deployment["wip_launchable"] == true;
    let awaiting_physical_sample = report["fits"] == false
        && report["placement_supported"] == true
        && deployment["wip_launchable"] == true
        && report["hints"].as_array().is_some_and(|hints| hints.iter().any(|hint|
            hint["what"].as_str().is_some_and(|what|
                what.contains("requires a physical device sample"))));
    if !admitted && !awaiting_physical_sample {
        assert!(devices.is_empty(), "{name}: refused deployment retains device allocations");
        assert_eq!(report["fits"], false, "{name}: non-admitted deployment is not a refusal");
        assert!(report["hints"].as_array().is_some_and(|hints| hints.iter().any(|hint|
            hint["what"].as_str().is_some_and(|what| !what.trim().is_empty()))),
            "{name}: refused deployment has no diagnostic hint");
        return;
    }
    if awaiting_physical_sample {
        assert!(!devices.is_empty(), "{name}: PMUL physical-sample deployment has no device ledger");
    }
    for role in deployment["spark_roles"].as_array().expect("solved Spark roles") {
        let rank = role["rank"].as_u64().unwrap();
        let device = devices.iter().find(|device| device["kind"] == "spark" && device["index"] == rank)
            .unwrap_or_else(|| panic!("{name}: Spark role {rank} has no device ledger"));
        assert!(device["worker_budget_bytes"].as_u64().is_some_and(|bytes| bytes > 0),
            "{name}: Spark role {rank} has no allocation ceiling");
    }
}

#[test]
fn deployment_device_audit_rejects_duplicate_physical_sparks() {
    let device = serde_json::json!({"kind": "spark", "index": 0, "worker_budget_bytes": 1024});
    let mut deployment = serde_json::json!({"memory_layout": {"devices": [device.clone()]},
        "report": {"fits": true, "placement_supported": true}, "wip_launchable": true,
        "spark_roles": [{"rank": 0, "experts": true}]});
    assert_unique_deployment_devices(&deployment, "unique");
    deployment["memory_layout"]["devices"].as_array_mut().unwrap().push(device);
    assert!(std::panic::catch_unwind(|| assert_unique_deployment_devices(&deployment, "duplicate")).is_err());
}

#[test]
fn deployment_device_audit_rejects_admitted_role_without_ledger() {
    let deployment = serde_json::json!({"memory_layout": {"devices": []},
        "report": {"fits": true, "placement_supported": true}, "wip_launchable": true,
        "spark_roles": [{"rank": 0, "experts": true}]});
    assert!(std::panic::catch_unwind(|| assert_unique_deployment_devices(&deployment, "missing")).is_err());
}

#[test]
fn deployment_device_audit_accepts_real_v41_missing_export_refusal() {
    // Audit-field projection of the installed V4.1 FP8-reply plan with the
    // immutable e3f6 inputs, which intentionally omit release-only V41_FP8_AOT.
    let deployment: serde_json::Value = serde_json::from_str(
        include_str!("v41-fp8-reply-refused-deployment.json")).unwrap();
    assert_eq!(deployment["family"], "deepseek_v41");
    assert_eq!(deployment["spark_roles"].as_array().unwrap().len(), 6);
    assert_eq!(deployment["report"]["placement_supported"], false);
    assert_eq!(deployment["wip_launchable"], false);
    assert!(deployment["report"]["hints"].as_array().unwrap().iter().any(|hint|
        hint["what"].as_str().is_some_and(|what| what.contains("missing V4.1 native FP8 allocation manifest"))));
    assert_unique_deployment_devices(&deployment, "real V4.1 missing export");
    for field in ["devices", "fits", "hints"] {
        let mut invalid = deployment.clone();
        match field {
            "devices" => invalid["memory_layout"][field] = serde_json::json!([
                {"kind": "spark", "index": 0, "worker_budget_bytes": 1024}]),
            "fits" => invalid["report"][field] = serde_json::json!(true),
            "hints" => invalid["report"][field] = serde_json::json!([]),
            _ => unreachable!(),
        }
        assert!(std::panic::catch_unwind(|| assert_unique_deployment_devices(&invalid, field)).is_err());
    }
}

#[test]
fn deployment_device_audit_accepts_pmul_awaiting_physical_sample_and_checks_ledgers() {
    let base = serde_json::json!({
        "memory_layout": {"devices": [
            {"kind": "rtx", "index": 0, "worker_budget_bytes": 1024},
            {"kind": "spark", "index": 0, "worker_budget_bytes": 2048}
        ]},
        "report": {
            "fits": false,
            "placement_supported": true,
            "hints": [{"what": "CUDA residency of the selected PMUL1x programs requires a physical device sample"}]
        },
        "wip_launchable": true,
        "spark_roles": [{"rank": 0, "experts": true}]
    });
    assert_unique_deployment_devices(&base, "pmul physical sample");
    let mut missing_hint = base.clone();
    missing_hint["report"]["hints"] = serde_json::json!([{"what": "unrelated failure"}]);
    assert!(std::panic::catch_unwind(|| assert_unique_deployment_devices(&missing_hint, "no sample hint")).is_err());
    let mut unsupported = base.clone();
    unsupported["report"]["placement_supported"] = serde_json::json!(false);
    assert!(std::panic::catch_unwind(|| assert_unique_deployment_devices(&unsupported, "unsupported")).is_err());
    let mut missing_spark = base;
    missing_spark["memory_layout"]["devices"].as_array_mut().unwrap().pop();
    assert!(std::panic::catch_unwind(|| assert_unique_deployment_devices(&missing_spark, "missing spark")).is_err());
}

fn assert_v41_sim5090_head_pools(root: &std::path::Path, snapshot: &std::path::Path,
    programs: &std::path::Path, hf_home: &std::path::Path) {
    let matrix: serde_json::Value = serde_json::from_slice(&std::fs::read(
        root.join("scripts/tests/fixtures/retired-gate-cards.json")).unwrap()).unwrap();
    let entry = matrix["entries"].as_array().unwrap().iter()
        .find(|entry| entry["name"] == "v41-flash-sim5090").unwrap();
    let mut config = std::fs::read_to_string(root.join(entry["config"].as_str().unwrap())).unwrap();
    for (key, value) in entry["set"].as_object().unwrap() {
        config.push_str(&format!("\n{key}={}\n", value.as_str().unwrap()));
    }
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("sim5090.config");
    std::fs::write(&path, config).unwrap();
    let cap = entry["set"]["GPU_MEMORY_CAP"].as_str().unwrap();
    let context = entry["set"]["MAX_CONTEXT_TOKENS"].as_str().unwrap();
    let ranks = entry["set"]["SPARK_COUNT"].as_str().unwrap();
    let speculator = entry["set"]["SPECULATOR"].as_str().unwrap();
    let concurrency = cuteafd_core::serving_capacity::default_concurrency(
        cap.parse::<cuteafd_core::memory_policy::Size>().unwrap().0).to_string();
    for head in ["all", "packed"] {
        let output = test_command("timeout").args([HANG_GUARD_SECONDS, env!("CARGO_BIN_EXE_cuteafd"), "plan"])
            .arg(snapshot).arg("--config").arg(&path).arg("--workspace-manifest").arg(programs)
            .arg("--hf-home").arg(hf_home)
            .args(["--layout", "--json", "--require-ready", "--gpu-memory-cap", cap,
                "--spark-ranks", ranks, "--available-sparks", ranks, "--speculator", speculator,
                "--max-context-tokens", context, "--concurrency", &concurrency,
                "--vision", "spark", "--audio", "off"])
            .env("CUTEAFD_V41_FP8_HEAD", head).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        let report: serde_json::Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|error| panic!("sim5090 {head}: {error}; {stderr}"));
        assert!(output.status.success(), "sim5090 {head}: {stderr}; {:?}", report["hints"]);
        let pool = report["memory_layout"]["pool_tokens"].as_u64().unwrap();
        let policy = &report["phase_ledger"]["pool_policy"];
        assert_eq!(policy["target"], 2_097_152, "sim5090 {head}: {report}");
        assert!(pool >= context.parse::<u64>().unwrap(), "sim5090 {head}: {report}");
    }
}

#[test]
fn v41_sim5090_overlay_uses_uniform_target_and_memory_pool_for_all_and_packed() {
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
    let snapshot = tempfile::tempdir().unwrap();
    cuteafd_loader_placement::plan::testing::write_v41_snapshot(snapshot.path());
    let programs = cuteafd_loader_placement::plan::testing::write_v41_workspaces(snapshot.path());
    assert_v41_sim5090_head_pools(&root, snapshot.path(), &programs, snapshot.path());
}

#[test]
fn installed_mimo_min_onboarding_is_eligible() {
    let hf_home = require_installed_hf_home("installed_mimo_min_onboarding_is_eligible",
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"));
    let home = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"));
    let programs = installed_example_programs(
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into), &home);
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
    let example = root.join("examples/configs/mimo-v26-flash-mxfp4-min.config");
    let raw = std::fs::read_to_string(&example).unwrap();
    let config = raw.lines().filter_map(|line| line.split_once('='))
        .collect::<std::collections::BTreeMap<_, _>>();
    let snapshot = require_installed_snapshot("MiMo min", config["MODEL_ID"],
        config.get("MODEL_REVISION").copied(), &hf_home);
    let output = test_command("timeout").args([HANG_GUARD_SECONDS, env!("CARGO_BIN_EXE_cuteafd"), "plan"])
        .arg(snapshot).args(["--deployment", "--config"]).arg(example)
        .args(["--rtx", "1", "--spark-ranks", "2", "--pool-tokens", "0", "--native-mtp-layers", "0",
            "--speculator", "dflash2", "--vision", "auto", "--audio", "auto", "--workspace-manifest"])
        .arg(programs).output().unwrap();
    assert!(output.status.success(), "MiMo installed package: {}", String::from_utf8_lossy(&output.stderr));
    let deployment: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(deployment["report"]["fits"], true, "{deployment}");
    assert!(deployment["report"]["onboard_layers"].as_u64().unwrap() > 0,
        "published native package must not silently disable MiMo onboarding: {deployment}");
}

fn installed_launcher_memory_args(root: &std::path::Path, configured_cap: &str,
    family: &str) -> Vec<String> {
    // Use the launcher's resolver and GiB conversion, not the direct CLI's 80 GiB default.
    let output = test_command("timeout").args([HANG_GUARD_SECONDS, "bash", "-c", r#"
repo_root="$1"
source "$repo_root/scripts/lib/release-common.sh"
profile="$(release_coordinator_profile "$2" "$3")" || exit
read -r cap concurrency <<<"$profile"
printf '%s %s' "$cap" "$(release_gib "$cap")"
"#, "installed-launcher-budget"]).arg(root)
        .arg(cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES.to_string())
        .arg(configured_cap).output().unwrap();
    assert!(output.status.success(), "launcher memory profile: {}", String::from_utf8_lossy(&output.stderr));
    let values = String::from_utf8(output.stdout).unwrap().split_whitespace()
        .map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(values.len(), 2, "launcher memory profile must return cap bytes and GiB");
    let mut args = vec!["--gpu-memory-cap".into(), values[0].clone()];
    // ERNIE admits against the physical ceiling directly. Its launcher
    // omits the separate coordinator weight budget; the CLI rejects it.
    if family != "ernie55_flash" {
        args.extend(["--coordinator-weight-budget-gib".into(), values[1].clone()]);
    }
    args
}

#[test]
fn installed_example_memory_args_share_launcher_profile_and_weight_budget() {
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
    let physical = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
    for (configured, expected) in [("", physical), ("32GiB", 32u64 << 30), ("128GiB", physical)] {
        let args = installed_launcher_memory_args(&root, configured, "glm5");
        assert_eq!(args[1].parse::<u64>().unwrap(), expected);
        assert_eq!(args[3].parse::<f64>().unwrap(), expected as f64 / (1u64 << 30) as f64);
        let ernie = installed_launcher_memory_args(&root, configured, "ernie55_flash");
        assert_eq!(ernie, args[..2], "ERNIE must receive only the physical ceiling");
    }
}

#[test]
fn installed_launcher_and_direct_config_resolver_parity() {
    installed_resolver_parity(&["qwen35-9b-bf16-min.config"]);
}

#[test]
fn installed_moe_launcher_and_direct_config_resolver_parity() {
    installed_resolver_parity(&["step5-exl3-k4-mc-min.config"]);
}

fn installed_resolver_parity(names: &[&str]) {
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
    let hf_home = require_installed_hf_home("installed_launcher_and_direct_config_resolver_parity",
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"));
    let programs = installed_example_programs(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into),
        &std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME")));
    let examples = names.iter().map(|name| root.join("examples/configs").join(name));
    let mut cases = Vec::new();
    for example in examples {
        let raw = std::fs::read_to_string(&example).unwrap();
        let config = raw.lines().filter_map(|line| line.split_once('=')).collect::<std::collections::BTreeMap<_, _>>();
        if let Some(reason) = draft_config_exemption(&config, &hf_home, Some(programs.as_path())) {
            eprintln!("resolver parity: exempt {}: {reason}", example.display());
            continue;
        }
        let snapshot = require_installed_snapshot(example.to_str().unwrap(), config["MODEL_ID"], config.get("MODEL_REVISION").copied(), &hf_home);
        cases.push(serde_json::json!({
            "snapshot": snapshot,
            "example": example,
        }));
    }
    assert!(!cases.is_empty(), "resolver parity found zero non-exempt live example configs");
    let temporary = tempfile::tempdir().unwrap();
    let manifest = temporary.path().join("resolver-parity-cases.json");
    std::fs::write(&manifest, serde_json::to_vec(&cases).unwrap()).unwrap();
    let interpreter = std::env::var_os("CUTEAFD_TEST_PYTHON")
        .expect("CUTEAFD_TEST_PYTHON must name the gate's venv Python for launcher checks");
    let private = tempfile::tempdir().unwrap();
    let workers = budget_cli_workers();
    let output = launcher_command(interpreter, &private).args(["-I", "-c", r#"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts/tests'))
from test_run_family_dispatch import capture_resolver_config_parity_batch
capture_resolver_config_parity_batch(
    Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
    Path(sys.argv[5]), Path(sys.argv[6]), int(sys.argv[7]),
)
"#]).arg(&root).arg(&manifest).arg(env!("CARGO_BIN_EXE_cuteafd"))
        .arg(&programs).arg(&hf_home).arg(temporary.path()).arg(workers.to_string())
        .output().unwrap();
    assert!(output.status.success(), "resolver parity batch ({} configs, {} workers): {}",
        cases.len(), workers, String::from_utf8_lossy(&output.stderr));
}

/// A paired kit binds its own union manifest. Never replace the validated
/// publication for another family, or search WIP slots for a substitute.
fn installed_qwen4_moe_companion(root: &std::path::Path, programs: &std::path::Path,
    home: &std::path::Path, private: &tempfile::TempDir, required: bool) -> Option<std::path::PathBuf> {
    let store = installed_builds_root(home).join("qwen4moe-placement-inputs");
    match store.symlink_metadata() {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            assert!(!required, "required Qwen4 MoE companion absent at {}", store.display());
            eprintln!("Qwen4 MoE companion absent at {}. Missing opt-in programs remain exempt.", store.display());
            return None;
        }
        entry => assert!(entry.unwrap().is_dir(), "invalid Qwen4 MoE store: {}", store.display()),
    }
    let interpreter = std::env::var_os("CUTEAFD_TEST_PYTHON").expect("gate venv Python");
    let directory = private.path().join("companion");
    let output = launcher_command(interpreter, private).args(["-I", "-B"])
        .arg(root.join("scripts/build/qwen4moe-placement-inputs.py"))
        .arg("--store").arg(store).args(["resolve", "--programs"]).arg(programs)
        .arg("--output").arg(&directory).output().unwrap();
    eprint!("{}", String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success(), "failed to verify Qwen4 MoE placement companion");
    let present = directory.try_exists().unwrap();
    assert!(present || !required, "no matching Qwen4 MoE companion for {}", programs.display());
    present.then(|| directory.join("PROGRAMS.json"))
}

#[test]
fn qwen4_moe_companion_respects_private_home_and_rejects_broken_store() {
    let home = tempfile::tempdir().unwrap();
    let private = tempfile::tempdir().unwrap();
    let store = installed_builds_root(home.path()).join("qwen4moe-placement-inputs");
    assert!(store.starts_with(home.path()));
    let resolve = |required| installed_qwen4_moe_companion(home.path(), home.path(), home.path(), &private, required);
    assert!(resolve(false).is_none());
    assert!(std::panic::catch_unwind(|| resolve(true)).is_err());
    std::fs::create_dir_all(store.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink("missing", &store).unwrap();
    assert!(std::panic::catch_unwind(|| resolve(false)).is_err());
}

fn run_installed_example_deployments(hf_home: Option<std::ffi::OsString>,
    programs_override: Option<std::path::PathBuf>, home: &std::path::Path,
    root: &std::path::Path) {
    let hf_home = require_installed_hf_home(
        "installed_example_deployments_publish_executable_prefill_shapes", hf_home);
    let programs = installed_example_programs(programs_override, home);
    eprintln!("installed example PROGRAMS: {}", programs.display());
    let private = tempfile::tempdir().unwrap();
    let companion = installed_qwen4_moe_companion(root, &programs, home, &private,
        std::env::var_os("CUTEAFD_REQUIRE_QWEN4MOE_COMPANION").is_some());
    let matrix: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("benchmarks/current-matrix.json")).unwrap()).unwrap();
    let retired = retired_configs(&matrix);
    let mut examples = std::fs::read_dir(root.join("examples/configs")).unwrap()
        .map(|entry| entry.unwrap().path()).filter(|path|
            path.extension().is_some_and(|extension| extension == "config")
            && !retired.contains(path.strip_prefix(root).unwrap().to_str().unwrap()))
        .collect::<Vec<_>>();
    examples.sort();
    assert!(!examples.is_empty(), "no example configs found");
    let total = examples.len();
    let tested = std::sync::atomic::AtomicUsize::new(0);
    let exempt = std::sync::Mutex::new(Vec::new());
    let families = std::sync::Mutex::new(std::collections::BTreeSet::new());
    run_bounded_parallel(budget_cli_workers(), &examples, |example| {
        let raw = std::fs::read_to_string(example).unwrap();
        let config = raw.lines().filter_map(|line| line.split_once('='))
            .collect::<std::collections::BTreeMap<_, _>>();
        let name = example.file_name().unwrap().to_str().unwrap();
        let model = config["MODEL_ID"];
        let revision = config.get("MODEL_REVISION").copied();
        let Some(snapshot) = installed_example_snapshot(model, revision, &hf_home) else {
            assert!(revision.is_none(), "{name}: required checkpoint not installed: {model}@{revision:?}");
            eprintln!("{name}: exempt: {model} unpinned draft checkpoint is not installed");
            exempt.lock().unwrap().push(name.to_owned());
            return;
        };
        let family = installed_checkpoint_family(&snapshot);
        let qwen = companion.as_ref().filter(|_| family == "qwen4_moe");
        let manifest = qwen.unwrap_or(&programs);
        if let Some(reason) = opt_in_exemption(model, revision, family, Some(manifest)) {
            assert!(qwen.is_none(), "{name}: verified companion cannot be exempt: {reason}");
            eprintln!("{name}: exempt: {reason}");
            exempt.lock().unwrap().push(name.to_owned());
            return;
        }
        let capture = [
            (&["step5-fp8-max.config"][..], "capture_step5_real_planner_launch"),
            (&["glm53-flash-exl3-k4-mc-k6-min.config", "glm53-flash-exl3-k4-mc-k6-max.config"][..],
              "capture_glm_flash_real_planner_launch"),
            (&["qwen35-9b-bf16-min.config", "qwen38-27b-bf16-min.config",
              "qwen38-27b-fp8-min.config"][..], "capture_qwen_real_planner_launch"),
            (&["mimo-v26-flash-mxfp4-min.config", "mimo-v26-flash-mxfp4-max.config",
              "mimo-v26-pro-mxfp4-min.config", "mimo-v26-pro-mxfp4-max.config"][..], "capture_mimo_real_planner_launch"),
            (&["deepseek-v4-flash-mxfp4-min.config", "deepseek-v4-pro-exl3-max.config"][..],
              "capture_v4_real_planner_launch"),
        ].into_iter().find_map(|(names, capture)| names.contains(&name).then_some(capture));
        if let Some(capture) = capture {
            installed_real_planner_launch(root, capture, &snapshot, example, &programs, &hf_home);
        }
        if name == "mimo-v26-flash-mxfp4-min.config" {
            installed_mimo_min_onboarding_matches_smoke(root, &snapshot, example, &programs);
        }
        if config.get("MODEL_ID").is_some_and(|id| id.contains("DeepSeek-V4.1")) {
            if name == "v41-flash-1214-min.config" {
                assert_v41_sim5090_head_pools(root, &snapshot, &programs, &hf_home);
            }
            let temporary = tempfile::tempdir().unwrap();
            let interpreter = std::env::var_os("CUTEAFD_TEST_PYTHON")
                .expect("CUTEAFD_TEST_PYTHON must name the gate's venv Python for launcher checks");
            let private = tempfile::tempdir().unwrap();
            let output = launcher_command(interpreter, &private).args(["-I", "-c", r#"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts/tests'))
from test_run_family_dispatch import capture_v41_real_planner_launch
capture_v41_real_planner_launch(*map(Path, sys.argv[2:]))
"#]).arg(root).arg(&snapshot).arg(example).arg(env!("CARGO_BIN_EXE_cuteafd"))
                .arg(&programs).arg(&hf_home).arg(temporary.path()).output().unwrap();
            assert!(output.status.success(), "{name} real launcher: {}", String::from_utf8_lossy(&output.stderr));
        }
        if name.starts_with("kimi-k31-exl3-k2-mc-") {
            let temporary = tempfile::tempdir().unwrap();
            let interpreter = std::env::var_os("CUTEAFD_TEST_PYTHON")
                .expect("CUTEAFD_TEST_PYTHON must name the gate's venv Python for launcher checks");
            let private = tempfile::tempdir().unwrap();
            let output = launcher_command(interpreter, &private).args(["-I", "-c", r#"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts/tests'))
from test_run_family_dispatch import capture_kimi_real_planner_launch
capture_kimi_real_planner_launch(*map(Path, sys.argv[2:]))
"#]).arg(root).arg(&snapshot).arg(example).arg(env!("CARGO_BIN_EXE_cuteafd"))
                .arg(&programs).arg(&hf_home).arg(temporary.path()).output().unwrap();
            assert!(output.status.success(), "{name} real launcher: {}", String::from_utf8_lossy(&output.stderr));
        }
        if ["qwen38-exl3-min.config", "qwen38-nvfp4-min.config"].contains(&name) {
            let temporary = tempfile::tempdir().unwrap();
            let interpreter = std::env::var_os("CUTEAFD_TEST_PYTHON")
                .expect("CUTEAFD_TEST_PYTHON must name the gate's venv Python for launcher checks");
            let private = tempfile::tempdir().unwrap();
            let output = launcher_command(interpreter, &private).args(["-I", "-c", r#"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts/tests'))
from test_run_family_dispatch import capture_qwen4_real_planner_launch, capture_qwen4_real_spark_launch
args = list(map(Path, sys.argv[2:]))
capture_qwen4_real_planner_launch(*args)
if args[1].name == "qwen38-exl3-min.config":
    args[-1] = args[-1] / "four-sparks"
    capture_qwen4_real_spark_launch(*args)
"#]).arg(root).arg(&snapshot).arg(example).arg(env!("CARGO_BIN_EXE_cuteafd"))
                .arg(&programs).arg(&hf_home).arg(temporary.path()).output().unwrap();
            assert!(output.status.success(), "{name} real launcher: {}", String::from_utf8_lossy(&output.stderr));
        }
        let mut command = test_command("timeout");
        command.args([HANG_GUARD_SECONDS, env!("CARGO_BIN_EXE_cuteafd"), "plan", config["MODEL_ID"],
            "--deployment", "--config"]).arg(example)
            .args(["--rtx", config["RTX_GPUS"], "--vision", "off", "--audio", "off",
                "--speculator", "off", "--hf-home"]).arg(&hf_home)
            .env("HF_HOME", &hf_home);
        if let Some(revision) = config.get("MODEL_REVISION") {
            command.args(["--revision", revision]);
        }
        for (key, flag) in [("PREFILL_ROWS", "--prefill-rows"), ("PREFILL_BATCH_TOKENS", "--prefill-rows"),
            ("PREFILL_WAVES", "--prefill-waves"), ("PREFILL_SPAN_ROWS", "--prefill-span-rows"),
            ("EXLR8_MANIFEST", "--exlr8-manifest")] {
            if let Some(value) = config.get(key) { command.args([flag, value]); }
        }
        command.arg("--workspace-manifest").arg(manifest)
            .args(installed_launcher_memory_args(root, config.get("GPU_MEMORY_CAP").copied().unwrap_or(""), family));
        let start = std::time::Instant::now();
        let (output, cpu) = output_with_cpu(&mut command);
        let elapsed = start.elapsed();
        eprintln!("installed plan: {name} wall_seconds={:.3} cpu_seconds={:.3}", elapsed.as_secs_f64(), cpu.as_secs_f64());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{name}: {stderr}");
        let limit = cuteafd_loader_placement::plan::testing::PLAN_CPU_LIMIT;
        assert!(cpu < limit, "{name}: plan used {cpu:?} of CPU time (limit {limit:?}) in {elapsed:?}");
        let deployment = release_accepts_prefill(&output.stdout);
        if qwen.is_some() {
            let report = &deployment["report"];
            assert_eq!(deployment["family"], "qwen4_moe", "{name}");
            assert!(report["placement_supported"] == true && report["fits"] == true
                && deployment["wip_launchable"] == true, "{name}: {}", report["hints"]);
        }
        assert_unique_deployment_devices(&deployment, name);
        // A refusal can still carry a valid prefill shape. Both installed Ergo
        // formats must bind their union programs on the simulated host.
        if deployment["family"] == "ergo" {
            let report = &deployment["report"];
            assert!(report["placement_supported"] == true && report["fits"] == true
                && deployment["wip_launchable"] == true, "{name}: {}", report["hints"]);
        }
        if let Some(items) = deployment["report"]["host_ledger"]["items"].as_array() {
            for item in items {
                let group = item["group"].as_str().unwrap_or_default().to_ascii_lowercase();
                assert!(!group.contains("push") && group != "staging/coordinator-dense-status"
                    && group != "staging/coordinator-expert-scales",
                    "{name}: checkpoint push staging leaked into host admission: {item}");
            }
        }
        tested.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        families.lock().unwrap().insert(deployment["family"].as_str().unwrap().to_owned());
        eprintln!("{name}: {} unit_rows={} waves={} slots={} span_rows={}", deployment["family"],
            deployment["prefill_unit_rows"], deployment["prefill_waves"], deployment["prefill_slots"],
            deployment["prefill_span_rows"]);
    });
    let tested = tested.load(std::sync::atomic::Ordering::Relaxed);
    let mut exempt = exempt.into_inner().unwrap();
    exempt.sort();
    let families = families.into_inner().unwrap();
    assert_eq!(tested + exempt.len(), total);
    eprintln!("installed example deployments: {tested} tested, {total} configs, exempt={exempt:?}, families={families:?}");
}

#[test]
fn installed_example_deployments_publish_executable_prefill_shapes() {
    // cpu-gate --full enables the installed inventory; sparse fixtures always run.
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
    run_installed_example_deployments(
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"),
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into),
        &std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME")),
        &root);
}

fn installed_checkpoint_family(snapshot: &std::path::Path) -> &'static str {
    installed_checkpoint_detect(snapshot).id()
}

fn installed_checkpoint_detect(snapshot: &std::path::Path) -> &'static dyn cuteafd_loader_plan::plan::family::Family {
    use cuteafd_loader_placement::plan::{checkpoint, Checkpoint};

    // Family detection is configuration-only; never read model payloads here.
    let checkpoint = Checkpoint { view: None, config: serde_json::from_slice(
        &std::fs::read(snapshot.join(checkpoint::plain_config_name(snapshot))).unwrap()).unwrap(), snapshot: snapshot.to_owned(),
        quantize_config: None, weight_map: Default::default(), tensors: Vec::new(),
        missing_shards: Vec::new(), shard_bytes: 0 };
    cuteafd_loader::plan::family_registry::detect(&checkpoint).expect("installed checkpoint family")
}

fn retired_configs(matrix: &serde_json::Value) -> std::collections::BTreeSet<String> {
    matrix["retired"].as_array().unwrap().iter()
        .map(|entry| entry["config"].as_str().unwrap().to_owned()).collect()
}

fn selected_report_exlr8_manifest(report: &serde_json::Value, path: &std::path::Path) -> Option<String> {
    let mut selected: Option<String> = None;
    for entry in report["server"]["configuration"]["settings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|setting| setting["name"] == "exlr8-manifest")
    {
        let value = match entry.get("value") {
            None | Some(serde_json::Value::Null) => continue,
            Some(serde_json::Value::String(value)) if value.is_empty() => continue,
            Some(serde_json::Value::String(value)) => value.as_str(),
            Some(other) => panic!("{}: exlr8-manifest setting must be a string, found {other}", path.display()),
        };
        if let Some(previous) = &selected {
            assert_eq!(previous, value,
                "{}: conflicting exlr8-manifest settings {previous:?} vs {value:?}", path.display());
        } else {
            selected = Some(value.to_owned());
        }
    }
    selected
}

fn live_release_entries(root: &std::path::Path, matrix: &serde_json::Value) -> Vec<serde_json::Value> {
    let mut entries = Vec::new();
    let supplemental = matrix["supplemental"].as_array().into_iter().flatten();
    for cell in matrix["cells"].as_array().unwrap().iter().chain(supplemental) {
        for column in ["1rtx", "2rtx"] {
            let card = &cell[column];
            if card["status"] != "current" { continue; }
            let report_path = root.join(card["report"].as_str().unwrap()).join("report.json");
            let report: serde_json::Value = serde_json::from_slice(&std::fs::read(&report_path)
                .unwrap_or_else(|error| panic!("{}: {error}", report_path.display()))).unwrap();
            let revision = report["server"]["revision"].as_str().filter(|revision| !revision.is_empty())
                .unwrap_or_else(|| panic!("{}: required pinned revision missing", report_path.display()));
            let ranks = report["server"]["hardware"]["sparks"].as_array().map_or(0, Vec::len);
            let exlr8_manifest = selected_report_exlr8_manifest(&report, &report_path);
            entries.push(serde_json::json!({"name": card["report"], "model": cell["checkpoint"],
                "revision": revision, "ranks": ranks, "exlr8_manifest": exlr8_manifest}));
        }
    }
    assert!(!entries.is_empty(), "no live current-matrix release cells found");
    entries
}

fn validate_release_matrix_snapshot_recipes(
    snapshot: &std::path::Path,
    exlr8_manifest: Option<&str>,
    cells: &[(String, usize)],
) -> usize {
    use cuteafd_loader_placement::plan::{
        checkpoint::{CheckpointView, CoreView, Exlr8Codec},
        exlr8, format, Checkpoint,
    };
    use cuteafd_loader_plan::plan::spec::{Component, FfnKind};

    // Exercise production recipe construction from real tensor headers without
    // running the unrelated memory-placement search for every matrix entry.
    let view = CheckpointView::select_with_manifest(snapshot, CoreView::Original, exlr8_manifest)
        .unwrap_or_else(|error| panic!("{}: select_with_manifest({exlr8_manifest:?}): {error:#}", snapshot.display()));
    let checkpoint = Checkpoint::open_view(&view)
        .unwrap_or_else(|error| panic!("{}: Checkpoint::open_view: {error:#}", snapshot.display()));
    let family = cuteafd_loader::plan::family_registry::detect(&checkpoint)
        .unwrap_or_else(|| panic!("{}: unrecognized checkpoint family", snapshot.display()));
    let model = family.open(&checkpoint)
        .unwrap_or_else(|error| panic!("{}: family.open: {error}", snapshot.display()));
    let Some(moe) = model.spec().moe.as_ref() else {
        return cells.len();
    };
    let routed_with_roles = checkpoint.tensors.iter().filter_map(|tensor| {
        let role = family.classify(model.spec(), &tensor.meta.name)?;
        (role.component == Component::RoutedExpert).then_some((tensor, role))
    }).collect::<Vec<_>>();

    if view.hybrid_codec() == Some(Exlr8Codec::Pmul1xF16K1p5) {
        // PMUL1x-F16 K1.5 (both native EXLR8 v4 and MC-hybrid) stores physical layer records
        // including U64 checksum tables that are validated by the EXLR8 v4 / PMUL1x loaders
        // rather than generic per-projection format::detect / spark_package_recipe.
        assert!(checkpoint.missing_shards.is_empty(),
            "{}: PMUL1x snapshot has missing shards: {:?}", snapshot.display(), checkpoint.missing_shards);
        let expected_moe_layers: std::collections::BTreeSet<usize> = model.spec().layers.iter()
            .enumerate()
            .filter_map(|(layer, spec)| matches!(spec.ffn, FfnKind::Moe).then_some(layer))
            .collect();
        assert!(!expected_moe_layers.is_empty(), "{}: PMUL1x model has no MoE layers", snapshot.display());
        assert!(!routed_with_roles.is_empty(), "{}: PMUL1x snapshot has no classified routed tensors", snapshot.display());
        let mut routed_layers = std::collections::BTreeSet::new();
        for (tensor, role) in &routed_with_roles {
            let layer = role.layer.unwrap_or_else(|| {
                panic!("{}: PMUL1x routed tensor {} has no layer assignment", snapshot.display(), tensor.meta.name)
            });
            routed_layers.insert(layer);
        }
        assert_eq!(routed_layers, expected_moe_layers,
            "{}: PMUL1x routed headers do not cover every MoE layer", snapshot.display());
        assert_eq!(moe.experts, exlr8::pmul1x::EXPERTS, "{}: PMUL1x expert count mismatch", snapshot.display());
        assert_eq!(moe.intermediate, exlr8::pmul1x::INTERMEDIATE, "{}: PMUL1x intermediate mismatch", snapshot.display());
        let layout = if view.is_native_exlr8_v4() {
            assert!(exlr8::v4::recognizes(snapshot).unwrap(),
                "{}: native EXLR8 v4 view disagrees with exlr8::v4::recognizes", snapshot.display());
            let selected = view.exlr8_v4_manifest()
                .expect("native EXLR8 v4 view must retain its validated manifest identity");
            assert_eq!(exlr8_manifest, Some(selected.name.as_str()),
                "{}: report exlr8-manifest {:?} disagrees with selected {:?}",
                snapshot.display(), exlr8_manifest, selected.name);
            let mut shared_layers = std::collections::BTreeSet::new();
            for tensor in &checkpoint.tensors {
                if let Some(role) = family.classify(model.spec(), &tensor.meta.name)
                    .filter(|role| role.component == Component::SharedExpert)
                {
                    let layer = role.layer.unwrap_or_else(|| {
                        panic!("{}: native EXLR8 v4 shared tensor {} has no layer assignment",
                            snapshot.display(), tensor.meta.name)
                    });
                    shared_layers.insert(layer);
                }
            }
            assert_eq!(shared_layers, expected_moe_layers,
                "{}: native EXLR8 v4 shared K2 headers do not cover every MoE layer", snapshot.display());
            for tp in [1, 2] {
                exlr8::v4::SharedPmulK2Layout::for_rank(0, tp)
                    .unwrap_or_else(|error| panic!("{}: SharedPmulK2Layout tp={tp}: {error:#}", snapshot.display()));
            }
            exlr8::pmul1x::Pmul1xSourceLayout::NativeExlr8V4
        } else {
            assert!(view.is_mc(), "{}: non-native PMUL1x view must be MC-hybrid", snapshot.display());
            assert!(!exlr8::v4::recognizes(snapshot).unwrap(),
                "{}: MC-hybrid snapshot unexpectedly recognized as native EXLR8 v4", snapshot.display());
            assert!(exlr8_manifest.is_none(),
                "{}: MC-hybrid PMUL1x must not select an EXLR8 manifest", snapshot.display());
            exlr8::pmul1x::Pmul1xSourceLayout::McHybrid
        };
        let catalog = view.pmul1x_catalog().unwrap_or_else(|error| {
            panic!("{}: PMUL1x catalog ({layout:?}): {error:#}", snapshot.display())
        });
        assert_eq!(catalog.layout(), layout, "{}: PMUL1x catalog layout mismatch", snapshot.display());
        assert!(!catalog.identity().is_empty(), "{}: empty PMUL1x catalog identity", snapshot.display());
        let first_layer = *expected_moe_layers.first().unwrap();
        let last_layer = *expected_moe_layers.last().unwrap();
        assert!(
            catalog.layer(last_layer).is_ok() && catalog.layer(last_layer + 1).is_err(),
            "{}: PMUL1x catalog layer range disagrees with expected MoE layers {first_layer}..={last_layer}",
            snapshot.display()
        );
        for (entry_name, ranks) in cells {
            let world = if *ranks == 0 { 1 } else { *ranks };
            assert!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&world),
                "{entry_name}: unsupported PMUL1x Spark world {world}");
            for rank in 0..world {
                exlr8::residency::pmul1x::PmulRankData::layout(first_layer, world, rank)
                    .unwrap_or_else(|error| panic!("{entry_name}: PMUL1x layout world={world} rank={rank}: {error:#}"));
            }
        }
        return cells.len();
    }

    if view.is_legacy_exlr8().unwrap() {
        // Legacy EXLR8 v2 is admitted by exlr8_native_plan, not spark_recipe.
        assert!(exlr8::recognizes(snapshot).unwrap(),
            "{}: legacy EXLR8 view disagrees with exlr8::recognizes", snapshot.display());
        if let Some(manifest) = exlr8_manifest {
            exlr8::manifest_identity(snapshot, manifest)
                .unwrap_or_else(|error| panic!("{}: invalid EXLR8 v2 manifest {manifest:?}: {error:#}", snapshot.display()));
        }
        assert!(routed_with_roles.is_empty(),
            "{}: legacy EXLR8 v2 unexpectedly exposed generic routed tensors", snapshot.display());
        return cells.len();
    }

    assert!(view.hybrid_codec().is_none(),
        "{}: unhandled hybrid EXLR8 codec {:?}", snapshot.display(), view.hybrid_codec());
    assert!(!exlr8::recognizes(snapshot).unwrap() && !exlr8::v4::recognizes(snapshot).unwrap(),
        "{}: EXLR8 snapshot bypassed EXLR8 validation", snapshot.display());

    let tensors = routed_with_roles.into_iter().map(|(tensor, _)| tensor.clone()).collect::<Vec<_>>();
    let mut packages = std::collections::BTreeSet::new();
    let mut local_only = std::collections::BTreeSet::new();
    for members in format::group_by_stem(&tensors).values() {
        let operand = format::detect(members).unwrap();
        if let Some(contract) = model.experts(&operand) {
            // A family whose contract declares no Spark world and a local package
            // (Inkling 2 Mini, TP1 on the RTX, 0 Sparks) has no Spark recipe to parse.
            if contract.spark_worlds.is_empty() && contract.local.is_ok() {
                local_only.insert(contract.package);
            } else { packages.insert(contract.package); }
        }
    }
    for (entry_name, ranks) in cells {
        assert!(!packages.is_empty() || !local_only.is_empty(), "{entry_name}: missing routed recipe");
        for package in &packages {
            // Local-only coordinators need no Spark TP1 package, but their IDs
            // must parse against a registered Spark world (fixed-width or unit-lookup).
            let world = if *ranks == 0 {
                cuteafd_loader_placement::plan::experts_core::TRANSPORT_WORLDS.into_iter()
                    .find(|&world| cuteafd_loader_placement::plan::experts_core::spark_package_recipe(package, moe.intermediate, world).is_ok())
                    .unwrap_or_else(|| panic!("{entry_name}: unrecognized recipe {package}"))
            } else { *ranks };
            cuteafd_loader_placement::plan::experts_core::spark_package_recipe(package, moe.intermediate, world)
                .unwrap_or_else(|error| panic!("{entry_name}: {package}: {error}"));
        }
    }
    cells.len()
}

fn run_installed_release_matrix_recipes(hf_home: Option<std::ffi::OsString>,
    root: &std::path::Path, matrix: &serde_json::Value) {
    // #1484: TJ deleted the v9 Qwen3.8 PLE-FP8-v1 hybrid checkpoint while keeping the honest
    // v9 published card in benchmarks/current-matrix.json until v10 cards run on K4.25-v1.
    // Validate the identical EXL3 K4.25 routed-expert headers from its active K4.25-v1
    // replacement snapshot rather than silently skipping the qwen4 matrix row.
    const RETIRED_V9_MATRIX_REPLACEMENTS: &[(&str, &str, &str, &str)] = &[(
        "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1",
        "888306bd3996d6317758c07df50622829259ad17",
        "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1",
        "73a050c27b8c488c65acd6d1c74e45ff02be5fab",
    )];
    let hf_home = require_installed_hf_home(
        "installed_release_matrix_recipe_ids_parse_from_checkpoint_headers", hf_home);
    let entries = live_release_entries(root, matrix);
    // Group cells sharing the exact same checkpoint snapshot and EXLR8 manifest so each
    // snapshot's headers are opened once while every (entry, ranks) cell still validates its recipe.
    let mut by_snapshot = std::collections::BTreeMap::<(std::path::PathBuf, Option<String>), Vec<(String, usize)>>::new();
    for entry in &entries {
        let entry_name = entry["name"].as_str().unwrap().to_owned();
        let raw_model = entry["model"].as_str().unwrap();
        let raw_revision = entry["revision"].as_str().unwrap();
        let (model, revision) = RETIRED_V9_MATRIX_REPLACEMENTS.iter()
            .find(|&&(old_model, old_rev, _, _)| old_model == raw_model && old_rev == raw_revision)
            .map_or((raw_model, raw_revision), |&(_, _, new_model, new_rev)| (new_model, new_rev));
        let snapshot = require_installed_snapshot(&entry_name, model, Some(revision), &hf_home);
        let ranks = entry["ranks"].as_u64().unwrap() as usize;
        let exlr8_manifest = entry["exlr8_manifest"].as_str().map(str::to_owned);
        by_snapshot.entry((snapshot, exlr8_manifest)).or_default().push((entry_name, ranks));
    }
    let grouped: Vec<((std::path::PathBuf, Option<String>), Vec<(String, usize)>)> = by_snapshot.into_iter().collect();
    let tested = std::sync::atomic::AtomicUsize::new(0);
    run_bounded_parallel(budget_cli_workers(), &grouped, |((snapshot, exlr8_manifest), cells)| {
        let count = validate_release_matrix_snapshot_recipes(snapshot, exlr8_manifest.as_deref(), cells);
        tested.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
    });
    assert_eq!(tested.load(std::sync::atomic::Ordering::Relaxed), entries.len());
}

#[test]
fn installed_mc_views_cover_executable_projection_manifests() {
    let hf_home = require_installed_hf_home("installed_mc_views_cover_executable_projection_manifests",
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"));
    let programs = installed_example_programs(
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into),
        &std::path::PathBuf::from(std::env::var_os("HOME").unwrap()));
    let mut tasks = Vec::new();
    for (model, revision) in [
        ("Muse-Spark-Open-EXL3-K4-MC", "cc5dc2537083177e3f02ea0b2d9dfc179d40425c"),
        ("GLM-5.3-EXL3-K4-MC", "2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e"),
        ("GLM-5.3-Flash-EXL3-K4-MC", "558931fe149f59b49d19b2376a692bd7a12fb8b7"),
        ("Step-5-Preview-EXL3-K4-MC", "aedda90d25bd02bb6520bcaf88e06e6c9bc932c4"),
        ("Kimi-K3.1-Pro-EXL3-K2-MC", "1455b31b0acc53f36df916864fb541d9f536b3f8"),
    ] {
        let snapshot = require_installed_snapshot("MC projection coverage",
            &format!("wrldsuksgo2mars/{model}"), Some(revision), &hf_home);
        for view in ["original", "k6-compact", "k8-compact"] {
            tasks.push((model, snapshot.clone(), view));
        }
    }
    run_bounded_parallel(budget_cli_workers(), &tasks, |(model, snapshot, view)| {
        let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
            .arg("plan").arg(snapshot).args(["--core-view", *view,
                "--layout", "--rtx", "2", "--spark-ranks", "6", "--concurrency", "16",
                "--max-context-tokens", "auto", "--no-speculator", "--vision", "off", "--audio", "off",
                "--json", "--workspace-manifest"]).arg(&programs)
            .env("HF_HOME", &hf_home).output().unwrap();
        assert!(output.status.success(), "{model}/{view}: {}", String::from_utf8_lossy(&output.stderr));
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["placement_supported"], true, "{model}/{view}: {}", report["hints"]);
        assert_eq!(report["runtime"], "serving", "{model}/{view}: {}", report["hints"]);
        assert!(report["memory_layout"]["devices"].as_array().is_some_and(|owners| !owners.is_empty()),
            "{model}/{view}: no executable projection owners");
        assert!(!report["hints"].to_string().contains("MissingExport"), "{model}/{view}: {}", report["hints"]);
    });
}

/// The real `plan` command on K3.1's own example configs and published checkpoint, against the
/// published manifest and the same manifest plus the integer-record names. Every case runs, and
/// both complete results are compared, refusals included. Only the host RAM is simulated.
#[test]
fn installed_k31_plans_are_unchanged_by_integer_record_exports() {
    let hf_home = require_installed_hf_home("installed_k31_plans_are_unchanged_by_integer_record_exports",
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"));
    let programs = installed_example_programs(
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into),
        &std::path::PathBuf::from(std::env::var_os("HOME").unwrap()));
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
    let snapshot = require_installed_snapshot("K3.1 integer records", "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC",
        Some("1455b31b0acc53f36df916864fb541d9f536b3f8"), &hf_home);
    let published: serde_json::Value = serde_json::from_slice(&std::fs::read(&programs).unwrap()).unwrap();
    let (baseline, full) = cuteafd_loader_kimi_k3::plan::testing::kimi_record_manifests(&published);
    // `installed_example_programs` checked the publication's key above. Each copy keeps its other
    // files (expert metadata, lib) beside a changed manifest, but not its provenance (INPUTS.json):
    // a copy is test data, and the key check must refuse it as a publication.
    let files = tempfile::Builder::new().prefix("kimi-test-data-not-a-publication-").tempdir().unwrap();
    let publication = programs.parent().unwrap().parent().unwrap().canonicalize().unwrap();
    let copies = [("baseline", &baseline), ("full", &full)].map(|(label, manifest)| {
        let (copy, share) = (files.path().join(label), files.path().join(label).join("share"));
        std::fs::create_dir_all(&share).unwrap();
        for (from, to) in [(publication.clone(), &copy), (publication.join("share"), &share)] {
            for entry in std::fs::read_dir(&from).unwrap().map(Result::unwrap) {
                if !to.join(entry.file_name()).exists() && entry.file_name() != "PROGRAMS.json"
                    && entry.file_name() != "INPUTS.json" {
                    std::os::unix::fs::symlink(entry.path(), to.join(entry.file_name())).unwrap();
                }
            }
        }
        std::fs::write(share.join("PROGRAMS.json"), manifest.to_string()).unwrap();
        assert!([&copy, &share].iter().all(|folder| folder.join("INPUTS.json").symlink_metadata().is_err()), "{label}");
        let error = format!("{:#}", cuteafd_loader_placement::plan::inputs::validate_placement_inputs(&share.join("PROGRAMS.json"))
            .unwrap_err());
        assert!(error.contains("missing placement provenance"), "{label}: {error}");
        copy
    });
    // Representative boundary matrix covering both records, min/max card topologies,
    // both views, and every attention placement (auto/context/heads/layers).
    let cases = [
        ("min", "1", "k6-compact", "auto", "fp8"),
        ("max", "2", "k6-compact", "context", "fp8"),
        ("max", "2", "original", "heads", "fp8"),
        ("min", "1", "k6-compact", "auto", "bf16"),
        ("max", "2", "k6-compact", "context", "bf16"),
        ("max", "2", "original", "layers", "bf16"),
    ];
    let run = |&(config, rtx, view, attention, record): &(&str, &str, &str, &str, &str), copy: &std::path::Path| {
        let output = test_command(env!("CARGO_BIN_EXE_cuteafd")).arg("plan").arg(&snapshot)
            .args(["--layout", "--json", "--rtx", rtx, "--spark-ranks", "6", "--core-view", view,
                "--attention-placement", attention, "--mla-kv-cache", record, "--config"])
            .arg(root.join(format!("examples/configs/kimi-k31-exl3-k2-mc-{config}.config")))
            .arg("--workspace-manifest").arg(copy.join("share/PROGRAMS.json"))
            .env("HF_HOME", &hf_home).output().unwrap();
        // The copies' own paths are the only expected difference.
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).replace(copy.to_str().unwrap(), "<copy>");
        (output.status.code(), text(&output.stdout), text(&output.stderr))
    };
    let differ = std::sync::Mutex::new(Vec::new());
    let planned = std::sync::Mutex::new(std::collections::BTreeSet::new());
    run_bounded_parallel(budget_cli_workers(), &cases, |case| {
        let [before, after] = [0, 1].map(|index| run(case, &copies[index]));
        let outcome = |result: &(Option<i32>, String, String)| {
            let report: serde_json::Value = serde_json::from_str(&result.1).unwrap_or_default();
            let fits = result.0 == Some(0) && report["placement_supported"] == true && report["fits"] == true;
            let code = report["memory_layout"]["devices"].as_array().into_iter().flatten()
                .filter(|device| device["kind"] == "rtx")
                .map(|device| device["items"].as_array().into_iter().flatten()
                    .filter(|item| item["group"] == "Kimi selected-program loaded code")
                    .filter_map(|item| item["bytes"].as_u64()).sum::<u64>()).collect::<Vec<_>>();
            let detail = if fits {
                format!("planned: pool {}, code bytes {code:?}", report["memory_layout"]["pool_tokens"])
            } else {
                format!("refused: exit {:?}, hints {}, stderr {}", result.0, report["hints"],
                    result.2.lines().last().unwrap_or_default())
            };
            (fits, !code.is_empty() && code.iter().all(|bytes| *bytes > 0), detail)
        };
        let (was, now) = (outcome(&before), outcome(&after));
        let same = before == after;
        eprintln!("K3.1 case {case:?}: published {}; mixed {}; identical {same}", was.2, now.2);
        if !same { differ.lock().unwrap().push(format!("{case:?}: published {}; mixed {}", was.2, now.2)); }
        if was.0 && now.0 {
            assert!(was.1 && now.1, "{case:?}: a planned GPU has no code charge");
            planned.lock().unwrap().insert(case.4);
        }
    });
    let differ = differ.into_inner().unwrap();
    let planned = planned.into_inner().unwrap();
    assert!(differ.is_empty(), "integer records changed these K3.1 results:\n{}", differ.join("\n"));
    assert_eq!(planned, ["fp8", "bf16"].into(), "each record needs a K3.1 plan that succeeds on both manifests");
}

/// Runs the real `plan` command on live example configs that `keep` accepts. It uses the published
/// programs without other MLA records, then the same ones plus every GLM-family and ML4 program
/// copied for each other record with 64 GiB of scratch and, where it has one, an invalid attention
/// recipe. Everything it prints must be the same, and every GLM-family and ML4 plan must fit.
fn plans_ignore_other_mla_records(scope: &str, keep: impl Fn(&str) -> bool) -> usize {
    use cuteafd_core::{coordinator_programs::{fp8_base_record, program_namespace, select_card_plans}, MlaKvLayout, PhysicalKvLayout};
    const OTHER_RECIPE: &str = "another record's recipe";
    // Reading a copy's scratch changes a plan, and reading its recipe fails one.
    let spoil = |plan: &mut serde_json::Value| {
        plan["scratch_bytes_at_capacity"] = serde_json::json!({"scratch": 64u64 << 30});
        if let Some(recipe) = plan.get_mut("geometry").and_then(|geometry| geometry.get_mut("attention_plan_scratch")) {
            *recipe = OTHER_RECIPE.into();
        }
    };
    let hf_home = require_installed_hf_home(scope, std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"));
    let programs = installed_example_programs(
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into),
        &std::path::PathBuf::from(std::env::var_os("HOME").unwrap()));
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
    let mut base: serde_json::Value = serde_json::from_slice(&std::fs::read(&programs).unwrap()).unwrap();
    base["programs"].as_array_mut().unwrap()
        .retain(|entry| fp8_base_record(entry["name"].as_str().unwrap()) == MlaKvLayout::Fp8);
    let mut mixed = base.clone();
    let mut names = std::collections::BTreeSet::new();
    let mut extra = Vec::new();
    for entry in base["programs"].as_array().unwrap() {
        let name = entry["name"].as_str().unwrap();
        if !matches!(program_namespace(name), Some("glm" | "glm2" | "glm_stage" | "glm2_stage"
            | "glmf" | "glmf2" | "ml4" | "ml42")) { continue; }
        let (stem, rows) = match name.rsplit_once("_m") {
            Some((stem, rows)) if !rows.is_empty() && rows.bytes().all(|b| b.is_ascii_digit()) => (stem, format!("_m{rows}")),
            _ => (name, String::new()),
        };
        for record in MlaKvLayout::ALL.iter().filter(|record| **record != MlaKvLayout::Fp8) {
            let other = format!("{stem}{}{rows}", record.fp8_base_program_suffix(true));
            if !names.insert(other.clone()) { continue; }
            let mut copy = entry.clone();
            copy["name"] = other.into();
            spoil(&mut copy);
            // `select_card_plans` replaces a program's scratch and geometry with its card plan's.
            for card in copy.get_mut("card_plans").and_then(|plans| plans.as_array_mut()).into_iter().flatten() { spoil(card); }
            extra.push(copy);
        }
    }
    assert!(extra.len() > 351, "{} other-record programs", extra.len());
    mixed["programs"].as_array_mut().unwrap().extend(extra);
    // The card plans stay valid, and both values are still there after the planner's own selection on each card.
    for sms in [170, 188] {
        let mut selected = mixed.clone();
        select_card_plans(&mut selected, sms).unwrap();
        let (mut with_cards, mut recipes) = (0, 0);
        for program in selected["programs"].as_array().unwrap().iter().filter(|program| names.contains(program["name"].as_str().unwrap())) {
            assert_eq!(program["scratch_bytes_at_capacity"], serde_json::json!({"scratch": 64u64 << 30}), "{sms} SMs: {}", program["name"]);
            let recipe = program["geometry"].get("attention_plan_scratch");
            assert!(recipe.is_none_or(|recipe| recipe == OTHER_RECIPE), "{sms} SMs: {}", program["name"]);
            with_cards += usize::from(program.get("card_plans").is_some());
            recipes += usize::from(recipe.is_some());
        }
        assert!(with_cards > 0 && recipes >= with_cards, "{sms} SMs: {recipes} copies have a recipe and {with_cards} have card plans");
        eprintln!("{scope}: after card selection for {sms} SMs, {} copies: {with_cards} with card plans, {recipes} with an invalid recipe", names.len());
    }
    let files = tempfile::tempdir().unwrap();
    let publication = programs.parent().unwrap().parent().unwrap().canonicalize().unwrap();
    let copies = [("published", &base), ("mixed", &mixed)].map(|(label, manifest)| {
        let (copy, share) = (files.path().join(label), files.path().join(label).join("share"));
        std::fs::create_dir_all(&share).unwrap();
        for (from, to) in [(publication.clone(), &copy), (publication.join("share"), &share)] {
            for entry in std::fs::read_dir(&from).unwrap().map(Result::unwrap) {
                // INPUTS.json records the published PROGRAMS.json's hash, so it never goes beside a changed one.
                if !to.join(entry.file_name()).exists() && entry.file_name() != "PROGRAMS.json"
                    && entry.file_name() != "INPUTS.json" {
                    std::os::unix::fs::symlink(entry.path(), to.join(entry.file_name())).unwrap();
                }
            }
        }
        std::fs::write(share.join("PROGRAMS.json"), manifest.to_string()).unwrap();
        for folder in [&copy, &share] {
            assert!(folder.join("INPUTS.json").symlink_metadata().is_err(), "the {label} copy has INPUTS.json");
        }
        copy
    });
    let matrix: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("benchmarks/current-matrix.json")).unwrap()).unwrap();
    let retired = retired_configs(&matrix);
    let mut examples = std::fs::read_dir(root.join("examples/configs")).unwrap()
        .map(|entry| entry.unwrap().path()).filter(|path|
            path.extension().is_some_and(|extension| extension == "config")
            && !retired.contains(path.strip_prefix(&root).unwrap().to_str().unwrap())
            && keep(path.file_name().unwrap().to_str().unwrap()))
        .collect::<Vec<_>>();
    examples.sort();
    let mut work: Vec<(std::path::PathBuf, String, String, String, Option<String>, Option<String>, &'static [&'static str])> = Vec::new();
    for example in &examples {
        let name = example.file_name().unwrap().to_str().unwrap().to_owned();
        let raw = std::fs::read_to_string(example).unwrap();
        let config = raw.lines().filter(|line| !line.trim_start().starts_with('#')).filter_map(|line| line.split_once('=')).collect::<std::collections::BTreeMap<_, _>>();
        let revision = config.get("MODEL_REVISION").copied();
        require_installed_snapshot(&name, config["MODEL_ID"], revision, &hf_home);
        let mut options: Vec<&'static [&'static str]> = vec![&["--speculator", "off"], &[]];
        if config["RTX_GPUS"] == "2" {
            options.extend::<[&'static [&'static str]; 3]>([&["--attention-placement", "heads"],
                &["--attention-placement", "layers"], &["--attention-placement", "context"]]);
        }
        for option in options {
            work.push((
                example.clone(),
                name.clone(),
                config["MODEL_ID"].to_owned(),
                config["RTX_GPUS"].to_owned(),
                revision.map(str::to_owned),
                config.get("EXLR8_MANIFEST").copied().map(str::to_owned),
                option,
            ));
        }
    }
    if keep("mistral-large4-exl3-k4-min.config") {
        // Retired ML4 configs (#1370) stay covered via a synthetic release-header snapshot.
        use cuteafd_loader_placement::plan::testing as fixture;
        let ml4_snapshot = files.path().join("ml4-synthetic");
        std::fs::create_dir_all(&ml4_snapshot).unwrap();
        let mut tensors = fixture::mistral_large4_tensors(None, false);
        let experts = tensors.iter().filter_map(|(name, _, shape)| {
            let stem = name.strip_suffix(".weight")?;
            stem.contains(".experts.").then(|| (stem.to_owned(), shape.clone()))
        }).collect::<Vec<_>>();
        tensors.retain(|(name, ..)| !name.contains(".experts."));
        for (stem, shape) in experts {
            tensors.extend(fixture::exl3(&stem, shape[0], shape[1], 4));
        }
        let (mut quant, mut manifest) = fixture::mistral_large4_exl3_config(&tensors);
        for metadata in [&mut quant, &mut manifest] {
            for key in ["core_bits", "head_bits", "lm_head"] {
                metadata.as_object_mut().unwrap().remove(key);
            }
        }
        let mut config = fixture::mistral_large4_config();
        config.as_object_mut().unwrap().remove("transformers_weights");
        config["quantization_config"] = quant;
        fixture::write_snapshot(&ml4_snapshot, &config, &tensors, None);
        fixture::write_quantize_config(&ml4_snapshot, &manifest);
        std::fs::write(ml4_snapshot.join("params.json"), serde_json::json!({
            "softmax_tanh_gating": 30.0,
            "mtp": {"n_layers": 3, "depth": 3, "ragged_attention": "2048,2048,2048",
                "target_activation_layers": "1,18,36,54,71", "norm_strategy": "eagle",
                "dspark": {"markov_rank": 512, "head_type": "rnn", "draft_input": "position_specific"}}
        }).to_string()).unwrap();
        let snapshot_arg = ml4_snapshot.to_str().unwrap().to_owned();
        for (size, rtx, sparks) in [("min", "1", 5), ("max", "2", 6)] {
            let cfg_name = format!("mistral-large4-exl3-k4-{size}.config");
            let cfg_path = files.path().join(&cfg_name);
            let gpus = if rtx == "1" { "0" } else { "0,1" };
            let mut body = format!(
                "MODEL_ID={snapshot_arg}\nCORE_VIEW=original\nSPECULATOR=dspark\nPOOL_TOKENS=auto\n\
                 EXPERT_BACKEND=spark\nAUDIO=off\nRTX_GPUS={rtx}\nCOORDINATOR_GPUS={gpus}\nSPARK_COUNT={sparks}\n"
            );
            for rank in 0..sparks {
                body.push_str(&format!("SPARK_{rank}_HOST=REPLACE-ME-spark-{rank}\nSPARK_{rank}_LANE_A=192.0.2.{}\n", rank + 1));
            }
            std::fs::write(&cfg_path, body).unwrap();
            let mut options: Vec<&'static [&'static str]> = vec![&["--speculator", "off"], &[]];
            if rtx == "2" {
                options.extend::<[&'static [&'static str]; 3]>([&["--attention-placement", "heads"],
                    &["--attention-placement", "layers"], &["--attention-placement", "context"]]);
            }
            for option in options {
                work.push((cfg_path.clone(), cfg_name.clone(), snapshot_arg.clone(), rtx.to_owned(), None, None, option));
            }
        }
    }
    let cases = work.len();
    let differ = std::sync::Mutex::new(Vec::new());
    let unfit = std::sync::Mutex::new(Vec::new());
    let planned = std::sync::Mutex::new(std::collections::BTreeSet::new());
    run_bounded_parallel(budget_cli_workers(), &work, |(example, name, model_id, rtx_gpus, revision, exlr8_manifest, option)| {
        let run = |copy: &std::path::Path| {
            let mut command = test_command(env!("CARGO_BIN_EXE_cuteafd"));
            command.args(["plan", model_id.as_str(), "--deployment", "--config"]).arg(example)
                .args(["--rtx", rtx_gpus.as_str(), "--vision", "off", "--audio", "off", "--hf-home"]).arg(&hf_home)
                .args(*option).arg("--workspace-manifest").arg(copy.join("share/PROGRAMS.json"))
                .env("HF_HOME", &hf_home);
            if let Some(revision) = revision { command.args(["--revision", revision]); }
            if let Some(manifest) = exlr8_manifest { command.args(["--exlr8-manifest", manifest]); }
            let output = command.output().unwrap();
            // The copies' own paths are the only expected difference.
            let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).replace(copy.to_str().unwrap(), "<copy>");
            let (stdout, stderr) = (text(&output.stdout), text(&output.stderr));
            // Two plans that both fail without it would match, so a plan that asks for it fails here.
            assert!(!stdout.contains("INPUTS.json") && !stderr.contains("INPUTS.json"),
                "{name} {option:?}: this plan needs INPUTS.json, which the copies leave out");
            (output.status.code(), stdout, stderr)
        };
        let [before, after] = [0, 1].map(|index| run(&copies[index]));
        let same = before == after;
        let deployment: serde_json::Value = serde_json::from_str(&before.1).unwrap_or_default();
        let fits = before.0 == Some(0) && deployment["report"]["fits"] == true
            && deployment["report"]["placement_supported"] == true;
        eprintln!("{name} {option:?}: exit {:?} and {:?}, {} and {} bytes, fits {fits}, identical {same}",
            before.0, after.0, before.1.len(), after.1.len());
        if !same { differ.lock().unwrap().push(format!("{name} {option:?}: exit {:?} and {:?}", before.0, after.0)); }
        if fits {
            let group = ["glm53-flash", "glm53", "mistral-large4"].into_iter()
                .find(|prefix| name.starts_with(prefix)).unwrap_or(name.as_str());
            planned.lock().unwrap().insert((group.to_owned(), rtx_gpus.clone()));
        } else if name.starts_with("glm53") || name.starts_with("mistral-large4") {
            unfit.lock().unwrap().push(format!("{name} {option:?}"));
        }
    });
    let differ = differ.into_inner().unwrap();
    let unfit = unfit.into_inner().unwrap();
    let planned = planned.into_inner().unwrap();
    assert!(differ.is_empty(), "other MLA records changed these plans:\n{}", differ.join("\n"));
    eprintln!("{scope}: {cases} cases in {} configs; plans that fit: {planned:?}", examples.len());
    assert!(unfit.is_empty(), "these plans don't fit, so they can't show a change:\n{}", unfit.join("\n"));
    for (group, gpus) in [("glm53", "1"), ("glm53", "2"), ("glm53-flash", "1"), ("glm53-flash", "2"),
        ("mistral-large4", "1"), ("mistral-large4", "2")] {
        assert!(planned.contains(&(group.to_owned(), gpus.to_owned())), "no {group} plan fits on {gpus} RTX");
    }
    cases
}

#[test]
fn installed_glm_and_ml4_plans_are_unchanged_by_other_record_exports() {
    let scope = "installed_glm_and_ml4_plans_are_unchanged_by_other_record_exports";
    assert!(plans_ignore_other_mla_records(scope, |name|
        name.starts_with("glm53") || name.starts_with("mistral-large4")) > 0);
}

#[test]
fn installed_release_matrix_recipe_ids_parse_from_checkpoint_headers() {
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
    let matrix: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../benchmarks/current-matrix.json")).unwrap();
    run_installed_release_matrix_recipes(
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"), &root, &matrix);
}

#[test]
fn installed_inventory_filters_retired_examples_but_keeps_live_release_cells() {
    let root = tempfile::tempdir().unwrap();
    let report = root.path().join("benchmarks/live");
    std::fs::create_dir_all(&report).unwrap();
    std::fs::write(report.join("report.json"), serde_json::json!({"server": {
        "revision": "pinned", "hardware": {"sparks": [{}, {}]}}}).to_string()).unwrap();
    let matrix = serde_json::json!({"retired": [{"config": "examples/configs/old.config"}], "cells": [{
        "checkpoint": "test/current", "1rtx": {"status": "current", "report": "benchmarks/live"},
        "2rtx": {"status": "na", "reason": "not a v6 column"}}]});
    let retired = retired_configs(&matrix);
    assert!(retired.contains("examples/configs/old.config"));
    assert!(!retired.contains("examples/configs/live.config"));
    let entries = live_release_entries(root.path(), &matrix);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["model"], "test/current");
    assert_eq!(entries[0]["revision"], "pinned");
    assert_eq!(entries[0]["ranks"], 2);
    assert!(entries[0]["exlr8_manifest"].is_null());

    // EXLR8 release cards propagate their configured exlr8-manifest setting, and fail closed
    // on non-string or conflicting values.
    std::fs::write(report.join("report.json"), serde_json::json!({"server": {
        "revision": "pinned",
        "hardware": {"sparks": [{}, {}, {}, {}, {}, {}]},
        "configuration": {"settings": [
            {"name": "exlr8-manifest", "value": "k1p5", "source": "cli"}
        ]}
    }}).to_string()).unwrap();
    let entries = live_release_entries(root.path(), &matrix);
    assert_eq!(entries[0]["ranks"], 6);
    assert_eq!(entries[0]["exlr8_manifest"], "k1p5");

    for bad_settings in [
        serde_json::json!([{"name": "exlr8-manifest", "value": 15}]),
        serde_json::json!([
            {"name": "exlr8-manifest", "value": "k1p5"},
            {"name": "exlr8-manifest", "value": "up1"}
        ]),
    ] {
        std::fs::write(report.join("report.json"), serde_json::json!({"server": {
            "revision": "pinned",
            "hardware": {"sparks": [{}]},
            "configuration": {"settings": bad_settings}
        }}).to_string()).unwrap();
        assert!(std::panic::catch_unwind(|| live_release_entries(root.path(), &matrix)).is_err());
    }

    std::fs::write(report.join("report.json"), r#"{"server":{"revision":""}}"#).unwrap();
    assert!(std::panic::catch_unwind(|| live_release_entries(root.path(), &matrix)).is_err());
}

#[test]
fn release_matrix_recipe_validation_enforces_exlr8_v4_manifest_and_rejects_non_exlr8_malformed() {
    use cuteafd_loader::plan::testing;
    use cuteafd_loader_placement::plan::exlr8;

    let panic_message = |f: Box<dyn FnOnce() + std::panic::UnwindSafe>| -> String {
        let payload = std::panic::catch_unwind(f).expect_err("expected fail-closed panic");
        payload.downcast_ref::<String>().cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
            .unwrap_or_default()
    };

    let work = tempfile::tempdir().unwrap();
    let cells = vec![("synthetic-cell".to_owned(), 2usize)];

    // 1. Valid non-EXLR8 MoE snapshot passes without manifest and rejects --exlr8-manifest.
    let valid_moe = work.path().join("valid-moe");
    testing::write_snapshot(&valid_moe, &testing::mimo_flash_config(), &testing::mimo_flash_tensors(), None);
    assert!(!exlr8::recognizes(&valid_moe).unwrap());
    assert!(!exlr8::v4::recognizes(&valid_moe).unwrap());
    assert_eq!(validate_release_matrix_snapshot_recipes(&valid_moe, None, &cells), 1);
    let msg = panic_message(Box::new({
        let path = valid_moe.clone();
        let cells = cells.clone();
        move || { validate_release_matrix_snapshot_recipes(&path, Some("k1p5"), &cells); }
    }));
    assert!(msg.contains("--exlr8-manifest requires an EXLR8 checkpoint"), "{msg}");

    // 2. Non-EXLR8 MoE snapshot with an unknown U64 routed tensor must still fail closed in format::detect.
    let bad_u64_moe = work.path().join("bad-u64-moe");
    let mut bad_tensors = testing::mimo_flash_tensors();
    bad_tensors.push(testing::t("model.layers.1.mlp.experts.0.checksum", "U64", &[4]));
    testing::write_snapshot(&bad_u64_moe, &testing::mimo_flash_config(), &bad_tensors, None);
    let msg = panic_message(Box::new({
        let path = bad_u64_moe.clone();
        let cells = cells.clone();
        move || { validate_release_matrix_snapshot_recipes(&path, None, &cells); }
    }));
    assert!(msg.contains("unknown element dtype U64"), "expected fail-closed U64 rejection, got: {msg}");

    // 3. Native EXLR8 v4 Kimi K3.1 marker is recognized by exlr8::v4::recognizes (not legacy exlr8::recognizes),
    //    and fails closed when the report omits or mismatches --exlr8-manifest.
    let v4_marker = work.path().join("v4-marker");
    std::fs::create_dir_all(v4_marker.join("experts")).unwrap();
    let mut cfg = testing::kimi_k3_config();
    cfg["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
    let full_attn = cfg["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
    cfg["text_config"]["dsa_config"] = serde_json::json!({
        "dsa_layers": full_attn,
        "index_num_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    });
    std::fs::write(v4_marker.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let header = serde_json::to_vec(&serde_json::json!({
        "__metadata__": {
            "format": exlr8::v4::FORMAT,
            "scheme": exlr8::v4::SCHEME,
            "model": exlr8::v4::MODEL,
        }
    })).unwrap();
    let mut bytes = Vec::with_capacity(8 + header.len());
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header);
    std::fs::write(v4_marker.join("experts/exlr8-layer-001.index.safetensors"), bytes).unwrap();
    assert!(!exlr8::recognizes(&v4_marker).unwrap());
    assert!(exlr8::v4::recognizes(&v4_marker).unwrap());
    let msg = panic_message(Box::new({
        let path = v4_marker.clone();
        let cells = cells.clone();
        move || { validate_release_matrix_snapshot_recipes(&path, None, &cells); }
    }));
    assert!(msg.contains("--exlr8-manifest k1p5"), "{msg}");
    let msg = panic_message(Box::new({
        let path = v4_marker.clone();
        let cells = cells.clone();
        move || { validate_release_matrix_snapshot_recipes(&path, Some("bogus"), &cells); }
    }));
    assert!(msg.contains("not found"), "{msg}");
}

#[test]
fn installed_checkpoint_runners_fail_on_missing_hf_home_checkpoints_or_programs() {
    let temp = tempfile::tempdir().unwrap();
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
    let matrix = serde_json::json!({"cells": [], "retired": []});
    for missing_hf in [None, Some( std::ffi::OsString::from("") ),
        Some(temp.path().join("missing-hf").into_os_string())] {
        assert!(std::panic::catch_unwind(|| run_installed_example_deployments(
            missing_hf.clone(), None, temp.path(), &root)).is_err());
        assert!(std::panic::catch_unwind(|| run_installed_release_matrix_recipes(
            missing_hf.clone(), &root, &matrix)).is_err());
    }
    let hf_home = temp.path().join("hf");
    std::fs::create_dir_all(&hf_home).unwrap();
    assert!(std::panic::catch_unwind(|| run_installed_example_deployments(
        Some(hf_home.clone().into_os_string()), None, temp.path(), &root)).is_err());
    assert!(std::panic::catch_unwind(|| run_installed_release_matrix_recipes(
        Some(hf_home.clone().into_os_string()), &root, &matrix)).is_err());

}

#[test]
fn bench_panels_json_cli_matches_fixture_and_selectable_panel_ids() {
    let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
        .args(["bench", "panels", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let actual: Vec<String> = serde_json::from_slice(&output.stdout).unwrap();
    let fixture: Vec<String> = serde_json::from_str(
        include_str!("../../../../scripts/bench/fixtures/bench-panels-v1.json")).unwrap();
    assert_eq!(actual, fixture);
    assert!(actual.iter().any(|id| id == "shared_prefix"));
}

#[test]
#[ignore = "requires real CUTEAFD_KIMI_SNAPSHOT, CUTEAFD_KIMI_DRAFTER and CUTEAFD_DEPLOYMENT_TEST_PROGRAMS"]
fn installed_kimi_tp1_automatic_plan_finishes_within_ten_seconds() {
    let required = |key| std::env::var_os(key).unwrap_or_else(|| panic!("{key} required"));
    let start = std::time::Instant::now();
    let (output, cpu) = output_with_cpu(test_command("timeout")
        .args([HANG_GUARD_SECONDS, env!("CARGO_BIN_EXE_cuteafd"), "plan"])
        .arg(required("CUTEAFD_KIMI_SNAPSHOT"))
        .args(["--deployment", "--rtx", "1", "--spark-ranks", "6", "--spark-memory-cap", "110GiB",
            "--speculator", "dflash2", "--drafter-snapshot"])
        .arg(required("CUTEAFD_KIMI_DRAFTER"))
        .args(["--vision", "off", "--audio", "off", "--workspace-manifest"])
        .arg(required("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")));
    let elapsed = start.elapsed();
    assert!(output.status.success(), "{elapsed:?}: {}", String::from_utf8_lossy(&output.stderr));
    assert!(cpu <= std::time::Duration::from_secs(10), "TP1 plan used {cpu:?} of CPU time in {elapsed:?}");
    let plan: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(plan["rtx_gpus"], 1);
    assert_eq!(plan["spark_ranks"], 6);
    assert_eq!(plan["speculator"], "dflash2");
    assert_eq!(plan["executable"], true, "{plan}");
    let placement = &plan["estimated_placement"];
    assert_eq!(placement["items"].as_array().unwrap().len(), 1);
    assert!(placement["hops"].as_array().unwrap().is_empty());
    for layer in placement["layers"].as_array().unwrap() {
        assert_eq!(layer["mode"]["mode"], "whole");
        assert_eq!(layer["mode"]["gpu"], 0);
        assert_eq!(layer["mode"]["ffn"], "owner");
    }
    eprintln!("real K6 TP1 automatic plan: {elapsed:?}");
}


#[test]
fn installed_dense_qwen_one_and_two_rtx_publish_exact_native_owners() {
    use cuteafd_loader::plan::testing::BudgetedPlanInput;
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::MediaMode, plan::PlanOptions};
    let home = std::path::PathBuf::from(std::env::var_os("HOME").unwrap());
    let hf = require_installed_hf_home("installed_dense_qwen_one_and_two_rtx_publish_exact_native_owners",
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"));
    let programs = installed_example_programs(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into), &home);
    let snapshot = require_installed_snapshot("installed dense Qwen", "Qwen/Qwen3.8-27B",
        Some("1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"), &hf);
    let input = BudgetedPlanInput::open(&snapshot).unwrap();
    for ranks in [1, 2] {
        let report = input.plan(&PlanOptions { placement: ExpertPlacement::Local,
            vision: MediaMode::Off, audio: MediaMode::Off,
            layout: Some(LayoutOptions { rtx_bytes: vec![95 << 30; ranks], head_split: ranks == 2,
                concurrency: 16, native_mtp_layers: 0, host_cache_bytes: Some(0),
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost { host_ram: (256 << 30, 256 << 30), ..cuteafd_loader_plan::plan::testing::SimulatedHost::raptor() }.host_ram), workspace_manifest: Some(programs.clone()),
                ..Default::default() }), ..Default::default() }).unwrap();
        assert!(report.executable(), "{}", cuteafd_loader_plan::plan::render(&report));
        let memory = report.memory_layout.as_ref().unwrap();
        assert_eq!(memory.devices.len(), ranks);
        assert_eq!(memory.devices.iter().flat_map(|device| &device.items)
            .filter(|item| item.group == "weight arena").count(), ranks);
        assert!(report.phase_ledger.as_ref().unwrap().phases.iter().all(|phase|
            phase.owned + phase.opaque <= phase.available));
        if ranks == 2 {
            assert_eq!(report.attention_placement, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
            assert!(memory.devices.iter().all(|device| device.items.iter().any(|item| item.group == "residual hops")));
        }
    }
}

#[test]
fn installed_pe_min_max_plans_charge_one_native_tower_arena() {
    installed_pe_tower_arenas(false);
}

#[test]
fn installed_pe_complementary_tower_placements_charge_one_arena() {
    installed_pe_tower_arenas(true);
}

fn installed_pe_tower_arenas(complementary: bool) {
    let hf_home = require_installed_hf_home("installed_pe_min_max_plans_charge_one_native_tower_arena",
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"));
    let programs = installed_example_programs(
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into),
        &std::path::PathBuf::from(std::env::var_os("HOME").unwrap()));
    let mut cases = Vec::new();
    for (model_index, (model, revision, layouts, expected_weights)) in [
        ("Inkling-2-Small-EXL3-K4-MC", "6caa0ba08eb564ddc88b98df06ac73e853cc559e", [("1", "4"), ("2", "6")], 655_386_688u64),
        ("Step-5-Preview-EXL3-K4-MC", "aedda90d25bd02bb6520bcaf88e06e6c9bc932c4", [("1", "3"), ("2", "6")], 3_962_029_664),
    ].into_iter().enumerate() {
        let snapshot = require_installed_snapshot("PE min/max tower admission",
            &format!("wrldsuksgo2mars/{model}"), Some(revision), &hf_home);
        // Both families, one enabled and one disabled, on the default gate;
        // release checks the complementary rank/vision combinations.
        let enabled = (model_index == 0) != complementary;
        let (gpus, ranks) = layouts[usize::from(!enabled)];
        cases.push((model, snapshot, gpus, ranks, if enabled { "auto" } else { "off" }, expected_weights));
    }
    run_bounded_parallel(budget_cli_workers().min(6), &cases, |(model, snapshot, gpus, ranks, vision, expected_weights)| {
        let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
            .arg("plan").arg(snapshot).args(["--core-view", "original", "--layout", "--rtx", *gpus,
                "--spark-ranks", *ranks, "--concurrency", "16", "--max-context-tokens", "auto",
                "--no-speculator", "--vision", *vision, "--audio", "off", "--json", "--workspace-manifest"])
            .arg(&programs).env("HF_HOME", &hf_home).output().unwrap();
        assert!(output.status.success(), "{model}/{gpus}RTX/{vision}: {}", String::from_utf8_lossy(&output.stderr));
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["placement_supported"], true, "{model}/{gpus}RTX/{vision}: {}", report["hints"]);
        let items = report["memory_layout"]["devices"].as_array().unwrap().iter()
            .flat_map(|device| device["items"].as_array().unwrap()).collect::<Vec<_>>();
        let weights = items.iter().filter(|item| item["group"] == "vision packed weight arena").collect::<Vec<_>>();
        let scratch = items.iter().filter(|item| item["group"] == "vision scratch").collect::<Vec<_>>();
        if *vision != "off" {
            assert_eq!(report["encoder"]["kind"]["kind"], "spark", "{model}/{gpus}RTX: {}", report["encoder"]);
            assert_eq!(report["encoder"]["weights"], *expected_weights);
            assert_eq!(weights.len(), 1, "{model}/{gpus}RTX: packed arena charged more than once");
            assert_eq!(weights[0]["bytes"], *expected_weights);
            assert_eq!(scratch.len(), 1);
            assert_eq!(scratch[0]["bytes"], report["encoder"]["scratch"]);
        } else {
            assert!(weights.is_empty() && scratch.is_empty(), "off retains a PE charge");
        }
        for phase in report["phase_ledger"]["phases"].as_array().unwrap() {
            assert!(phase["owned"].as_u64().unwrap() + phase["opaque"].as_u64().unwrap()
                <= phase["available"].as_u64().unwrap(), "{model}/{gpus}RTX/{vision}: {phase}");
        }
    });
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_public_planner_selects_the_bundled_dspark() {
    let home = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required"));
    let snapshot = home.join("hub/models--wrldsuksgo2mars--ERNIE-5.5-Flash-Preview-EXL3-K4-MC/snapshots")
        .join("09ff8d43b2f40f687082bb4b6e5eb316bc7ee423");
    assert!(snapshot.is_dir(), "missing {}", snapshot.display());
    let plan = |extra: &[&str]| {
        let output = test_command(env!("CARGO_BIN_EXE_cuteafd"))
            .arg("plan").arg(&snapshot)
            .args(["--layout", "--rtx", "1", "--spark-ranks", "2", "--core-view", "k8-compact", "--json"])
            .args(extra).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        let value: serde_json::Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|error| panic!("invalid plan JSON: {error}; {stderr}"));
        let report = value.get("report").cloned().unwrap_or(value);
        let drafter: u64 = report.pointer("/memory_layout/devices").and_then(serde_json::Value::as_array).unwrap()
            .iter().flat_map(|device| device["items"].as_array().unwrap().iter())
            .filter(|item| item["category"] == "drafter")
            .map(|item| item["bytes"].as_u64().unwrap()).sum();
        let draft_status: Vec<String> = report["components"].as_array().unwrap().iter()
            .filter(|c| matches!(c["component"].as_str(), Some("speculator" | "speculator_expert")))
            .map(|c| c["status"].as_str().unwrap_or_default().to_owned()).collect();
        (drafter, draft_status, stderr.into_owned())
    };
    // Default and explicit dSpark charge the drafter's core and experts; off removes them.
    for extra in [&[][..], &["--speculator", "dspark"][..], &["--include-speculator"][..]] {
        let (drafter, status, stderr) = plan(extra);
        assert!(drafter > 9 << 30, "{extra:?}: drafter bytes {drafter}; {stderr}");
        assert!(status.iter().all(|s| s == "planned"), "{extra:?}: {status:?}");
    }
    let (drafter, status, stderr) = plan(&["--speculator", "off"]);
    assert_eq!(drafter, 0, "{stderr}");
    assert!(!status.is_empty() && status.iter().all(|s| s == "disabled"), "{status:?}");
}

#[test]
fn qwen4_moe_bms_auto_speculator_settings_only_and_launcher_parity() {
    use cuteafd_loader_qwen4::{families::qwen4::draft_prefix::MODEL_ID, families::qwen4::draft_prefix::REVISION};

    let work = tempfile::tempdir().unwrap();
    let target = work.path().join("target");
    std::fs::create_dir_all(&target).unwrap();
    let mut target_cfg: serde_json::Value = serde_json::from_str(include_str!(
        "../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
    ))
    .unwrap();
    let fp8_cfg: serde_json::Value = serde_json::from_str(include_str!(
        "../../cuteafd-loader/tests/fixtures/qwen4_moe_fp8_first_expert.json"
    ))
    .unwrap();
    target_cfg["quantization_config"] = fp8_cfg["quantization_config"].clone();
    target_cfg["text_config"]["mtp_num_hidden_layers"] = 1.into();
    std::fs::write(target.join("config.json"), target_cfg.to_string()).unwrap();

    let empty_hf = work.path().join("hf-empty");
    std::fs::create_dir_all(&empty_hf).unwrap();

    let seeded_hf = work.path().join("hf-seeded");
    let draft_snap = seeded_hf
        .join("hub")
        .join(format!("models--{}", MODEL_ID.replace('/', "--")))
        .join("snapshots")
        .join(REVISION);
    std::fs::create_dir_all(&draft_snap).unwrap();
    std::fs::write(
        draft_snap.join("config.json"),
        include_str!("../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"),
    )
    .unwrap();

    let run_plan = |hf_home: &std::path::Path, kv: &str, rtx: usize, sparks: usize, spec: &str| {
        let cfg_path = work.path().join(format!(
            "plan-{}-{}-{rtx}-{sparks}-{spec}.config",
            hf_home.file_name().unwrap().to_str().unwrap(),
            kv.replace(':', "_"),
        ));
        std::fs::write(
            &cfg_path,
            format!("GQA_KV_CACHE={kv}\nRTX_GPUS={rtx}\nSPARK_COUNT={sparks}\nSPECULATOR={spec}\n"),
        )
        .unwrap();
        test_command(env!("CARGO_BIN_EXE_cuteafd"))
            .arg("plan")
            .arg(&target)
            .args(["--resolve-settings-only", "--hf-home"])
            .arg(hf_home)
            .arg("--config")
            .arg(&cfg_path)
            .env("HF_HOME", hf_home)
            .output()
            .unwrap()
    };

    for kv in ["i4m", "i8:i4m", "i4mr"] {
        for (rtx, sparks, auto_qualified) in [
            (1usize, 0usize, true),
            (2, 0, true),
            (1, 1, false),
            (1, 8, false),
            (2, 4, false),
        ] {
            // 1. DFlash2 installed: qualified 0-Spark layouts resolve auto -> dflash2;
            //    Spark-expert layouts keep auto -> off (never MTP).
            let out = run_plan(&seeded_hf, kv, rtx, sparks, "auto");
            assert!(
                out.status.success(),
                "seeded auto kv={kv} rtx={rtx} sparks={sparks}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
            let expected_auto = if auto_qualified { "dflash2" } else { "off" };
            assert_eq!(json["speculator"], expected_auto, "kv={kv} rtx={rtx} sparks={sparks}: {json}");
            assert_eq!(json["default_drafter"], MODEL_ID);
            assert_eq!(json["default_drafter_revision"], REVISION);
            assert_eq!(json["resolved_settings"]["native_mtp_layers"]["value"], 0);

            // 2. Missing DFlash2 on MTP-equipped checkpoint: qualified 0-Spark layouts fail closed
            //    with download instructions rather than silently degrading to off; Spark layouts
            //    resolve cleanly to off (never mtp).
            let out_empty = run_plan(&empty_hf, kv, rtx, sparks, "auto");
            if auto_qualified {
                assert!(
                    !out_empty.status.success(),
                    "empty auto on qualified 0-Spark layout must refuse: kv={kv} rtx={rtx}",
                );
                let stderr = String::from_utf8_lossy(&out_empty.stderr);
                assert!(
                    stderr.contains(MODEL_ID)
                        && stderr.contains(REVISION)
                        && stderr.contains("nest hf download")
                        && stderr.contains("SPECULATOR=off"),
                    "kv={kv} rtx={rtx}: {stderr}",
                );
            } else {
                assert!(
                    out_empty.status.success(),
                    "empty auto on Spark layout must resolve off: kv={kv} rtx={rtx} sparks={sparks}: {}",
                    String::from_utf8_lossy(&out_empty.stderr)
                );
                let json_empty: serde_json::Value = serde_json::from_slice(&out_empty.stdout).unwrap();
                assert_eq!(json_empty["speculator"], "off", "kv={kv} rtx={rtx} sparks={sparks}: {json_empty}");
                assert_eq!(json_empty["resolved_settings"]["native_mtp_layers"]["value"], 0);
            }

            // 3. Explicit SPECULATOR=off stays off with either seeded or empty HF_HOME.
            for hf in [&seeded_hf, &empty_hf] {
                let out_off = run_plan(hf, kv, rtx, sparks, "off");
                assert!(out_off.status.success());
                let json_off: serde_json::Value = serde_json::from_slice(&out_off.stdout).unwrap();
                assert_eq!(json_off["speculator"], "off");
            }

            // 4. Explicit SPECULATOR=dflash2 stays accepted across 1..=2 RTX and 0..=8 Sparks.
            let out_df = run_plan(&seeded_hf, kv, rtx, sparks, "dflash2");
            assert!(out_df.status.success());
            let json_df: serde_json::Value = serde_json::from_slice(&out_df.stdout).unwrap();
            assert_eq!(json_df["speculator"], "dflash2");

            // 5. Explicit SPECULATOR=mtp stays refused (RFC #402 C2).
            let out_mtp = run_plan(&seeded_hf, kv, rtx, sparks, "mtp");
            assert!(!out_mtp.status.success(), "mtp must fail on BMS kv={kv} rtx={rtx} sparks={sparks}");
            let stderr = String::from_utf8_lossy(&out_mtp.stderr);
            assert!(stderr.contains("refuses native MTP"), "kv={kv}: {stderr}");
        }
    }
}
