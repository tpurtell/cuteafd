use super::*;
use crate::families::glm54::{placement::tests::package, programs, testing::{self, exported_scratch}};
use serde_json::Value;

/// The list of a build that has every program, the plain ones of a decode step too, which a test can thin out.
struct List {
    _dir: tempfile::TempDir,
    path: std::path::PathBuf,
    all: Value,
}

impl List {
    fn new(code: &'static str) -> Self {
        let package = package(code);
        let dir = tempfile::tempdir().unwrap();
        let routed = package.catalog.routed_programs(package.checkpoint.view.as_ref().unwrap()).unwrap();
        let path = testing::install(dir.path(), &package.catalog.cfg, routed, exported_scratch);
        let mut all: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let list = all["programs"].as_array_mut().unwrap();
        let names = list.iter().map(|program| program["name"].as_str().unwrap().to_owned()).collect::<std::collections::BTreeSet<_>>();
        let plain = list.iter().filter_map(|program| {
            let name = program["name"].as_str()?.strip_suffix(LIVE).filter(|name| !names.contains(*name))?;
            let mut plain = program.clone();
            plain["name"] = name.into();
            Some(plain)
        }).collect::<Vec<_>>();
        assert!(!plain.is_empty());
        list.extend(plain);
        Self { all, path, _dir: dir }
    }

    fn open(&self, code: &'static str, purpose: Purpose, gpus: usize, keep: impl Fn(&str) -> bool) -> Result<Launch> {
        let package = package(code);
        std::fs::write(&self.path, serde_json::to_vec(&thinned(&self.all, keep))?)?;
        Launch::open(package.checkpoint.view.as_ref().unwrap(), Arc::new(package.catalog.clone()), &LaunchRequest { purpose,
            programs: &self.path, sms: &[188; 2][..gpus], sparks: 4, decode_rows: 64, prefill_rows: 2752, waves: 3, context: 1 << 20,
            sequences: 16, prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO })
    }
}

fn thinned(all: &Value, keep: impl Fn(&str) -> bool) -> Value {
    let mut list = all.clone();
    list["programs"].as_array_mut().unwrap().retain(|program| keep(program["name"].as_str().unwrap()));
    list
}

fn is_twin(name: &str) -> bool { name.ends_with(LIVE) }

/// The lists that placement is planned from have no `_live` programs. The plan is the same as with them, down to the names,
/// whose number decides on the memory for their code.
#[test]
fn a_plan_without_twins_is_the_plan_with_them() {
    for code in ["fq4", "fq3"] {
        let list = List::new(code);
        for gpus in [1, 2] {
            let whole = list.open(code, Purpose::Plan, gpus, |_| true).unwrap();
            assert!(whole.program_set().names.iter().filter(|name| is_twin(name)).count() > 20);
            // Another family's twin says nothing about this one.
            for other in ["", "nvfp4_w4a16_linear_bf16_live"] {
                let planned = list.open(code, Purpose::Plan, gpus, |name| !is_twin(name) || name == other).unwrap();
                assert!(format!("{planned:?}") == format!("{whole:?}"), "{code}, {gpus} cards");
            }
            // What is missing beside them is named as it would be in the list.
            let gone = ["glm54_stage_index_post_m64", "glm54_paged_staging_gather_index"][gpus - 1];
            let error = format!("{:#}", list.open(code, Purpose::Plan, gpus, |name| !is_twin(name) && name != gone).unwrap_err());
            assert!(error.ends_with(&format!("missing: {gone}")), "{error}");
        }
    }
}

#[test]
fn a_server_needs_every_twin() {
    let list = List::new("fq4");
    for gpus in [1, 2] {
        list.open("fq4", Purpose::Serve, gpus, |_| true).unwrap();
        let error = format!("{:#}", list.open("fq4", Purpose::Serve, gpus, |name| !is_twin(name)).unwrap_err());
        assert!(error.contains("glm54_mrope_rows_live"), "{error}");
        // The dense core asks on its own.
        let error = format!("{:#}", list.open("fq4", Purpose::Serve, gpus, |name| !is_twin(name) || name.starts_with("glm54_")).unwrap_err());
        assert!(error.contains("dense weights"), "{error}");
    }
}

/// Whichever twin is missing or is the only one, a plan refuses the list as the server does.
#[test]
fn a_list_with_some_of_the_twins_is_refused() {
    let list = List::new("fq4");
    for gpus in [1, 2] {
        let names = list.open("fq4", Purpose::Serve, gpus, |_| true).unwrap().program_set().names;
        let twins = names.iter().filter(|name| is_twin(name)).collect::<Vec<_>>();
        for kind in ["glm54_norm", "_rank_pack", if gpus == 2 { "_partial_h32" } else { "index_topk" }, "draft_bf16", "trellis_input",
            "trellis_output", "gate_up"] {
            let twin = twins.iter().find(|name| name.contains(kind)).unwrap_or_else(|| panic!("{kind} in {twins:?}")).as_str();
            for purpose in [Purpose::Plan, Purpose::Serve] {
                let error = format!("{:#}", list.open("fq4", purpose, gpus, |name| name != twin).unwrap_err());
                let named = twin.replace("_s12", "_s<splits>");
                assert!(error.contains(&named) || error.contains("no INT8 decode program for a row bucket"), "{twin}: {error}");
                let error = format!("{:#}", list.open("fq4", purpose, gpus, |name| !is_twin(name) || name == twin).unwrap_err());
                assert!(error.contains("glm54_mrope_rows_live"), "{twin}: {error}");
            }
        }
        // One that this launch doesn't run also shows a build with twins.
        let error = format!("{:#}", list.open("fq4", Purpose::Plan, gpus, |name| !is_twin(name)
            || name == ["glm54_dsa_candidate_merge_live", "glm54_index_topk_decode_m64_live"][gpus - 1]).unwrap_err());
        assert!(error.contains("glm54_mrope_rows_live"), "{error}");
    }
}

/// What the plan relies on: in a real build no twin takes more scratch than its plain program.
#[test]
#[ignore = "needs CUTEAFD_GLM54_PROGRAMS, the PROGRAMS.json of a build with live rows"]
fn a_build_gives_its_twins_the_scratch_of_the_plain_programs() -> Result<()> {
    // BMS records have no programs that count their rows.
    use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I8};
    let all: Value = serde_json::from_slice(&std::fs::read(std::env::var("CUTEAFD_GLM54_PROGRAMS")?)?)?;
    let bare = thinned(&all, |name| !is_twin(name));
    let package = package("fq4");
    for (gpus, decode_rows) in [(1, 64), (1, 128), (2, 64), (2, 128)] {
        for (kv, sms) in [Fp8, Bf16, I8].into_iter().flat_map(|kv| [(kv, 170), (kv, 188)]) {
            let cfg = package.catalog.cfg.clone().with_kv_cache(kv);
            let [listed, planned] = [(&all, Twins::Listed), (&bare, Twins::Planned)].map(|(list, twins)|
                StepPrograms::resolve_with(&cfg, list, &vec![sms; gpus], decode_rows, twins));
            let (listed, planned) = (listed?, planned?);
            ensure!(listed == planned, "{kv}, {gpus} cards, {sms} SMs, {decode_rows} rows: {} and {} bytes", listed.scratch, planned.scratch);
            println!("{kv}, {gpus} cards, {sms} SMs, {decode_rows} rows: {} bytes", listed.scratch);
        }
        let shape = StepShape { gpus, gpu: 0, decode_rows, prefill_rows: 2752, waves: 3, context: 1 << 20, sequences: 16 };
        let precision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
        let [listed, planned] = [(&all, Twins::Listed), (&bare, Twins::Planned)].map(|(list, twins)|
            DenseCore::resolve_with(&package.catalog, package.checkpoint.view.as_ref().unwrap(), list, &shape, precision, twins));
        ensure!(format!("{:?}", listed?) == format!("{:?}", planned?), "dense core, {gpus} cards, {decode_rows} rows");
    }
    ensure!(programs::lists(&all, is_twin), "a build without live rows shows nothing");
    Ok(())
}
