//! Explicit, immutable placement_groups.store snapshots. The caller supplies the
//! independently resolved request and seal. Never follow current or use a legacy store.
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use xxhash_rust::xxh3::xxh3_128;

mod producer;
mod records;
#[cfg(test)]
mod tests;

const GROUP_SCHEMA: u32 = 2;
const BUDGET: usize = 5 * 1024 * 1024;
const TARGETS: [[u32; 3]; 2] = [[12, 0, 170], [12, 0, 188]];
const WORKER: &str = "all/share/PROGRAMS.spark.json";
const OWNERS: &[&str] = &[
    "shared-core",
    "v4",
    "v41",
    "glm",
    "glmf",
    "mimo",
    "qwen",
    "step5",
    "kimi",
    "muse",
    "ml4",
    "hy4",
    "minimax",
    "inkling2",
    "ergo",
    "ernie55f",
    "lfm3",
    "ling3",
    "nemochonk",
];

/// The set key commits to ordered job keys, their receipts and the assembly layout.
/// The separate receipt digest also covers output paths, lengths and hashes.
pub struct Request<'a> {
    pub checkout: &'a Path,
    pub set_xxh128: &'a str,
    pub receipt_xxh128: &'a str,
    pub revision: &'a str,
    pub source_tree_sha256: &'a str,
    pub selection_xxh128: &'a str,
    pub build_kind: &'a str,
    pub toolchain_xxh128: &'a str,
    pub pmul_aot_inputs: Option<Pmul<'a>>,
}

pub struct Pmul<'a> {
    pub sm120: &'a str,
    pub sm121: &'a str,
    pub worker_union: &'a str,
}

/// Keep exactly the bytes verified during lookup, independent of subsequent disk changes.
pub struct Snapshot {
    files: BTreeMap<String, Vec<u8>>,
    #[cfg(test)]
    pub receipt_bytes: usize,
}

#[cfg(test)]
impl Snapshot {
    pub fn read(&self, name: &str) -> Result<&[u8]> {
        self.files
            .get(name)
            .map(Vec::as_slice)
            .with_context(|| format!("unlisted placement file {name}"))
    }
}

fn hex(s: &str, n: usize) -> Result<()> {
    ensure!(
        s.len() == n
            && s.bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f')),
        "invalid {n}-digit digest"
    );
    Ok(())
}

fn relative(s: &str) -> Result<()> {
    ensure!(
        !s.contains(['\\', '\0']) && s.split('/').all(|p| !matches!(p, "" | "." | "..")),
        "invalid placement path {s:?}"
    );
    Ok(())
}

fn digest(data: &[u8]) -> String {
    format!("{:032x}", xxh3_128(data))
}

fn canonical(mut v: Value) -> Result<Vec<u8>> {
    fn valid(v: &Value) -> bool {
        match v {
            Value::Array(a) => a.iter().all(valid),
            Value::Object(m) => m.values().all(valid),
            _ => !v.is_f64(),
        }
    }
    ensure!(valid(&v), "non-integer placement number");
    v.sort_all_objects();
    Ok(serde_json::to_vec(&v)?)
}

fn key(domain: &str, v: Value) -> Result<String> {
    let mut data = format!("placement-v1\0{domain}\0").into_bytes();
    data.extend(canonical(v)?);
    Ok(digest(&data))
}

fn decode(raw: &[u8]) -> Result<Value> {
    let value: Value = serde_json::from_slice(raw)?;
    // Re-encoding also rejects duplicate keys at any depth.
    ensure!(
        canonical(value.clone())? == raw,
        "noncanonical placement receipt"
    );
    Ok(value)
}

type Files = BTreeMap<String, Vec<u8>>;

fn directory(path: &Path) -> Result<()> {
    ensure!(
        path.symlink_metadata()?.is_dir(),
        "not a real directory {}",
        path.display()
    );
    Ok(())
}

fn inventory(
    root: &Path,
    marker: &str,
    seal: &str,
    receipt_bytes: &mut usize,
) -> Result<(Value, Files)> {
    directory(root)?;
    let path = root.join(marker);
    let meta = path.symlink_metadata()?;
    ensure!(meta.is_file(), "invalid {marker} size or type");
    let raw = fs::read(path)?;
    ensure!(digest(&raw) == seal, "wrong {marker} seal");
    *receipt_bytes = receipt_bytes
        .checked_add(raw.len())
        .context("placement receipt size overflow")?;
    let mut header = decode(&raw)?;
    let obj = header.as_object_mut().context("expected receipt object")?;
    let schema = if marker == "GROUP.json" { GROUP_SCHEMA } else { 1 };
    ensure!(
        obj.remove("schema") == Some(json!(schema))
            && obj.remove("required_features") == Some(json!([])),
        "unsupported {marker}"
    );
    let empty: Vec<String> =
        serde_json::from_value(obj.remove("empty").context("missing directory list")?)?;
    let entries: BTreeMap<String, (u64, String)> =
        serde_json::from_value(obj.remove("files").context("missing file list")?)?;
    ensure!(
        empty.windows(2).all(|p| p[0] < p[1]) && (marker != "GROUP.json" || empty.is_empty()),
        "invalid directory list"
    );
    let mut dirs = BTreeSet::new();
    for name in empty.iter().chain(entries.keys()) {
        relative(name)?;
        let mut parent = Path::new(name);
        while let Some(p) = parent.parent() {
            if p.as_os_str().is_empty() {
                break;
            }
            dirs.insert(p);
            parent = p;
        }
    }
    dirs.extend(empty.iter().map(Path::new));
    let mut files = Files::new();
    let mut pending = vec![root.to_owned()];
    while let Some(dir) = pending.pop() {
        for child in fs::read_dir(dir)? {
            let child = child?;
            let path = child.path();
            let sub = path.strip_prefix(root)?;
            if sub == Path::new(marker) {
                continue;
            }
            if child.file_type()?.is_dir() {
                ensure!(dirs.remove(sub), "unlisted directory {}", path.display());
                pending.push(path);
                continue;
            }
            let name = sub.to_str().context("invalid UTF-8 path")?;
            let (size, hash) = entries
                .get(name)
                .with_context(|| format!("unlisted file {name}"))?;
            ensure!(
                child.file_type()?.is_file() && child.metadata()?.len() == *size,
                "invalid placement file {name}"
            );
            if name == "RECORDS.json" {
                *receipt_bytes = receipt_bytes
                    .checked_add(usize::try_from(*size)?)
                    .context("placement receipt size overflow")?;
            }
            let bytes = fs::read(&path)?;
            ensure!(
                bytes.len() as u64 == *size && digest(&bytes) == *hash,
                "placement checksum mismatch {name}"
            );
            files.insert(name.to_owned(), bytes);
        }
    }
    ensure!(
        dirs.is_empty() && entries.len() == files.len(),
        "incomplete placement inventory"
    );
    Ok((header, files))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    owner: String,
    name: String,
    recipe_xxh128: String,
    normalizer_xxh128: String,
    encoder_xxh128: String,
    closure_xxh128: String,
    reads_xxh128: String,
    toolchain_xxh128: String,
    labels_xxh128: String,
    build_kind: String,
}

fn group(
    root: &Path,
    request: &Request<'_>,
    producer: &producer::Producer,
    [owner, name, id, seal]: &[String; 4],
    receipt_bytes: &mut usize,
) -> Result<()> {
    ensure!(OWNERS.contains(&owner.as_str()), "unknown owner {owner}");
    relative(name)?;
    hex(id, 32)?;
    hex(seal, 32)?;
    let parent = root.join(owner);
    directory(&parent)?;
    let (header, mut files) = inventory(&parent.join(id), "GROUP.json", seal, receipt_bytes)?;
    let mut job_data = header["job"].clone();
    let job: Job = serde_json::from_value(job_data.clone())?;
    ensure!(
        &job.owner == owner
            && &job.name == name
            && job.toolchain_xxh128 == request.toolchain_xxh128
            && job.normalizer_xxh128 == producer.normalizer
            && job.build_kind == request.build_kind,
        "wrong group request"
    );
    hex(&job.encoder_xxh128, 32)?;
    hex(&job.recipe_xxh128, 32)?;
    hex(&job.closure_xxh128, 32)?;
    ensure!(
        header
            == json!({"job":job_data,"job_xxh128":id,"cuda_initialized":false,"targets":TARGETS}),
        "wrong group header"
    );
    job_data["targets"] = json!(TARGETS);
    job_data["group_schema"] = json!(GROUP_SCHEMA);
    ensure!(key("job", job_data)? == *id, "wrong job key");
    let records = files.remove("RECORDS.json").context("missing records")?;
    ensure!(
        !files.is_empty()
            && files
                .keys()
                .all(|n| n.starts_with("fragments/") && n.ends_with(".json")),
        "invalid fragments"
    );
    if name.contains("/programs/") {
        ensure!(
            name.split('/').nth(2) == Some(owner)
                && files.len() == 1
                && files.contains_key("fragments/catalog.json"),
            "wrong program owner or payload"
        );
    }
    producer.check_recipe(&job, &files)?;
    records::verify(&records, &job)
}

type Groups = Vec<[String; 4]>;

fn verify_layout(layout: &Value, groups: &Groups) -> Result<()> {
    let mut names = BTreeSet::new();
    ensure!(
        layout.as_object().is_some_and(|o| o.len() == 4),
        "invalid layout"
    );
    for scope in ["all", "131072", "1048576"] {
        let runs: Vec<(String, u64)> = serde_json::from_value(layout[scope]["runs"].clone())?;
        ensure!(!runs.is_empty(), "empty catalog");
        for (name, count) in runs {
            ensure!(
                count > 0 && name.starts_with(&format!("{scope}/programs/")),
                "invalid program run"
            );
            names.insert(name);
        }
    }
    let packages: Vec<String> = serde_json::from_value(layout["packages"].clone())?;
    for name in packages {
        ensure!(
            !name.contains("/programs/") && names.insert(name),
            "duplicate package"
        );
    }
    ensure!(
        groups.len() == names.len() && groups.iter().all(|g| names.remove(&g[1])),
        "group inventory differs from assembly"
    );
    Ok(())
}

/// Read a private candidate by exact key. No discovery, publication or pointer changes.
pub fn read(root: &Path, request: &Request<'_>) -> Result<Snapshot> {
    hex(request.set_xxh128, 32)?;
    hex(request.receipt_xxh128, 32)?;
    hex(request.selection_xxh128, 32)?;
    hex(request.toolchain_xxh128, 32)?;
    hex(request.revision, 40)?;
    hex(request.source_tree_sha256, 64)?;
    ensure!(
        matches!(request.build_kind, "development" | "release"),
        "invalid build kind"
    );
    let mut receipt_bytes = 0;
    let sets = root.join("placement-sets/sets");
    let groups = root.join("placement-groups");
    for path in [root, &root.join("placement-sets"), &sets, &groups] {
        directory(path)?;
    }
    let (mut header, files) = inventory(
        &sets.join(request.set_xxh128),
        "SET.json",
        request.receipt_xxh128,
        &mut receipt_bytes,
    )?;
    let pmul = if let Some(p) = &request.pmul_aot_inputs {
        for sha in [p.sm120, p.sm121, p.worker_union] {
            hex(sha, 64)?;
        }
        let worker = files.get(WORKER).context("missing PMUL companion")?;
        ensure!(
            format!("{:x}", Sha256::digest(worker)) == p.worker_union,
            "wrong PMUL worker"
        );
        json!({"sm120":p.sm120,"sm121":p.sm121,"worker_union":p.worker_union})
    } else {
        ensure!(!files.contains_key(WORKER), "unexpected PMUL companion");
        json!({})
    };
    let inputs = header.as_object_mut().context("invalid set")?;
    ensure!(
        inputs.remove("set_xxh128") == Some(json!(request.set_xxh128))
            && inputs.len() == 8
            && key("set", header.clone())? == request.set_xxh128,
        "wrong set identity"
    );
    ensure!(
        header["revision"] == request.revision
            && header["source_tree_sha256"] == request.source_tree_sha256
            && header["selection_xxh128"] == request.selection_xxh128
            && header["pmul_aot_inputs"] == pmul
            && header["assembly_xxh128"] == key("assembly", header["layout"].clone())?,
        "placement selection mismatch"
    );
    let producer = producer::Producer::load(request.checkout)?;
    ensure!(
        header["assembler_xxh128"] == producer.assembler,
        "wrong placement assembler"
    );
    let refs: Groups = serde_json::from_value(header["groups"].clone())?;
    verify_layout(&header["layout"], &refs)?;
    for reference in &refs {
        group(&groups, request, &producer, reference, &mut receipt_bytes)
            .with_context(|| format!("checking {}", reference[1]))?;
    }
    ensure!(
        files
            .keys()
            .all(|n| n.starts_with("all/") || n.starts_with("v4/"))
            && files.contains_key("all/share/PROGRAMS.json"),
        "invalid placement views"
    );
    for family in ["flash", "pro"] {
        for tp in [1, 2] {
            for context in [131072, 1048576] {
                ensure!(
                    files.contains_key(&format!("v4/{family}-{tp}-{context}/PROGRAMS.json")),
                    "missing V4 view"
                );
            }
        }
    }
    if receipt_bytes > BUDGET * 4 / 5 {
        tracing::warn!(
            receipt_bytes,
            budget = BUDGET,
            "placement receipts exceed 80% of publication budget"
        );
    }
    Ok(Snapshot {
        files,
        #[cfg(test)]
        receipt_bytes,
    })
}

/// Open the immutable pair selected at gate preflight. A direct planner
/// resolves ACTIVE only when it hasn't already received an explicit pin.
pub(super) fn activated(view: &Path, kind: &str) -> Result<Option<Files>> {
    activated_with(view, kind, std::env::var_os("CUTEAFD_PLACEMENT_RELEASE"), || {
        let source = cuteafd_core::paths::try_repo_root().map_err(anyhow::Error::msg)?;
        let fork = serde_json::from_str(include_str!("../../../../../../third_party/sparkinfer.lock.json"))?;
        Ok((source, fork))
    })
}

fn activated_with(
    view: &Path,
    kind: &str,
    pin: Option<std::ffi::OsString>,
    checkout: impl FnOnce() -> Result<(std::path::PathBuf, Value)>,
) -> Result<Option<Files>> {
    let Some(set) = view.parent() else {
        return Ok(None);
    };
    let Some(sets) = set.parent() else {
        return Ok(None);
    };
    let Some(store) = sets.parent() else {
        return Ok(None);
    };
    if !sets.ends_with("sets") || !store.ends_with("placement-sets") {
        return Ok(None);
    }
    ensure!(view.ends_with(kind), "wrong grouped placement view");
    let root = store.parent().context("missing placement root")?;
    let token = match pin {
        Some(token) => token.into_string().map_err(|_| anyhow::anyhow!("invalid release"))?,
        None => {
            let state = decode(&fs::read(store.join("ACTIVE.json"))?)?;
            ensure!(state["schema"] == 1 && state["phase"] == "ready", "placement switch incomplete");
            state["release"].as_str().context("missing release")?.to_owned()
        }
    };
    hex(&token, 32)?;
    directory(&store.join("releases"))?;
    let path = store.join("releases").join(&token);
    ensure!(path.symlink_metadata()?.is_file(), "invalid placement release");
    let raw = fs::read(path)?;
    ensure!(digest(&raw) == token, "placement release changed");
    let doc = decode(&raw)?;
    let set_id = doc["set"].as_str().context("missing set key")?;
    ensure!(doc["schema"] == 1 && set == sets.join(set_id), "crossed grouped placement");
    let (source, fork) = checkout()?;
    for scope in ["all", "v4"] {
        let fingerprint = &doc["fingerprints"][scope];
        ensure!(fingerprint["sparkinfer_revision"] == fork["revision"]
            && fingerprint["source_tree_sha256"] == fork["source_tree_sha256"], "stale grouped fork");
        super::validate_sources(fingerprint, &source, scope, "stale grouped placement")?;
    }
    let pmul = &doc["pmul"];
    let request = Request {
        checkout: &source,
        set_xxh128: set_id,
        receipt_xxh128: doc["receipt"].as_str().context("missing receipt")?,
        revision: fork["revision"].as_str().context("missing fork pin")?,
        source_tree_sha256: fork["source_tree_sha256"].as_str().context("missing tree")?,
        selection_xxh128: doc["selection"].as_str().context("missing selection")?,
        toolchain_xxh128: doc["toolchain"].as_str().context("missing toolchain")?,
        build_kind: "development",
        pmul_aot_inputs: Some(Pmul {
            sm120: pmul["sm120"].as_str().context("missing SM120 PMUL")?,
            sm121: pmul["sm121"].as_str().context("missing SM121 PMUL")?,
            worker_union: pmul["worker_union"].as_str().context("missing PMUL union")?,
        }),
    };
    let pair = read(root, &request)?;
    let prefix = format!("{kind}/");
    Ok(Some(pair.files.into_iter().filter_map(|(path, bytes)| {
        path.strip_prefix(&prefix).map(|name| (name.to_owned(), bytes))
    }).collect()))
}
