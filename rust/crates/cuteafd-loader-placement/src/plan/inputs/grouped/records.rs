//! Compact rows from placement_groups.records.pack. Indices are local to a single job.
use super::*;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};

fn sha256(encoded: &str) -> Result<[u8; 32]> {
    let mut bytes = [0; 32];
    ensure!(
        URL_SAFE_NO_PAD.decode_slice(encoded, &mut bytes)? == 32,
        "invalid compact SHA-256"
    );
    Ok(bytes)
}

fn expand(prev: &str, prefix: usize, suffix: &str) -> Result<String> {
    // Python commonprefix counts Unicode code points, not UTF-8 bytes.
    let text = prev.chars().take(prefix).collect::<String>() + suffix;
    ensure!(
        text.chars()
            .zip(prev.chars())
            .take_while(|(a, b)| a == b)
            .count()
            == prefix,
        "invalid prefix length"
    );
    Ok(text)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    schema: u32,
    paths: Vec<(usize, String, String)>,
    reads: Vec<Vec<usize>>,
    sources_xxh128: String,
    symbols: Vec<(usize, String)>,
    ir: Vec<String>,
    images: Vec<(String, Vec<[usize; 4]>)>,
    rows: Vec<Row>,
}

#[derive(Deserialize)]
struct Row(
    (usize, String),
    usize,
    u8,
    usize,
    Option<String>,
    String,
    Vec<usize>,
    Option<String>,
    u8,
);

fn sources(paths: Vec<(usize, String, String)>) -> Result<BTreeMap<String, String>> {
    let mut sources = BTreeMap::new();
    let mut prev = String::new();
    for (prefix, suffix, sha) in paths {
        let path = expand(&prev, prefix, &suffix)?;
        relative(&path)?;
        ensure!(path > prev, "invalid source path order");
        let sha = sha256(&sha)?
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        prev = path.clone();
        sources.insert(path, sha);
    }
    ensure!(!sources.is_empty(), "empty sources");
    Ok(sources)
}

pub(super) fn verify(raw: &[u8], job: &Job) -> Result<()> {
    let index: Index = serde_json::from_value(decode(raw)?)?;
    let paths = sources(index.paths)?;
    ensure!(
        index.schema == 3
            && index.sources_xxh128 == job.reads_xxh128
            && key("read-results", json!(paths))? == job.reads_xxh128,
        "invalid source evidence"
    );
    let mut seen = BTreeSet::new();
    let mut used_paths = BTreeSet::new();
    for ids in &index.reads {
        ensure!(
            !ids.is_empty()
                && ids.windows(2).all(|p| p[0] < p[1])
                && ids[ids.len() - 1] < paths.len()
                && seen.insert(ids),
            "invalid source references"
        );
        used_paths.extend(ids.iter().copied());
    }
    ensure!(used_paths.len() == paths.len(), "unreferenced source");
    let mut irs = BTreeSet::new();
    for ir in &index.ir {
        ensure!(irs.insert(sha256(ir)?), "duplicate IR");
    }
    let mut symbols = Vec::<String>::new();
    let mut distinct = BTreeSet::new();
    for (prefix, suffix) in index.symbols {
        let symbol = expand(symbols.last().map_or("", String::as_str), prefix, &suffix)?;
        ensure!(
            !symbol.is_empty() && distinct.insert(symbol.clone()),
            "invalid symbol dictionary"
        );
        symbols.push(symbol);
    }
    let mut images = BTreeSet::new();
    let mut used_symbols = BTreeSet::new();
    for (sha, kernels) in &index.images {
        sha256(sha)?;
        ensure!(
            images.insert(sha) && !kernels.is_empty(),
            "invalid cubin inventory"
        );
        let mut previous = None;
        for [id, ..] in kernels {
            let symbol = symbols.get(*id).context("invalid symbol reference")?;
            ensure!(
                previous.is_none_or(|p| p < symbol),
                "unordered kernel resources"
            );
            previous = Some(symbol);
            used_symbols.insert(id);
        }
    }
    ensure!(used_symbols.len() == symbols.len(), "unreferenced symbol");
    let mut labels = Vec::<String>::new();
    let mut unique = BTreeSet::new();
    let mut reads = BTreeSet::new();
    let mut used_ir = BTreeSet::new();
    let mut cubins = BTreeSet::new();
    for Row((prefix, suffix), read, kind, ir, abi, object, refs, plan, parity) in &index.rows {
        let label = expand(labels.last().map_or("", String::as_str), *prefix, suffix)?;
        relative(&label)?;
        ensure!(
            unique.insert(label.clone())
                && *read < index.reads.len()
                && *parity == 1
                && *kind <= 1
                && (*kind == 1 || abi.is_some()),
            "invalid label or parity {label}"
        );
        ensure!(*ir < irs.len(), "invalid IR reference");
        used_ir.insert(ir);
        sha256(object)?;
        if let Some(abi) = abi {
            sha256(abi)?;
        }
        if let Some(plan) = plan {
            hex(plan, 32)?;
        }
        ensure!(
            !refs.is_empty() && refs.iter().all(|i| *i < images.len()),
            "bad cubin reference"
        );
        cubins.extend(refs.iter().copied());
        reads.insert(read);
        labels.push(label);
    }
    ensure!(
        used_ir.len() == irs.len()
            && reads.len() == index.reads.len()
            && cubins.len() == images.len(),
        "unused IR, read set or cubin"
    );
    // The verified GROUP.json binds the ordered records. Only generic jobs
    // also have a pre-dispatch catalog of object labels.
    let expected = if job.name.contains("/programs/") {
        key("labels", json!(labels))?
    } else {
        key("package-labels", json!(job.recipe_xxh128))?
    };
    ensure!(
        !labels.is_empty() && expected == job.labels_xxh128,
        "incorrect ordered labels or package recipe"
    );
    Ok(())
}

#[test]
fn source_prefix_counts_characters() {
    let paths = |n| {
        vec![
            (0, "éa".into(), URL_SAFE_NO_PAD.encode("a".repeat(32))),
            (n, "b".into(), URL_SAFE_NO_PAD.encode("b".repeat(32))),
        ]
    };
    assert!(sources(paths(1)).unwrap().contains_key("éb"));
    assert!(sources(paths(3)).is_err());
    assert!(sources(paths(0)).is_err());
}
