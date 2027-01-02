//! CPU-only inspection of a Base snapshot or its exported raw JSON main header.
//! cargo run -p cuteafd-sidecar-tts --example check_qwen3_tts_base -- SNAPSHOT [HEADER_JSON]
use std::{env, fs, path::PathBuf};

use anyhow::{ensure, Context, Result};
use cuteafd_sidecar_tts::weights::{
    base::{build_speaker_plan, validate_base_main},
    parse_safetensors_header,
};

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let root = PathBuf::from(args.next().context("expected SNAPSHOT [HEADER_JSON]")?);
    if let Some(raw) = args.next() {
        ensure!(args.next().is_none(), "expected SNAPSHOT [HEADER_JSON]");
        let path = PathBuf::from(raw);
        let header = parse_safetensors_header(&path, &fs::read(&path)?)?;
        let bytes = validate_base_main(&fs::read(root.join("config.json"))?, &path, &header)?;
        println!(
            "Base main metadata OK ({} tensors, {bytes} speaker encoder bytes).",
            header.len()
        );
    } else {
        let plan = build_speaker_plan(&root)?;
        let mut packed = vec![0; usize::try_from(plan.weight_bytes())?];
        plan.pack_into(&mut packed)?;
        println!(
            "Packed {} Base speaker tensors into {} bytes.",
            plan.uploads().len(),
            packed.len()
        );
    }
    println!("Speech tokenizer and inference unchecked.");
    Ok(())
}
