//! CPU-only inspection of a Base snapshot or its exported raw JSON main header.
//! cargo run -p cuteafd-sidecar-tts --example check_qwen3_tts_base -- SNAPSHOT [HEADER_JSON]
use std::{env, fs, path::PathBuf};

use anyhow::{ensure, Context, Result};
use cuteafd_sidecar_tts::weights::{
    base::validate_base_main, parse_safetensors_header, read_safetensors_header,
};

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let root = PathBuf::from(args.next().context("expected SNAPSHOT [HEADER_JSON]")?);
    let config = fs::read(root.join("config.json"))?;
    let (path, header) = if let Some(raw) = args.next() {
        ensure!(args.next().is_none(), "expected SNAPSHOT [HEADER_JSON]");
        let path = PathBuf::from(raw);
        let header = parse_safetensors_header(&path, &fs::read(&path)?)?;
        (path, header)
    } else {
        let path = root.join("model.safetensors");
        let (_, header) = read_safetensors_header(&path)?;
        (path, header)
    };
    let bytes = validate_base_main(&config, &path, &header)?;
    println!("Base main metadata OK ({} tensors, {bytes} speaker encoder bytes). Speech tokenizer and inference unchecked.", header.len());
    Ok(())
}
