//! Private pre-weight check. Run this test binary alone with two reserved RTX GPUs,
//! CUTEAFD_DEPLOYMENT_TEST_HF_HOME, the matching CUTEAFD_NATIVE_LIB and
//! CUTEAFD_PROGRAM_MANIFEST, and CUTEAFD_LING_VISION_PEERS in serve order.
//! The placement test uses the idle census only. For official_still_spark_encode,
//! reserve Spark 0 too. Stage the arm64 still_startup test binary,
//! libcuteafd_native.so and dependencies together in CUTEAFD_LING_SPARK_KIT
//! on that host. The same absolute HF home must be readable on both hosts.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use cuteafd_daemon_shared::shared::vision::{
    normalization_lut,
    remote::{EncoderServer, RemoteEncoder},
    worker, EncoderService,
};
use cuteafd_engine::media::{EncodeJob, EncoderClient};
use cuteafd_family_ling3::families::ling3::{media::StillProcessor, serve::ServeArgs, startup};
use cuteafd_ffi::vision::{NativeVision, VisionLedger};
use cuteafd_loader_io::media::ImageProcessor;
use cuteafd_loader_ling3::families::ling3::workspace;
use cuteafd_loader_placement::{placement::planner as p, serving_capacity::spark_memory};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use std::{
    collections::BTreeSet,
    env,
    io::{BufRead, BufReader, Read, Write},
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

const REVISION: &str = "e3042e5f03c61d012b1574a0956bb03b16f464fc";

#[derive(Parser)]
struct Launch {
    #[command(flatten)]
    args: ServeArgs,
}

#[test]
#[ignore = "requires two RTX GPUs, official Ling FP8 snapshot and installed vision kit"]
fn official_still_pre_weight_placement() -> Result<()> {
    placement().map(|_| ())
}

fn snapshot() -> Result<PathBuf> {
    Ok(PathBuf::from(env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?)
        .join("hub/models--inclusionAI--Ling-3.2-flash/snapshots")
        .join(REVISION))
}

fn placement() -> Result<(Contract, startup::StillQualification)> {
    let snapshot = snapshot()?;
    let args = Launch::try_parse_from([
        "still-startup",
        "--snapshot",
        snapshot.to_str().unwrap(),
        "--manifest",
        &env::var("CUTEAFD_PROGRAM_MANIFEST")?,
        "--peers",
        &env::var("CUTEAFD_LING_VISION_PEERS")?,
        "--split-device",
        "1",
        "--max-sequences",
        "16",
    ])?
    .args;
    let mut hosts = BTreeSet::new();
    for peer in &args.peers {
        let host = spark_memory::normalize_host_identity(&peer.to_string())?;
        spark_memory::census_parts(&host)?;
        ensure!(hosts.insert(host), "duplicate physical Spark for {peer}");
    }
    ensure!(!hosts.is_empty(), "Spark-first test requires expert peers");

    let qualified = startup::qualify_still(&args, REVISION)?;
    let startup::StillQualification {
        plan,
        location,
        processor,
        tower,
    } = &qualified;
    assert_eq!(
        *location,
        p::Location {
            device: p::Device::Spark(0),
            domain: p::Domain::Managed
        }
    );
    let preparer = processor.preparer();
    assert_eq!(preparer.encoder(), tower.encoder_id(REVISION, 121));
    assert_eq!(
        preparer.config().max_image_tokens,
        tower.native.max_tokens as usize
    );

    let native = NativeVision::required(&args.native_lib, &tower.native)?;
    let prefill = plan.decisions.prefill;
    let uploads = workspace::image_uploads(
        tower.native.output_width as usize,
        prefill.rows,
        prefill.waves,
    )?;
    let charge = |id: &str, owner, lifetime| -> Result<u64> {
        let mut charges = plan.facts.allocations.iter().filter(|a| a.id == id);
        let a = charges.next().with_context(|| format!("missing {id}"))?;
        ensure!(
            charges.next().is_none() && a.location == owner && a.lifetime == lifetime,
            "wrong or duplicate owner for {id}"
        );
        eprintln!("planned {id} on {owner:?}: {} bytes", a.bytes);
        Ok(a.bytes)
    };
    let contract = Contract {
        spark: args.peers[0].ip(),
        rows: preparer.config().max_image_tokens,
        weights: charge("ling3.vision.weights", *location, p::Lifetime::RESIDENT)?,
        scratch: charge("ling3.vision.scratch", *location, p::Lifetime::TARGET)?,
        blas: native.blas_workspace,
        plan_hash: Sha256::digest(serde_json::to_vec(&(REVISION, &args.peers, plan))?).into(),
    };
    contract.check(native)?;
    ensure!(
        charge(
            workspace::IMAGE_UPLOAD_OWNER,
            p::Location::PINNED,
            p::Lifetime::TARGET
        )? == uploads.capacity_bytes()? as u64,
        "pinned upload charge mismatch"
    );
    for rank in 0..2 {
        let gpu = p::Location::coordinator(rank);
        let budget = plan
            .budgets
            .iter()
            .find(|b| b.locations.contains(&gpu))
            .expect("missing RTX budget");
        ensure!(
            matches!(budget.baseline, p::Baseline::Sampled { phase: p::Phase::Load, free, .. } if free > 0),
            "missing pre-weight CUDA sample for rank {rank}"
        );
        eprintln!("{} {:?}", budget.id, budget.baseline);
    }
    Ok((contract, qualified))
}

const TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Serialize, Deserialize)]
struct Contract {
    spark: IpAddr,
    rows: usize,
    weights: u64,
    scratch: u64,
    blas: u64,
    plan_hash: [u8; 32],
}

impl Contract {
    fn check(&self, ledger: VisionLedger) -> Result<()> {
        ensure!(
            ledger.weights == self.weights
                && ledger.blas_workspace == self.blas
                && ledger.scratch.checked_add(ledger.blas_workspace) == Some(self.scratch),
            "Ling ledger {ledger:?} differs from weights {}, scratch {} including BLAS {}",
            self.weights,
            self.scratch,
            self.blas
        );
        Ok(())
    }

    // Include the locally derived processor identity (normalization and resize)
    // in addition to the wire's encoder ID and patch geometry.
    fn binding(&self, processor: &cuteafd_loader_io::media::ProcessorConfig) -> Result<[u8; 32]> {
        Ok(Sha256::digest(serde_json::to_vec(&(self, processor.id().0))?).into())
    }
}

#[test]
#[ignore = "private arm64 owner launched by official_still_spark_encode"]
fn spark_still_owner() -> Result<()> {
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    let contract: Contract = serde_json::from_str(&line)?;
    let library = PathBuf::from(env::var("CUTEAFD_NATIVE_LIB")?);
    let sm = worker::architecture(&library)?;
    ensure!(sm == 121, "expected Spark SM121, got {sm}");
    let (processor, tower) = StillProcessor::load(&snapshot()?, REVISION, sm, contract.rows)?;
    let prep = processor.preparer();
    ensure!(
        prep.config().max_image_tokens == contract.rows,
        "Spark row cap mismatch"
    );
    let handshake = worker::image_handshake(
        &tower,
        prep.config(),
        prep.encoder(),
        contract.binding(prep.config())?,
    );
    contract.check(NativeVision::required(&library, &tower.native)?)?;
    let admitted = contract
        .weights
        .checked_add(contract.scratch)
        .context("tower admission overflow")?;
    let service = EncoderService::start(tower, library, 0, admitted)?;
    contract.check(service.ledger)?;
    ensure!(
        service.ledger.device_allocations == 2,
        "expected one weight arena and one scratch arena"
    );
    eprintln!("Spark 0 live {:?}", service.ledger);
    let server = EncoderServer::start(
        SocketAddr::new(contract.spark, 0),
        handshake,
        service,
        normalization_lut(prep.config()),
        TIMEOUT,
    )?;
    println!("\nLING_READY {}", server.address);
    std::io::stdout().flush()?;
    line.clear();
    std::io::stdin().read_line(&mut line)?;
    ensure!(line == "done\n", "coordinator exited before encode");
    drop(server);
    Ok(())
}

fn still_job(processor: &StillProcessor, width: usize) -> Result<EncodeJob> {
    let prep = processor.preparer();
    let image = prep.config().prepare(
        include_bytes!("../../../../assets/brand/cuteafd-logo.png"),
        prep.encoder(),
    )?;
    Ok(EncodeJob::image_with_pixels(
        image.key,
        [image.grid.t, image.grid.h, image.grid.w],
        image.rgb8,
        image.pixels,
        image.tokens,
        width,
    ))
}

#[test]
#[ignore = "requires two RTX GPUs, Spark 0 and matching native kits"]
fn official_still_spark_encode() -> Result<()> {
    // SSH joins its remote arguments into a shell command. Restrict both
    // paths to literal absolute names before building that command.
    let kit = env::var("CUTEAFD_LING_SPARK_KIT")?;
    let home = env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?;
    for path in [&kit, &home] {
        ensure!(
            path.starts_with('/')
                && path
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"/._-".contains(&c)),
            "invalid remote path"
        );
    }
    let (contract, qualified) = placement()?;
    let prep = qualified.processor.preparer();
    let expected = worker::image_handshake(
        &qualified.tower,
        prep.config(),
        prep.encoder(),
        contract.binding(prep.config())?,
    );
    let job = still_job(&qualified.processor, expected.output_width as usize)?;
    let host = spark_memory::normalize_host_identity(&contract.spark.to_string())?;
    let mut child = Command::new("ssh")
        .args(["-T","-oBatchMode=yes","-oConnectTimeout=10","-oServerAliveInterval=10","-oServerAliveCountMax=3"])
        .arg(host)
        .arg(format!(
            "exec timeout 300 env LD_LIBRARY_PATH={kit} CUTEAFD_NATIVE_LIB={kit}/libcuteafd_native.so \
             CUTEAFD_DEPLOYMENT_TEST_HF_HOME={home} {kit}/still_startup \
             --exact spark_still_owner --ignored --nocapture --test-threads=1"
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    let result = (|| -> Result<()> {
        writeln!(input, "{}", serde_json::to_string(&contract)?)?;
        let mut lines = output.by_ref().lines();
        let address: SocketAddr = loop {
            let line = lines.next().context("Spark ended before admission")??;
            if let Some(value) = line.strip_prefix("LING_READY ") {
                break value.parse()?;
            }
            eprintln!("{line}");
        };
        ensure!(address.ip() == contract.spark, "unexpected Spark {address}");
        let mut client = RemoteEncoder::connect(vec![address], expected, TIMEOUT)?;
        let bytes = job.feature_bytes()?;
        let key = job.key;
        let ticket = client.submit(job)?;
        let deadline = Instant::now() + TIMEOUT;
        let reply = loop {
            if let Some(reply) = client.poll(ticket) {
                break reply?;
            }
            if Instant::now() >= deadline {
                client.cancel(ticket);
                anyhow::bail!("Spark still encode timeout");
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        ensure!(
            reply.key == key && reply.features.len() == bytes && bytes > 0,
            "wrong Spark output"
        );
        let mut nonzero = false;
        for pair in reply.features.chunks_exact(2) {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            ensure!(bits & 0x7f80 != 0x7f80, "nonfinite Spark feature");
            nonzero |= bits & 0x7fff != 0;
        }
        ensure!(nonzero, "empty Spark projection");
        eprintln!(
            "Spark still {bytes} bytes, SHA256 {:x}",
            Sha256::digest(&reply.features)
        );
        drop(client);
        writeln!(input, "done")?;
        Ok(())
    })();
    drop(input);
    let drain = std::io::copy(&mut output, &mut std::io::stderr());
    let status = child.wait()?;
    result?;
    drain?;
    ensure!(status.success(), "Spark owner failed: {status}");
    Ok(())
}

#[test]
#[ignore = "CPU preflight with official Ling snapshot and native vision kit"]
fn official_still_kit_contract() -> Result<()> {
    use cuteafd_loader_ling3::families::ling3::vision::MAX_MERGED_ROWS;
    let (processor, tower) = StillProcessor::load(&snapshot()?, REVISION, 121, MAX_MERGED_ROWS)?;
    let native = NativeVision::required(
        &PathBuf::from(env::var("CUTEAFD_NATIVE_LIB")?),
        &tower.native,
    )?;
    let prep = processor.preparer();
    let contract = Contract {
        spark: env::var("CUTEAFD_LING_VISION_PEERS")?
            .split(',')
            .next()
            .unwrap()
            .parse::<SocketAddr>()?
            .ip(),
        rows: prep.config().max_image_tokens,
        weights: native.weights,
        scratch: native.scratch + native.blas_workspace,
        blas: native.blas_workspace,
        // Only the native requirement is available in this CPU-only check.
        plan_hash: Sha256::digest(serde_json::to_vec(&(
            REVISION,
            prep.encoder().0,
            native.weights,
            native.scratch,
            native.blas_workspace,
        ))?)
        .into(),
    };
    let mut remote: Contract = serde_json::from_slice(&serde_json::to_vec(&contract)?)?;
    let binding = contract.binding(prep.config())?;
    assert_eq!(binding, remote.binding(prep.config())?);
    remote.check(native)?;
    remote.blas -= 1;
    assert!(remote.check(native).is_err());
    remote.blas += 1;
    remote.weights -= 1;
    remote.scratch += 1;
    assert!(remote.check(native).is_err());
    assert_ne!(binding, remote.binding(prep.config())?);
    let job = still_job(&processor, tower.native.output_width as usize)?;
    job.validate()?;
    eprintln!(
        "official still {:?}, {} projected rows, {native:?}",
        job.image_input()?.0,
        job.tokens
    );
    Ok(())
}
