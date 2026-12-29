//! One bounded MAGI-2 session per worker process. No public HTTP listener.
use anyhow::{ensure, Result};
use clap::Parser;
use cuteafd_ffi::NativeLibrary;
use magi2_transport::{serve, Driver, Load, Session, Weights};
use std::{
    collections::BTreeMap,
    fs,
    net::{SocketAddr, TcpListener},
    os::fd::AsRawFd,
    path::PathBuf,
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    native: PathBuf,
    #[arg(long)]
    programs: PathBuf,
    #[arg(long)]
    checkpoint: PathBuf,
    #[arg(long)]
    session: PathBuf,
    #[arg(long)]
    owner: u8,
    #[arg(long, default_value_t = 0)]
    device: i32,
    #[arg(long,value_parser=["mount","auto","push"],default_value="auto")]
    load: String,
    #[arg(long)]
    audit_arena: bool,
    /// One local RoCE control address per nonempty RTX origin in rank order.
    #[arg(long, required = true)]
    listen: Vec<SocketAddr>,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();
    let session: Session = serde_json::from_slice(&fs::read(args.session)?)?;
    ensure!(
        args.listen.len() == usize::from(session.rtx_count).min(session.valid_tokens as usize),
        "supply one control bind address per active origin"
    );
    let mode = match args.load.as_str() {
        "mount" => Load::Mount,
        "push" => Load::Push,
        _ => Load::Auto,
    };
    // SAFETY: private operator arguments designate the trusted native DSO and AOT export.
    let lib = unsafe { NativeLibrary::load(args.native.canonicalize()?)? };
    lib.cuda_set_device(args.device)?;
    let weights = Weights::load(
        &lib,
        &args.checkpoint,
        &session.assignment()?,
        args.owner,
        mode,
    )?;
    if args.audit_arena {
        eprintln!(
            "owner={} mode={:?} arena_sha256={}",
            args.owner,
            weights.loaded_by,
            weights.digest()?
        );
    }
    let plan = session.plan(&weights.header_digest)?;
    // SAFETY: the thread never switches device. Worker and QPs retire before the library.
    let mut driver = unsafe {
        Driver::open(
            &lib,
            &args.programs,
            plan.schedule().max_rows_per_wave,
            weights.mask.count_ones() as u8,
        )?
    };
    let listeners = args
        .listen
        .into_iter()
        .map(TcpListener::bind)
        .collect::<std::io::Result<Vec<_>>>()?;
    eprintln!(
        "M2AF ready owner={} mode={:?} headers_sha256={}",
        args.owner, weights.loaded_by, weights.header_digest
    );
    let mut sockets = BTreeMap::new();
    for (i, listener) in listeners.into_iter().enumerate() {
        let mut fd = libc::pollfd {
            fd: listener.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one live listener descriptor and a single blocking deadline.
        let ready = unsafe { libc::poll(&mut fd, 1, 120_000) };
        ensure!(
            ready == 1 && fd.revents & libc::POLLIN != 0,
            "origin {i} failed to connect"
        );
        listener.set_nonblocking(true)?;
        let (socket, _) = listener.accept()?;
        socket.set_nonblocking(false)?;
        sockets.insert(i as u8, socket);
    }
    serve(&plan, args.owner, &weights, &mut driver, sockets)
}
