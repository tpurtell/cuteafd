//! Standalone `magi2-sparkd` binary entrypoint (equivalent to `cuteafd-magi2 spark-worker`).

mod spark_worker;

use anyhow::Result;
use clap::Parser;
use spark_worker::{run_spark_worker, SparkWorkerArgs};

#[derive(Parser, Debug)]
#[command(
    name = "magi2-sparkd",
    about = "MAGI-2 482B NVFP4 AFD Spark Worker Daemon (serves M2AF MoE & M2AT attention over TCP/RoCE)"
)]
struct SparkdCli {
    #[command(flatten)]
    args: SparkWorkerArgs,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = SparkdCli::parse();
    run_spark_worker(&cli.args)
}
