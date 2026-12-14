#![allow(dead_code)]

pub use cuteafd_daemon_shared::shared;

#[cfg(not(test))]
pub mod cli {
    pub use cuteafd_daemon_shared::shared::cli::*;
}

#[cfg(test)]
pub mod cli {
    pub use cuteafd_daemon_shared::shared::cli::*;
    use clap::{Parser, Subcommand};

    #[derive(Debug, Parser)]
    #[command(name = "cuteafd")]
    pub struct Cli {
        #[command(flatten)]
        pub global: GlobalCliArgs,
        #[command(subcommand)]
        pub command: Commands,
    }

    impl std::ops::Deref for Cli {
        type Target = GlobalCliArgs;
        fn deref(&self) -> &Self::Target {
            &self.global
        }
    }

    impl std::ops::DerefMut for Cli {
        fn deref_mut(&mut self) -> &mut Self::Target {
            &mut self.global
        }
    }

    #[derive(Debug, Subcommand)]
    pub enum Commands {
        #[command(name = "serve-ergo")]
        ServeErgo(crate::families::ergo::serve::ServeArgs),
        #[command(name = "ergo-golden")]
        ErgoGolden(crate::families::ergo::golden::GoldenArgs),
        #[command(alias = "expertd-native")]
        Expertd(NativeExpertDaemonArgs),
    }
}

#[cfg(test)]
pub mod commands {
    pub mod bench {
        pub use cuteafd_daemon_shared::shared::bench_seam::{assert_resolved_seam, fixture_prefix};

        pub fn assert_resolved_family_seam<T>(
            family: &'static str,
            later: &[&str],
            seam: impl FnOnce() -> anyhow::Result<T>,
        ) -> anyhow::Result<T> {
            cuteafd_daemon_shared::shared::bench_seam::assert_resolved_args_seam::<crate::families::ergo::serve::ServeArgs, T>(family, later, seam)
        }
    }

    pub mod family {
        pub use cuteafd_daemon_shared::shared::bench_seam::FAMILIES;
    }
}

#[cfg(test)]
pub use cuteafd_daemon_shared::test_support;

pub mod families {
    pub mod ergo;
}
