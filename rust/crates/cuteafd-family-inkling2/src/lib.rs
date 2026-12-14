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
        ServeInkling2(crate::families::inkling2::serve::ServeArgs),
        Inkling2Golden(crate::families::inkling2::golden::GoldenArgs),
        ServeInkling2Mini(crate::families::inkling2_mini::serve::ServeArgs),
        Inkling2MiniGolden(crate::families::inkling2_mini::golden::GoldenArgs),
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
            match family {
                "inkling2" | "serve-inkling2" => cuteafd_daemon_shared::shared::bench_seam::assert_resolved_args_seam::<
                    crate::families::inkling2::serve::ServeArgs, T>(family, later, seam),
                _ => cuteafd_daemon_shared::shared::bench_seam::assert_resolved_args_seam::<
                    crate::families::inkling2_mini::serve::ServeArgs, T>(family, later, seam),
            }
        }
    }

    pub mod family {
        pub use cuteafd_daemon_shared::shared::bench_seam::FAMILIES;
    }
}

#[cfg(test)]
pub use cuteafd_daemon_shared::test_support;

pub mod families {
    pub mod inkling2;
    pub mod inkling2_mini;
}
