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
        ServeKimi(crate::families::kimi_k3::serve::ServeArgs),
        KimiGolden(crate::families::kimi_k3::golden::GoldenArgs),
    }
    pub fn resolve_tp2_dflash(command: &mut Commands, matches: &clap::ArgMatches) -> anyhow::Result<()> {
        let explicit = matches.subcommand().is_some_and(|(_, sub)|
            sub.try_contains_id("tp2_dflash").is_ok_and(|present| present)
                && sub.value_source("tp2_dflash") == Some(clap::parser::ValueSource::CommandLine));
        if let Commands::ServeKimi(args) = command {
            if let Some(snapshot) = &args.draft {
                if !crate::shared::speculation::block_dspark::is_dspark(snapshot)? {
                    args.tp2_dflash = cuteafd_loader::families::kimi_k3::draft::resolve_context_split(snapshot,
                        explicit.then_some(args.tp2_dflash), args.split_device.is_some())?;
                    return Ok(());
                }
            }
            if !explicit {
                args.tp2_dflash = tp2_dflash_default("kimi_k3", args.split_device.is_some(), args.draft.is_some());
            }
        }
        Ok(())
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
            cuteafd_daemon_shared::shared::bench_seam::assert_resolved_args_seam::<crate::families::kimi_k3::serve::ServeArgs, T>(family, later, seam)
        }
    }

    pub mod family {
        pub use cuteafd_daemon_shared::shared::bench_seam::FAMILIES;
    }
}

#[cfg(test)]
pub use cuteafd_daemon_shared::test_support;

pub mod families {
    pub mod kimi_k3;
}
