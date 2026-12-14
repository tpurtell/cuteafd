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
        ServeHy4(crate::families::hy4::serve::ServeArgs),
        Hy4Golden(crate::families::hy4::golden::GoldenArgs),
        ServeHy4f(crate::families::hy4_flash::serve::ServeArgs),
        Hy4fGolden(crate::families::hy4_flash::golden::GoldenArgs),
    }
    pub fn resolve_tp2_dflash(command: &mut Commands, matches: &clap::ArgMatches) -> anyhow::Result<()> {
        let explicit = matches.subcommand().is_some_and(|(_, sub)|
            sub.try_contains_id("tp2_dflash").is_ok_and(|present| present)
                && sub.value_source("tp2_dflash") == Some(clap::parser::ValueSource::CommandLine));
        match command {
            Commands::ServeHy4f(args) => {
                args.tp2_dflash_explicit = explicit;
                if !explicit {
                    args.tp2_dflash = tp2_dflash_default("hy4_flash", args.split_device.is_some(), args.dfly2 == Some(true));
                }
            }
            Commands::ServeHy4(args) => {
                args.tp2_dflash_explicit = explicit;
                if !explicit {
                    args.tp2_dflash = tp2_dflash_default("hy4", args.split_device.is_some(), args.dfly2 == Some(true));
                }
            }
            Commands::Hy4fGolden(args) => {
                if !explicit {
                    args.tp2_dflash = tp2_dflash_default("hy4_flash", args.split_device.is_some(), args.resume_dfly2);
                }
            }
            Commands::Hy4Golden(args) => {
                if !explicit {
                    args.tp2_dflash = tp2_dflash_default("hy4", args.split_device.is_some(), args.resume_dfly2);
                }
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
            match family {
                "hy4" | "serve-hy4" => cuteafd_daemon_shared::shared::bench_seam::assert_resolved_args_seam::<
                    crate::families::hy4::serve::ServeArgs, T>(family, later, seam),
                _ => cuteafd_daemon_shared::shared::bench_seam::assert_resolved_args_seam::<
                    crate::families::hy4_flash::serve::ServeArgs, T>(family, later, seam),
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
    pub mod hy4_common;
    pub mod hy4;
    pub mod hy4_flash;
}
