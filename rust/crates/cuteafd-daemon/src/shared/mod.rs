//! Re-exports `cuteafd-daemon-shared::shared` under `crate::shared`, and hosts
//! the small set of cross-layer tests that span both `shared` and concrete
//! families or `Cli` under their exact original module paths.
pub(crate) use cuteafd_daemon_shared::shared::*;

#[cfg(test)]
pub(crate) mod api {
    pub(crate) use cuteafd_daemon_shared::shared::api::*;
    mod tests;
}

#[cfg(test)]
pub(crate) mod draft {
    pub(crate) use cuteafd_daemon_shared::shared::draft::*;
    pub(crate) mod length {
        pub(crate) use cuteafd_daemon_shared::shared::draft::length::*;
        mod tests;
    }
}

#[cfg(test)]
pub(crate) mod experts {
    pub(crate) use cuteafd_daemon_shared::shared::experts::*;
    pub(crate) mod fp8 {
        pub(crate) use cuteafd_daemon_shared::shared::experts::fp8::*;
        mod tests;
    }
    pub(crate) mod rtx {
        pub(crate) use cuteafd_daemon_shared::shared::experts::rtx::*;
        mod local_physical_tests;
        pub(crate) mod dense {
            pub(crate) use cuteafd_daemon_shared::shared::experts::rtx::dense::*;
            mod tests;
        }
        pub(crate) mod push {
            pub(crate) use cuteafd_daemon_shared::shared::experts::rtx::push::*;
            mod tests;
        }
    }
}

#[cfg(test)]
pub(crate) mod prefix {
    pub(crate) use cuteafd_daemon_shared::shared::prefix::*;
    mod tests;
    pub(crate) mod remote_copy {
        pub(crate) use cuteafd_daemon_shared::shared::prefix::remote_copy::*;
        mod tests;
    }
}

#[cfg(test)]
pub(crate) mod probe {
    pub(crate) use cuteafd_daemon_shared::shared::probe::*;
    mod tests;
}

#[cfg(test)]
pub(crate) mod spark_topology {
    pub(crate) use cuteafd_daemon_shared::shared::spark_topology::*;
    mod tests;
}

#[cfg(test)]
pub(crate) mod speculation {
    pub(crate) use cuteafd_daemon_shared::shared::speculation::*;
    pub(crate) mod dflash {
        pub(crate) use cuteafd_daemon_shared::shared::speculation::dflash::*;
        mod physical_tests;
        mod ling33_tests;
    }
    mod recurrent_oracle;
}
