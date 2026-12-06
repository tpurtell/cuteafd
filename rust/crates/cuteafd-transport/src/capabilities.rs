use anyhow::{bail, Result};
use cuteafd_core::TransportCapabilities;
use std::path::Path;

use crate::protocol_v2::EXPERT_PROTOCOL_V2_FRAME_PROTOCOL;

use crate::DEFAULT_MAX_FRAME_BYTES;

pub const VERBS_HOST_PREFLIGHT_ONLY_PROTOCOL: &str = "cuteafd-verbs-host-preflight-only-v1";
pub const VERBS_HOST_APP_TRANSPORT_STATUS: &str =
    "implemented-protocol-v2-rc-qp-send-recv-registered-host-buffers";
pub const VERBS_HOST_APP_TRANSPORT_BLOCKER: &str =
    "verbs-host app transport is implemented; run app-server/app-client on RDMA-exposed Spark hosts";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbsHostPreflight {
    pub infiniband_path: String,
    pub frame_protocol: String,
    pub requires_pinned_host_memory: bool,
}

pub fn inproc_capabilities() -> TransportCapabilities {
    TransportCapabilities {
        name: "inproc".to_owned(),
        supports_rdma: false,
        supports_gpu_buffers: false,
        supports_host_registered_buffers: false,
        app_transport_implemented: true,
        app_transport_status: "implemented".to_owned(),
        requires_pinned_host_memory: false,
        max_message_size: DEFAULT_MAX_FRAME_BYTES,
        preferred_alignment: 64,
        measured_rtt_by_size: Vec::new(),
        measured_prefill_payload_bandwidth: Vec::new(),
    }
}

pub fn tcp_capabilities() -> TransportCapabilities {
    TransportCapabilities {
        name: "tcp".to_owned(),
        supports_rdma: false,
        supports_gpu_buffers: false,
        supports_host_registered_buffers: false,
        app_transport_implemented: true,
        app_transport_status: "implemented-debug-json-and-protocol-v2".to_owned(),
        requires_pinned_host_memory: false,
        max_message_size: DEFAULT_MAX_FRAME_BYTES,
        preferred_alignment: 64,
        measured_rtt_by_size: Vec::new(),
        measured_prefill_payload_bandwidth: Vec::new(),
    }
}

pub fn verbs_host_capabilities() -> TransportCapabilities {
    TransportCapabilities {
        name: "verbs-host".to_owned(),
        supports_rdma: true,
        supports_gpu_buffers: false,
        supports_host_registered_buffers: true,
        app_transport_implemented: true,
        app_transport_status: VERBS_HOST_APP_TRANSPORT_STATUS.to_owned(),
        requires_pinned_host_memory: true,
        max_message_size: DEFAULT_MAX_FRAME_BYTES,
        preferred_alignment: 4096,
        measured_rtt_by_size: Vec::new(),
        measured_prefill_payload_bandwidth: Vec::new(),
    }
}

fn verbs_host_preflight_for(
    infiniband_path: &Path,
    fixture_device: Option<&str>,
) -> Result<VerbsHostPreflight> {
    if let Some(device) = fixture_device {
        return Ok(VerbsHostPreflight {
            infiniband_path: format!("fixture:{device}"),
            frame_protocol: EXPERT_PROTOCOL_V2_FRAME_PROTOCOL.to_owned(),
            requires_pinned_host_memory: true,
        });
    }
    if !infiniband_path.is_dir() {
        bail!(
            "verbs-host transport requires RDMA host device directory {}; run on a Spark or native Linux host with RDMA exposed",
            infiniband_path.display()
        );
    }
    Ok(VerbsHostPreflight {
        infiniband_path: infiniband_path.display().to_string(),
        frame_protocol: EXPERT_PROTOCOL_V2_FRAME_PROTOCOL.to_owned(),
        requires_pinned_host_memory: true,
    })
}

pub fn verbs_host_available() -> bool {
    crate::fabric::loopback_fixture_device().is_some() || Path::new("/dev/infiniband").is_dir()
}

pub fn verbs_host_preflight() -> Result<VerbsHostPreflight> {
    verbs_host_preflight_for(
        Path::new("/dev/infiniband"),
        crate::fabric::loopback_fixture_device(),
    )
}

pub fn verbs_host_app_transport_blocker() -> &'static str {
    VERBS_HOST_APP_TRANSPORT_BLOCKER
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verbs_host_preflight_accepts_loopback_fixture_without_dev_infiniband() {
        let missing = Path::new("/nonexistent/cuteafd-test-no-infiniband");
        assert!(!missing.is_dir());

        let err = verbs_host_preflight_for(missing, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("/nonexistent/cuteafd-test-no-infiniband"));

        let fixture = verbs_host_preflight_for(missing, Some("fixture_rdma0")).unwrap();
        assert_eq!(fixture.infiniband_path, "fixture:fixture_rdma0");
        assert_eq!(fixture.frame_protocol, EXPERT_PROTOCOL_V2_FRAME_PROTOCOL);
        assert!(fixture.requires_pinned_host_memory);

        let existing = tempfile::tempdir().unwrap();
        let fixture_precedence =
            verbs_host_preflight_for(existing.path(), Some("fixture_rdma0")).unwrap();
        assert_eq!(fixture_precedence.infiniband_path, "fixture:fixture_rdma0");

        let host = verbs_host_preflight_for(existing.path(), None).unwrap();
        assert_eq!(host.infiniband_path, existing.path().display().to_string());
    }
}
