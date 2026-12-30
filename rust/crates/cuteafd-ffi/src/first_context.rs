//! Bounded retry for a worker's first CUDA context. On GB10 it sometimes fails with out of memory
//! although memory is available. The cause is not known, so each failure logs the memory state.
use crate::{NativeStatusError, CUTEAFD_STATUS_ALLOCATION_FAILED};
use std::time::Duration;

const TRIES: u32 = 5;
const PAUSE: Duration = Duration::from_secs(5);

pub(crate) fn bind(
    mut set_device: impl FnMut() -> Result<(), NativeStatusError>,
    mut log: impl FnMut(&str),
    mut pause: impl FnMut(Duration),
) -> Result<(), NativeStatusError> {
    let mut attempt = 1;
    loop {
        let mut error = match set_device() {
            Err(error) if error.status == CUTEAFD_STATUS_ALLOCATION_FAILED => error,
            result => return result,
        };
        let read = |path| std::fs::read_to_string(path).unwrap_or_default();
        let memory = memory(&read("/proc/meminfo"), &read("/proc/buddyinfo"));
        log(&format!("first CUDA context, try {attempt} of {TRIES}: {}; {memory}", error.detail));
        if attempt == TRIES {
            error.detail = format!("{} ({TRIES} tries; {memory})", error.detail);
            return Err(error);
        }
        attempt += 1;
        pause(PAUSE);
    }
}

fn memory(meminfo: &str, buddyinfo: &str) -> String {
    let lines = meminfo.lines().filter(|line| line.starts_with("MemFree:") || line.starts_with("MemAvailable:"))
        .chain(buddyinfo.lines().filter(|line| line.contains(" Normal ")));
    lines.map(|line| line.split_whitespace().collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const INTERNAL: i32 = crate::CUTEAFD_STATUS_INTERNAL_ERROR;
    const NO_MEMORY: i32 = CUTEAFD_STATUS_ALLOCATION_FAILED;

    /// Answers call N with `statuses[N]`, then 0. Returns the result, the calls, the log and the pauses.
    fn run(statuses: &[i32]) -> (Result<(), NativeStatusError>, usize, Vec<String>, Vec<Duration>) {
        let (mut calls, mut log, mut pauses) = (0, Vec::new(), Vec::new());
        let result = bind(|| {
            calls += 1;
            match statuses.get(calls - 1).copied().unwrap_or(0) {
                0 => Ok(()),
                status => Err(NativeStatusError { context: "set device".into(), status, detail: format!("status {status}") }),
            }
        }, |line| log.push(line.into()), |pause| pauses.push(pause));
        (result, calls, log, pauses)
    }

    #[test]
    fn third_try_succeeds() {
        let (result, calls, log, pauses) = run(&[NO_MEMORY, NO_MEMORY]);
        assert_eq!((result, calls, log.len()), (Ok(()), 3, 2));
        assert_eq!(pauses, [PAUSE; 2]);
        assert!(log[0].starts_with("first CUDA context, try 1 of 5: status 4; "), "{log:?}");
        assert!(log[1].starts_with("first CUDA context, try 2 of 5: status 4; "), "{log:?}");
    }

    #[test]
    fn gives_up_with_the_original_error_and_the_memory_values() {
        let (result, calls, log, pauses) = run(&[NO_MEMORY; 9]);
        let error = result.unwrap_err();
        assert_eq!((calls, log.len(), pauses.len()), (5, 5, 4));
        assert!(pauses.iter().sum::<Duration>() < Duration::from_secs(30));
        assert_eq!((error.context.as_str(), error.status), ("set device", NO_MEMORY));
        assert!(error.detail.starts_with("status 4 (5 tries; "), "{error}");
        assert!(crate::is_gpu_memory_refusal(&error.into()));
    }

    #[test]
    fn other_errors_are_final_at_once() {
        for (statuses, tries) in [(&[INTERNAL, NO_MEMORY][..], 1), (&[NO_MEMORY, INTERNAL], 2)] {
            let (result, calls, log, pauses) = run(statuses);
            let error = result.unwrap_err();
            assert_eq!((error.status, error.detail.as_str(), calls), (INTERNAL, "status 6", tries));
            assert_eq!((log.len(), pauses.len()), (tries - 1, tries - 1));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn only_the_first_context_is_retried() -> anyhow::Result<()> {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_bind_after(&library, 1)?;
        fixture.configure_bind_status(&library, NO_MEMORY)?;
        library.cuda_bind_first_context(0)?;
        assert!(crate::is_gpu_memory_refusal(&library.cuda_set_device(0).unwrap_err()));
        assert_eq!(fixture.bind_calls(&library)?, 2);
        Ok(())
    }

    #[test]
    fn memory_values_are_free_available_and_every_normal_zone() {
        let meminfo = "MemTotal:       127533356 kB\nMemFree:          800028 kB\nMemAvailable:   120010508 kB\nCached: 1 kB\n";
        let buddyinfo = "Node 0, zone      DMA     21     31\nNode 0, zone   Normal   9855   6746      0\n";
        assert_eq!(memory(meminfo, buddyinfo),
            "MemFree: 800028 kB; MemAvailable: 120010508 kB; Node 0, zone Normal 9855 6746 0");
    }
}
