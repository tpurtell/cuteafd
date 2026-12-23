//! Opt-in, single-level diagnostic using the same distinct-v2 requests as
//! the concurrency panel. Each stream owns its probe, so arrival order cannot
//! reassign a token hash to a different prompt.
use super::{common, distinct_texts, nonce, plain, table, ServerInfo, DISTINCT_PROMPTS_C64};
use crate::client::Client;
use crate::text::{outputs_sha256, prompt_sha256};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::probe::prompt_token_hash;
use serde_json::{json, Value};
use std::collections::HashSet;

const WIDTH: usize = 64;
const TOKENS: u64 = 192;

#[derive(Default)]
struct Seen {
    hashes: HashSet<u64>,
    requests: HashSet<String>,
}

fn capture(
    client: &Client,
    info: &ServerInfo,
    wave: usize,
    seen: &mut Seen,
) -> Result<(Vec<common::Timed>, Vec<Value>)> {
    let texts = distinct_texts(WIDTH, wave, |_| nonce());
    let bodies = texts
        .iter()
        .map(|text| plain(client, text, TOKENS))
        .collect();
    let results = common::spawn_wave(client, bodies, Client::chat_with_receipt);
    let mut rows = Vec::with_capacity(WIDTH);
    let mut completed = Vec::with_capacity(WIDTH);
    let mut drafted = false;
    for (stream, (result, text)) in results.into_iter().zip(texts).enumerate() {
        let request = result.with_context(|| format!("stream {stream}"))?;
        let chat = &request.chat;
        let timing = &chat.timing;
        let probe = chat.probe.as_ref().context("missing C64 probe")?;
        ensure!(
            probe.engine.as_ref().is_some_and(|e| !e.is_empty())
                && probe.error.is_none()
                && !probe.cold
                && !probe.no_speculation
                && !probe.prompt_ids.is_empty()
                && probe.prompt_ids.len() as u64 == timing.prompt_tokens,
            "stream {stream} missing or inconsistent admission"
        );
        ensure!(
            matches!(timing.finish_reason.as_deref(), Some("stop" | "length"))
                && (1..=TOKENS).contains(&timing.completion_tokens),
            "stream {stream} incomplete"
        );
        let hash = prompt_token_hash(&probe.prompt_ids);
        ensure!(
            seen.hashes.insert(hash),
            "stream {stream} duplicated an admitted prompt"
        );
        let spec = timing
            .speculation
            .as_ref()
            .context("missing C64 request speculation")?;
        let id = spec["request_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .context("missing request ID")?;
        ensure!(seen.requests.insert(id.to_owned()), "duplicate request ID");
        ensure!(
            spec["accepted"]
                .as_u64()
                .context("missing accepted count")?
                <= spec["proposed"]
                    .as_u64()
                    .context("missing proposed count")?
                && spec["cycles"].is_u64(),
            "inconsistent request speculation"
        );
        drafted |= spec["proposed"].as_u64().is_some_and(|n| n > 0)
            && spec["cycles"].as_u64().is_some_and(|n| n > 0);
        rows.push(json!({
            "stream":stream, "sent_s":request.sent, "status":200, "engine":probe.engine,
            "prompt_sha256":prompt_sha256(&text), "prompt_token_hash":format!("{hash:016x}"),
            "output_sha256":outputs_sha256(&[(&chat.content, &chat.reasoning)]),
            "prompt_tokens":timing.prompt_tokens, "completion_tokens":timing.completion_tokens,
            "cached_tokens":probe.cached_tokens, "ttft_s":timing.ttft_s,
            "decode_s":timing.decode_s, "total_s":timing.total_s,
            "finish_reason":timing.finish_reason, "speculation":spec,
        }));
        completed.push(request);
    }
    ensure!(rows.len() == WIDTH, "incomplete C64 wave");
    if !drafted {
        // Sum validated receipts only on failure. Draft evidence still requires
        // proposals and cycles on the same request.
        let total = |key: &str| {
            rows.iter()
                .map(|row| u128::from(row["speculation"][key].as_u64().unwrap()))
                .sum::<u128>()
        };
        anyhow::bail!(
            "no speculative drafts across the C64 wave (completed={}, completion_tokens={}, \
             proposed={}, accepted={}, cycles={}, admitted_slots={}, decode_rows={})",
            completed.len(),
            completed
                .iter()
                .map(|r| r.chat.timing.completion_tokens)
                .sum::<u64>(),
            total("proposed"),
            total("accepted"),
            total("cycles"),
            common::concurrency(info),
            common::setting(info, &["decode-rows"]).unwrap_or("unknown"),
        );
    }
    Ok((completed, rows))
}

fn boundary(client: &Client) -> Result<(common::PhaseCounters, u64)> {
    let stats = client.stats()?;
    let rejects = stats["http_queue_rejects"]
        .as_u64()
        .context("missing HTTP queue counters")?;
    Ok((common::phase_counters_from(&stats), rejects))
}

pub(super) fn run(client: &Client, info: &ServerInfo) -> Result<Value> {
    ensure!(
        common::concurrency(info) == WIDTH,
        "C64 receipts require 64 admitted slots"
    );
    ensure!(
        info.configuration
            .speculator
            .as_deref()
            .is_some_and(|s| !s.is_empty() && s != "off"),
        "C64 receipts require speculation"
    );
    let mut seen = Seen::default();
    let (ready, rejects) = boundary(client)?;
    let (_, warmup) = capture(client, info, 1, &mut seen).context("C64 warm-up")?;
    let (before, warmed) = boundary(client)?;
    ensure!(
        rejects == warmed,
        "HTTP queue rejected requests during C64 warm-up"
    );
    let mark = client.fabric_mark();
    let (requests, timed) = capture(client, info, 0, &mut seen).context("C64 timed")?;
    let fabric = client.fabric_since(mark, "concurrency/0", true);
    let (after, finished) = boundary(client)?;
    ensure!(
        finished == warmed,
        "HTTP queue rejected requests during C64 measurement"
    );
    let graph = common::graph_interval(before.graph.as_ref(), after.graph.as_ref());
    let warm_graph = common::graph_interval(ready.graph.as_ref(), before.graph.as_ref());
    let rate = common::aggregate(&requests);
    let per = common::median(
        &mut requests
            .iter()
            .map(|r| r.chat.timing.decode_tok_s())
            .collect::<Vec<_>>(),
    );
    let ttft = common::median(
        &mut requests
            .iter()
            .map(|r| r.chat.timing.ttft_s)
            .collect::<Vec<_>>(),
    );
    let tokens: u64 = requests
        .iter()
        .map(|r| r.chat.timing.completion_tokens)
        .sum();
    let point = json!({"c":WIDTH, "aggregate_tok_s":rate, "per_request_tok_s":per,
        "ttft_s":ttft, "errors":0, "tokens":tokens, "prompts":DISTINCT_PROMPTS_C64,
        "mapped_tables":common::mapped_interval(&before.mapped_tables, &after.mapped_tables),
        "fabric":fabric, "graph":graph, "warmup_graph":warm_graph,
        "receipts":{"warmup":warmup,"timed":timed,"http_queue_rejects":[rejects,warmed,finished]}});
    Ok(json!({"points":[point], "table":table(
        &["concurrency", "aggregate tok/s", "per request tok/s", "TTFT ms", "errors"],
        vec![vec![json!("C64 diagnostic"),json!(rate),json!(per),json!(ttft*1e3),json!(0)]])}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_api::openai::probe;
    use std::io::{BufRead, BufReader, Read, Write};

    #[derive(Clone, Copy)]
    enum Fault {
        Truncated,
        RejectWarm,
        RejectTimed,
        NoDrafts,
        NoTimedDrafts,
    }

    // Exercise real distinct-v2 prompts and the streaming client. The loopback
    // transport uses the posted UTF-8 bytes as IDs, without model inference.
    fn transport(
        count: usize,
        fault: Option<Fault>,
    ) -> (
        Client,
        std::thread::JoinHandle<std::collections::HashMap<String, String>>,
    ) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let mut client = Client::new(&base, None, Default::default()).with_local_probes();
        client.model = "loopback".into();
        let worker = std::thread::spawn(move || {
            let mut sent = std::collections::HashMap::new();
            for turn in 0..count {
                let (mut socket, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(socket.try_clone().unwrap());
                let (mut id, mut length) = (String::new(), 0usize);
                let mut request = String::new();
                reader.read_line(&mut request).unwrap();
                for line in reader.by_ref().lines() {
                    let line = line.unwrap();
                    if line.is_empty() {
                        break;
                    }
                    let (key, value) = line.split_once(':').unwrap();
                    if key.eq_ignore_ascii_case(probe::HEADER) {
                        id = value.trim().into();
                    }
                    if key.eq_ignore_ascii_case("content-length") {
                        length = value.trim().parse().unwrap();
                    }
                }
                if request.starts_with("GET /v1/stats ") {
                    let rejected = match fault {
                        Some(Fault::RejectWarm) => turn > 0,
                        Some(Fault::RejectTimed) => turn > WIDTH + 1,
                        _ => false,
                    };
                    let stats = json!({"http_queue_rejects": u64::from(rejected),
                                       "graph_captures": u64::from(turn > 0)});
                    write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{stats}").unwrap();
                    continue;
                }
                assert!(request.starts_with("POST /v1/chat/completions "));
                let mut bytes = vec![0; length];
                reader.read_exact(&mut bytes).unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(body["stream"], true);
                assert_eq!(body["max_tokens"], TOKENS);
                let prompt = body["messages"][0]["content"].as_str().unwrap();
                let ids: Vec<u32> = prompt.bytes().map(u32::from).collect();
                let probe = probe::registry().claim(&id).unwrap();
                probe.admitted("loopback", &ids, 0);
                sent.insert(
                    prompt_sha256(prompt),
                    format!("{:016x}", prompt_token_hash(&ids)),
                );
                let drafts = u64::from(match fault {
                    Some(Fault::NoDrafts) => false,
                    Some(Fault::NoTimedDrafts) => turn <= WIDTH,
                    _ => true,
                });
                let event = json!({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens":ids.len(),"completion_tokens":2,
                        "speculation":{"request_id":id,"proposed":drafts,"accepted":drafts,"cycles":1}}});
                let end = if !matches!(fault, Some(Fault::Truncated)) {
                    "data: [DONE]\n\n"
                } else {
                    ""
                };
                write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {event}\n\n{end}").unwrap();
            }
            sent
        });
        (client, worker)
    }

    fn server(width: usize, speculator: &str) -> ServerInfo {
        let mut info = ServerInfo::default();
        info.configuration.speculator = Some(speculator.into());
        info.configuration.settings.push(crate::report::Setting {
            name: "concurrency".into(),
            value: Some(width.to_string()),
            ..Default::default()
        });
        info
    }

    #[test]
    fn refuses_wrong_capacity_or_disabled_speculation_before_requests() {
        let (client, worker) = transport(0, None);
        worker.join().unwrap();
        for width in [32, 128] {
            let error = run(&client, &server(width, "mtp")).unwrap_err();
            assert!(error.to_string().contains("64 admitted slots"), "{error}");
        }
        let error = run(&client, &server(WIDTH, "off")).unwrap_err();
        assert!(error.to_string().contains("require speculation"), "{error}");
    }

    #[test]
    fn refuses_queue_rejections() {
        for (fault, count, reason) in [
            (
                Fault::RejectWarm,
                WIDTH + 2,
                "rejected requests during C64 warm-up",
            ),
            (
                Fault::RejectTimed,
                2 * WIDTH + 3,
                "rejected requests during C64 measurement",
            ),
        ] {
            let (client, worker) = transport(count, Some(fault));
            let error = run(&client, &server(WIDTH, "mtp")).unwrap_err();
            assert!(format!("{error:#}").contains(reason), "{error:#}");
            worker.join().unwrap();
        }
    }

    #[test]
    fn reports_observed_counts_and_capacity_for_the_failed_wave() {
        for (fault, count, phase, rows) in [
            (Fault::NoDrafts, WIDTH + 1, "warm-up", Some("64")),
            (Fault::NoTimedDrafts, 2 * WIDTH + 2, "timed", None),
        ] {
            let mut info = server(WIDTH, "mtp");
            if let Some(value) = rows {
                info.configuration.settings.push(crate::report::Setting {
                    name: "decode-rows".into(),
                    value: Some(value.into()),
                    ..Default::default()
                });
            }
            let (client, worker) = transport(count, Some(fault));
            let error = run(&client, &info).unwrap_err();
            assert_eq!(
                format!("{error:#}"),
                format!(
                    "C64 {phase}: no speculative drafts across the C64 wave (completed=64, \
                     completion_tokens=128, proposed=0, accepted=0, cycles=64, admitted_slots=64, decode_rows={})",
                    rows.unwrap_or("unknown")
                )
            );
            worker.join().unwrap();
        }
    }

    #[test]
    fn captures_real_closed_waves_and_excludes_warmup() {
        let (client, worker) = transport(2 * WIDTH + 3, None);
        let report = run(&client, &server(WIDTH, "mtp")).unwrap();
        let mut sent = worker.join().unwrap();
        let point = &report["points"][0];
        assert_eq!(point["tokens"], 2 * WIDTH);
        assert_eq!(point["warmup_graph"]["captures"], 1);
        assert_eq!(point["graph"]["captures"], 0);
        for phase in ["warmup", "timed"] {
            let rows = point["receipts"][phase].as_array().unwrap();
            assert_eq!(rows.len(), WIDTH);
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(row["stream"], i);
                assert_eq!(
                    row["prompt_token_hash"],
                    sent.remove(row["prompt_sha256"].as_str().unwrap()).unwrap()
                );
            }
        }
        assert!(sent.is_empty());
    }

    #[test]
    fn refuses_truncated_stream_with_usage() {
        let (client, worker) = transport(1, Some(Fault::Truncated));
        let body = plain(&client, &distinct_texts(WIDTH, 0, |_| nonce())[0], TOKENS);
        let error = client.chat_with_receipt(body).err().unwrap();
        assert!(error.to_string().contains("before DONE"), "{error}");
        worker.join().unwrap();
    }
}
