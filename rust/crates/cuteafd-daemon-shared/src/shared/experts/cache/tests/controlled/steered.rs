//! The admin routes of online paging on the real router, over drivers whose boundaries the test runs.
use super::*;
use crate::shared::{
    api::ApiArgs,
    experts::cache::{control::View, steering::{Paging, Steering}},
};
use axum::{
    body::Body,
    http::{header, Method, Request, StatusCode},
    Router,
};
use cuteafd_api::openai::{router_for_model, ConsoleHub, ModelProfile};
use serde_json::{json, Value};
use std::{path::Path, sync::{mpsc, OnceLock}};
use tower::ServiceExt;

const SNAPSHOT: &str = "/hub/models--org--model/snapshots/4bc2b405";
const ROOT: &str = "/console/expert-paging";
const LONG: Duration = Duration::from_secs(60);

fn changes() -> [(Method, &'static str, Value); 4] {
    [(Method::PUT, "/mode", json!({"mode": "locked"})), (Method::POST, "/goal", json!({"goal": "current_use", "then": "run"})),
        (Method::DELETE, "/goal", Value::Null), (Method::POST, "/use/save", Value::Null)]
}

/// A server as an admin and others see it.
struct Site {
    app: Router,
    cookie: String,
    runtime: tokio::runtime::Runtime,
    /// The server looks at its secret again and again.
    _secrets: tempfile::TempDir,
}

impl Site {
    fn of(rig: &Rig<'_>) -> Self { Self::steered(Some(rig.driver.steering()), SNAPSHOT, LONG) }

    fn steered(steering: Option<Steering>, snapshot: &str, wait: Duration) -> Self {
        let served: &'static OnceLock<Steering> = Box::leak(Box::default());
        if let Some(steering) = steering { assert!(served.set(steering).is_ok()); }
        let mut profile = ModelProfile::default();
        profile.expert_paging = Some(Arc::new(Paging::with(Path::new(snapshot), served, wait)));
        Self::with(profile)
    }

    fn with(profile: ModelProfile) -> Self {
        let secrets = tempfile::tempdir().unwrap();
        let [secret, key] = [("secret", "c".repeat(64)), ("key", "op-key".into())].map(|(name, text)| {
            std::fs::write(secrets.path().join(name), text).unwrap();
            Some(secrets.path().join(name))
        });
        let policy = ApiArgs { console_secret_file: secret, api_key_file: key, usage: Some("off".into()), ..Default::default() }.load().unwrap();
        let (hub, queue) = (ConsoleHub::disabled(), tokio::sync::mpsc::channel(1).0);
        let router = router_for_model(queue, Default::default(), Default::default(), Duration::from_secs(1), hub.clone(), profile);
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().unwrap();
        let mut site = Self { app: policy.app(router, hub), cookie: String::new(), runtime, _secrets: secrets };
        let unlock = Request::get(format!("/console/unlock?token={}", "c".repeat(64))).body(Body::empty()).unwrap();
        let unlocked = site.runtime.block_on(site.app.clone().oneshot(unlock)).unwrap();
        site.cookie = unlocked.headers()[header::SET_COOKIE].to_str().unwrap().split(';').next().unwrap().to_owned();
        site
    }

    /// With these headers, and no boundary of the engine. The body of an answer that has none is `null`.
    fn send(&self, method: Method, path: &str, body: &Value, headers: &[(&str, &str)]) -> (StatusCode, Value) {
        let mut request = Request::builder().method(method).uri(format!("{ROOT}{path}")).header("host", "box:8000").header("content-type", "application/json");
        for (name, value) in headers { request = request.header(*name, *value); }
        let asked = Instant::now();
        self.runtime.block_on(async {
            let response = self.app.clone().oneshot(request.body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert!(asked.elapsed() < LONG / 2, "{path}: nobody answered");
            assert_eq!(response.headers().get("cache-control").map(|value| value.to_str().unwrap()), (response.status() != StatusCode::UNAUTHORIZED).then_some("no-store"));
            (response.status(), serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap_or_default())
        })
    }

    /// From the admin's own page.
    fn ask(&self, method: Method, path: &str, body: Value) -> (StatusCode, Value) {
        self.send(method, path, &body, &[("cookie", &self.cookie), ("origin", "http://box:8000")])
    }

    fn state(&self) -> Value {
        let (status, state) = self.ask(Method::GET, "", Value::Null);
        assert_eq!(status, StatusCode::OK);
        state
    }

    /// The same while the server goes from one prefill to the next, which orders nothing.
    fn during(&self, rig: &mut Rig<'_>, method: Method, path: &str, body: Value) -> Result<(StatusCode, Value)> {
        std::thread::scope(|scope| {
            let answer = scope.spawn(|| self.ask(method, path, body));
            while !answer.is_finished() {
                rig.at(Boundary::Land)?;
                std::thread::sleep(Duration::from_micros(200));
            }
            Ok(answer.join().unwrap())
        })
    }

    fn map(&self, rig: &mut Rig<'_>) -> Result<Value> {
        let (status, map) = self.during(rig, Method::GET, "/map", Value::Null)?;
        assert_eq!(status, StatusCode::OK, "{map}");
        Ok(map)
    }

    fn moves(&self, rig: &mut Rig<'_>, goal: Value) -> Result<u64> {
        let (status, answer) = self.during(rig, Method::POST, "/goal", json!({"goal": goal, "then": "hold", "dry_run": true}))?;
        assert_eq!((status, answer.as_object().unwrap().len()), (StatusCode::OK, 1), "{answer}");
        Ok(answer["moves"].as_u64().unwrap())
    }

    /// Sets a goal and, without a request, reaches it.
    fn reach(&self, rig: &mut Rig<'_>, goal: Value, then: &str) -> Result<()> {
        let (status, state) = self.during(rig, Method::POST, "/goal", json!({"goal": goal, "then": then}))?;
        assert_eq!((status, state["requested_mode"].as_str()), (StatusCode::OK, Some(then)), "{state}");
        rest(rig)?;
        let state = self.state();
        assert_eq!((&state["pending_request"], &state["goal_remaining_moves"], state["reported_mode"].as_str()), (&json!(false), &json!(0), Some(then)));
        assert_eq!(state["settled_epoch"], state["map_epoch"]);
        Ok(())
    }

    /// Takes the map of `other` after the moves that a dry run tells, one here.
    fn become_like(&self, rig: &mut Rig<'_>, map: &Value, other: &Seen) -> Result<()> {
        let (goal, ordered) = (json!({"map": map}), rig.driver.telemetry().swaps_requested);
        assert_eq!((self.moves(rig, goal.clone())?, rig.driver.telemetry().swaps_requested), (1, ordered), "a dry run changes nothing");
        self.reach(rig, goal.clone(), "locked")?;
        assert_eq!(rig.driver.telemetry().swaps_requested, ordered + 1);
        assert_eq!(self.map(rig)?["map"], *map);
        let have = rig.see()?;
        assert_eq!((have.residents, have.tables[0][0]), (other.residents.clone(), other.tables[0][0]));
        assert_eq!(self.moves(rig, goal)?, 0);
        Ok(())
    }
}

/// The one layer of a map.
fn layer(map: &Value) -> (&Value, &Value) { (&map["map"]["layers"][0]["on_card"], &map["map"]["layers"][0]["decode_on_card"]) }

/// Two servers that went different ways give each other their maps. Each then has the other's, its decode set included, on one card and on two,
/// after exactly the moves that were foretold.
#[test]
fn a_map_read_from_one_server_makes_another_equal() -> Result<()> {
    for (cards_a, cards_b) in [(1, 1), (1, 2), (2, 1)] {
        with_rig(cards_a, true, |a, _| with_rig(cards_b, true, |b, _| {
            a.order(3)?;
            a.transfers_end();
            a.decode(120, 1, 3, true)?;
            let (site_a, site_b) = (Site::of(a), Site::of(b));
            for site in [&site_a, &site_b] { site.ask(Method::PUT, "/mode", json!({"mode": "locked"})); }
            a.idle()?;
            b.idle()?;
            let (map_a, map_b) = (site_a.map(a)?, site_b.map(b)?);
            assert_eq!((layer(&map_a), layer(&map_b)), ((&json!([3]), &json!([])), (&json!([0]), &json!([0]))));
            assert_eq!(map_a["map"]["package"], json!({"id": "org/model", "revision": "4bc2b405", "layers": 1, "experts": 4}));
            let seen = [a.see()?, b.see()?];
            assert_eq!([&map_a["epoch"], &map_b["epoch"]], [seen[0].map.epoch, seen[1].map.epoch].map(Value::from).each_ref());
            site_b.become_like(b, &map_a["map"], &seen[0])?;
            site_a.become_like(a, &map_b["map"], &seen[1])
        }))?;
    }
    Ok(())
}

/// A mode is in force once the state no longer calls it pending. `hold` keeps the experts, `locked` also what is computed, `run` moves again.
#[test]
fn modes_set_over_http_take_effect_at_the_next_boundary() -> Result<()> {
    with_rig(2, true, |rig, _| {
        let site = Site::of(rig);
        let state = site.state();
        assert_eq!((&state["online"], &state["requested_mode"], &state["reported_mode"], &state["settled_epoch"]),
            (&json!(true), &json!("run"), &json!("run"), &Value::Null));
        for (mode, moved) in [("hold", false), ("locked", false), ("run", true)] {
            let (status, state) = site.ask(Method::PUT, "/mode", json!({"mode": mode}));
            assert_eq!((status, &state["requested_mode"], &state["pending_request"]), (StatusCode::OK, &json!(mode), &json!(true)));
            assert_ne!(state["reported_mode"], mode, "no boundary yet");
            let (ordered, sets) = (rig.driver.telemetry().swaps_requested, rig.driver.decode_share());
            rig.decode(250, 1, 0, true)?;
            rig.decode(250, 1, 3, true)?;
            let (state, epoch) = (site.state(), rig.driver.telemetry().current_epoch);
            assert_eq!((&state["reported_mode"], &state["pending_request"]), (&json!(mode), &json!(false)));
            assert_eq!((&state["map_epoch"], state["settled_epoch"].is_null()), (&json!(epoch), moved));
            assert_eq!(rig.driver.telemetry().swaps_requested > ordered, moved, "{mode}");
            // In `run` it is up to the time a transfer takes.
            if !moved { assert_eq!(rig.driver.decode_share() == sets, mode == "locked", "{mode}"); }
        }
        Ok(())
    })
}

/// A goal that is called off orders nothing more, and the mode that was to follow stays.
#[test]
fn a_cancelled_goal_moves_nothing() -> Result<()> {
    with_rig(1, false, |rig, _| {
        let site = Site::of(rig);
        let mut map = site.map(rig)?["map"].clone();
        map["layers"][0]["on_card"] = json!([2]);
        map["layers"][0]["decode_on_card"] = json!([]);
        site.ask(Method::POST, "/goal", json!({"goal": {"map": map}, "then": "locked"}));
        rig.at(Boundary::Land)?;
        let state = site.state();
        assert_eq!((&state["has_goal"], &state["goal_remaining_moves"], &state["reported_mode"]), (&json!(true), &json!(1), &json!("locking")));
        assert_eq!(site.ask(Method::DELETE, "/goal", Value::Null).0, StatusCode::OK);
        rig.idle()?;
        let state = site.state();
        assert_eq!((&state["has_goal"], &state["reported_mode"], &state["settled_epoch"]), (&json!(false), &json!("locked"), &json!(0)));
        assert_eq!((rig.driver.telemetry().swaps_requested, rig.see()?.residents), (0, vec![0]));
        Ok(())
    })
}

/// A server without a request moves by its own use in `run` alone. `hold` and `locked` end that, also while such a move is under way, and
/// with a goal only the goal's moves are made, whatever the use asks for.
#[test]
fn an_idle_server_moves_what_the_api_allows() -> Result<()> {
    with_rig(1, false, |rig, _| {
        let site = Site::of(rig);
        let now = |rig: &mut Rig<'_>| -> Result<(Vec<usize>, u64)> { Ok((rig.see()?.residents, rig.driver.telemetry().swaps_requested)) };
        // Expert 3 is under way, and then expert 2 is used far more.
        rig.held.store(true, Ordering::Release);
        rig.order(3)?;
        rig.decode(600, 1, 2, false)?;
        for mode in ["hold", "locked"] {
            site.ask(Method::PUT, "/mode", json!({"mode": mode}));
            rig.at(Boundary::Idle)?;
            rig.held.store(false, Ordering::Release);
            rest(rig)?;
            assert_eq!((now(rig)?, site.state()["reported_mode"].as_str()), ((vec![3], 1), Some(mode)));
        }
        let mut map = site.map(rig)?["map"].clone();
        for (expert, then, moves) in [(1, "hold", 2), (0, "run", 3)] {
            map["layers"][0]["on_card"] = json!([expert]);
            map["layers"][0]["decode_on_card"] = json!([expert]);
            site.ask(Method::POST, "/goal", json!({"goal": {"map": map}, "then": then}));
            rest(rig)?;
            assert_eq!(now(rig)?, (vec![expert], moves), "the goal's move and no other, then {then}");
        }
        // A goal called off before its move leaves `run`, which makes its own with the next use.
        map["layers"][0]["on_card"] = json!([1]);
        map["layers"][0]["decode_on_card"] = json!([1]);
        site.ask(Method::POST, "/goal", json!({"goal": {"map": map}, "then": "run"}));
        site.ask(Method::DELETE, "/goal", Value::Null);
        rest(rig)?;
        assert_eq!(now(rig)?, (vec![0], 3));
        site.ask(Method::PUT, "/mode", json!({"mode": "hold"}));
        rig.decode(200, 1, 2, false)?;
        site.ask(Method::PUT, "/mode", json!({"mode": "run"}));
        rest(rig)?;
        assert_eq!(now(rig)?, (vec![2], 4), "by its use");
        Ok(())
    })
}

/// The moves of a goal are counted from the map as it will be: an expert under way has to go back.
#[test]
fn a_dry_run_counts_from_the_swaps_under_way() -> Result<()> {
    with_rig(1, false, |rig, _| {
        let site = Site::of(rig);
        let now = site.map(rig)?;
        rig.held.store(true, Ordering::Release);
        rig.order(3)?;
        // A round that holds the map keeps nobody from reading it.
        rig.at(Boundary::Hold)?;
        assert_eq!(site.map(rig)?, now);
        assert_eq!(site.moves(rig, json!({"map": now["map"]}))?, 1);
        rig.driver.end_spec_round()?;
        rig.held.store(false, Ordering::Release);
        site.reach(rig, json!({"map": now["map"]}), "locked")?;
        assert_eq!((rig.driver.telemetry().swaps_requested, rig.see()?.residents), (2, vec![0]));
        Ok(())
    })
}

/// The map has the decode set in force, not one that waits for the end of a lock.
#[test]
fn a_decode_set_that_waits_is_not_in_the_map() -> Result<()> {
    with_rig(1, false, |rig, _| {
        let site = Site::of(rig);
        site.ask(Method::PUT, "/mode", json!({"mode": "locked"}));
        rig.idle()?;
        rig.driver.set_decode_on_card(rig.layer, &[0])?;
        assert_eq!((layer(&site.map(rig)?), site.state()["decode_sets_wait"].clone()), ((&json!([0]), &json!([0])), json!(true)));
        site.ask(Method::PUT, "/mode", json!({"mode": "hold"}));
        rig.idle()?;
        assert_eq!(layer(&site.map(rig)?), (&json!([0]), &json!([])));
        Ok(())
    })
}

/// Every map that isn't one of this server's package with its numbers is refused with the reason, and nothing changes.
#[test]
fn a_map_that_does_not_fit_is_refused_and_changes_nothing() -> Result<()> {
    with_rig(1, true, |rig, _| {
        let site = Site::of(rig);
        let (good, state, seen) = (site.map(rig)?, site.state(), rig.see()?);
        let mut twice = good["map"]["layers"].clone();
        twice.as_array_mut().unwrap().push(good["map"]["layers"][0].clone());
        let other = rig.layer + 1;
        for (at, value, code, reason) in [
            ("/package/id", json!("org/other"), 409, "belongs to org/other"),
            ("/package/revision", json!("0000"), 409, "at revision 0000"),
            ("/package/revision", Value::Null, 409, "at revision (none)"),
            ("/package/layers", json!(2), 409, "2 paged layers"),
            ("/package/experts", json!(5), 409, "of 5 experts"),
            ("/layers/0/on_card_per_pool", json!([2]), 409, "has [2] experts per pool"),
            ("/layers/0/on_card_per_pool", json!([1, 1]), 409, "here it has [1]"),
            ("/layers/0/layer", json!(other), 409, "unknown layer"),
            ("/layers", json!([]), 409, "missing layer"),
            ("/layers", twice, 409, "twice"),
            ("/layers/0/on_card", json!([0, 1]), 409, "expected 1, actual 2"),
            ("/layers/0/on_card", json!([0, 0]), 409, "duplicate expert 0"),
            ("/layers/0/on_card", json!([4]), 409, "expert 4 out of range"),
            ("/layers/0/decode_on_card", json!([1]), 409, "not in resident set"),
            ("/layers/0/on_card", json!("all"), 400, "invalid type"),
        ] {
            let mut map = good["map"].clone();
            *map.pointer_mut(at).unwrap() = value.clone();
            for dry_run in [false, true] {
                let (status, answer) = site.ask(Method::POST, "/goal", json!({"goal": {"map": map}, "then": "locked", "dry_run": dry_run}));
                assert_eq!(status.as_u16(), code, "{at} {value}: {answer}");
                assert!(answer["error"]["message"].as_str().unwrap().contains(reason), "{at} {value}: {answer}");
            }
        }
        for (method, path, body) in [
            (Method::PUT, "/mode", json!({"mode": "off"})), (Method::PUT, "/mode", json!({"mode": "hold", "pace": 4})), (Method::PUT, "/mode", Value::Null),
            (Method::POST, "/goal", json!({"goal": {"map": good["map"]}})), (Method::POST, "/goal", json!({"goal": "static", "then": "hold"})),
        ] {
            let (status, answer) = site.ask(method, path, body);
            assert_eq!((status, &answer["error"]["type"]), (StatusCode::BAD_REQUEST, &json!("invalid_request")), "{answer}");
        }
        let (status, answer) = site.ask(Method::POST, "/use/save", Value::Null);
        assert!(status == StatusCode::CONFLICT && answer["error"]["message"].as_str().unwrap().contains("--usage-dir"), "{answer}");
        assert_eq!(site.state(), state);
        rig.idle()?;
        assert_eq!((site.state(), rig.see()?, rig.driver.telemetry().swaps_requested), (state, seen, 0));
        Ok(())
    })
}

/// A folder that is no download is known by its name and by what its index states, wherever it lies.
#[test]
fn a_local_package_is_the_same_under_another_path() -> Result<()> {
    with_rig(1, false, |rig, _| {
        let hosts = [tempfile::tempdir()?, tempfile::tempdir()?];
        let site = |rig: &Rig<'_>, host: usize, name: &str, index: Value| {
            let folder = hosts[host].path().join(name);
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join("model.safetensors.index.json"), index.to_string()).unwrap();
            Site::steered(Some(rig.driver.steering()), folder.to_str().unwrap(), LONG)
        };
        let index = json!({"metadata": {"total_size": 70}, "weight_map": {"a": "1.safetensors", "b": "1.safetensors"}});
        let map = site(rig, 0, "mine", index.clone()).map(rig)?["map"].clone();
        assert_eq!(map["package"], json!({"id": "mine", "revision": null, "index": {"tensors": 2, "bytes": 70}, "layers": 1, "experts": 4}));
        assert_eq!(site(rig, 1, "mine", index.clone()).moves(rig, json!({"map": map}))?, 0);
        let (mut larger, mut more) = (index.clone(), index.clone());
        larger["metadata"]["total_size"] = json!(71);
        more["weight_map"]["c"] = json!("1.safetensors");
        for (name, index) in [("mine", larger), ("mine", more), ("other", index)] {
            let (status, answer) = site(rig, 0, name, index).ask(Method::POST, "/goal", json!({"goal": {"map": map}, "then": "locked"}));
            assert!(status == StatusCode::CONFLICT && answer["error"]["message"].as_str().unwrap().contains("the map belongs to mine"), "{answer}");
        }
        Ok(())
    })
}

/// Only the admin's cookie opens the routes, not the key of an API client. A change also has to come from the server's own page: the
/// browser sends the cookie along for others.
#[test]
fn neither_an_api_client_nor_another_page_steers_the_map() -> Result<()> {
    with_rig(1, true, |rig, _| {
        let site = Site::of(rig);
        let state = site.state();
        let reads = [(Method::GET, "", Value::Null), (Method::GET, "/map", Value::Null)];
        for (method, path, body) in reads.into_iter().chain(changes()) {
            for headers in [&[][..], &[("authorization", "Bearer op-key"), ("origin", "http://box:8000")], &[("cookie", "cuteafd_console=v1.1.00")]] {
                assert_eq!(site.send(method.clone(), path, &body, headers).0, StatusCode::UNAUTHORIZED, "{method} {path} {headers:?}");
            }
        }
        for (method, path, body) in changes() {
            for (name, value) in [("x-nothing", ""), ("origin", "https://evil.example"), ("origin", "null"), ("sec-fetch-site", "cross-site"), ("sec-fetch-site", "same-site")] {
                let (status, answer) = site.send(method.clone(), path, &body, &[("cookie", &site.cookie), (name, value)]);
                assert_eq!((status, &answer["error"]["type"]), (StatusCode::FORBIDDEN, &json!("cross_origin")), "{method} {path} {name}: {value}");
            }
        }
        assert_eq!(site.state(), state);
        for proof in [("sec-fetch-site", "same-origin"), ("x-cuteafd-console", "1")] {
            assert_eq!(site.send(Method::PUT, "/mode", &json!({"mode": "hold"}), &[("cookie", &site.cookie), proof]).0, StatusCode::OK);
        }
        Ok(())
    })
}

/// A server without online paging says so, whether its family has none or its scheduler never lent its map.
#[test]
fn a_server_without_online_paging_says_so() {
    for site in [Site::with(ModelProfile::default()), Site::steered(None, SNAPSHOT, LONG)] {
        let state = site.state();
        assert!(state["online"] == json!(false) && state["reason"].as_str().unwrap().contains("EXPERT_SWAP_BOUNDARY=on"), "{state}");
        for (method, path, body) in changes().into_iter().chain([(Method::GET, "/map", Value::Null)]) {
            let (status, answer) = site.ask(method, path, body);
            assert_eq!((status, &answer["error"]["type"], &answer["error"]["message"]), (StatusCode::CONFLICT, &json!("no_online_paging"), &state["reason"]));
        }
    }
}

/// While no boundary comes, whatever needs none is answered, and the map isn't waited for without end.
#[test]
fn a_long_step_holds_up_no_answer() -> Result<()> {
    with_rig(1, false, |rig, _| {
        let map = Site::of(rig).map(rig)?["map"].clone();
        let site = Site::steered(Some(rig.driver.steering()), SNAPSHOT, Duration::from_millis(20));
        for (method, path, body) in [(Method::GET, "/map", Value::Null), (Method::POST, "/goal", json!({"goal": "current_use", "then": "run"})),
            (Method::POST, "/goal", json!({"goal": {"map": map}, "then": "run", "dry_run": true}))] {
            let (status, answer) = site.ask(method, path, body);
            assert_eq!((status, &answer["error"]["type"]), (StatusCode::SERVICE_UNAVAILABLE, &json!("busy")));
        }
        assert_eq!(site.state()["pending_request"], json!(false));
        let (status, state) = site.ask(Method::POST, "/goal", json!({"goal": {"map": map}, "then": "locked"}));
        assert_eq!((status, &state["pending_request"], &state["has_goal"]), (StatusCode::OK, &json!(true), &json!(false)));
        rig.idle()?;
        assert_eq!(site.state()["reported_mode"], "locked");
        Ok(())
    })
}

/// Map, decode set and epoch of an answer are those of one moment, however fast they change.
#[test]
fn a_map_is_read_whole_while_it_changes() -> Result<()> {
    with_rig(2, true, |rig, _| {
        let site = Site::of(rig);
        let mut had = BTreeMap::new();
        let mut note = |rig: &mut Rig<'_>| -> Result<()> {
            let seen = rig.see()?;
            let computed: Vec<_> = (0..4).filter(|expert| seen.tables[0][0] >> expert & 1 == 1).collect();
            let now = (json!(seen.residents), json!(computed));
            assert_eq!(had.entry(seen.map.epoch).or_insert_with(|| now.clone()), &now);
            Ok(())
        };
        note(rig)?;
        let maps = std::thread::scope(|scope| {
            let reader = scope.spawn(|| (0..400).map(|_| site.ask(Method::GET, "/map", Value::Null).1).collect::<Vec<_>>());
            for step in 0.. {
                if reader.is_finished() { break; }
                rig.decode(1, [1, 8, 16][step / 50 % 3], [0, 3, 2][step / 250 % 3], true)?;
                note(rig)?;
                std::thread::sleep(Duration::from_micros(50));
            }
            Ok::<_, anyhow::Error>(reader.join().unwrap())
        })?;
        let mut epochs = BTreeSet::new();
        for map in &maps {
            let (residents, computed) = &had[&map["epoch"].as_u64().unwrap()];
            assert_eq!(layer(map), (residents, computed));
            epochs.insert(map["epoch"].as_u64().unwrap());
        }
        assert!(epochs.len() > 3, "nothing changed: {epochs:?}");
        Ok(())
    })
}

/// The current use asks for the experts at which a server in `run` arrives with the same use, however long its transfers take.
#[test]
fn the_current_use_leads_where_run_leads() -> Result<()> {
    for slow in [false, true] { with_rig(1, false, |rig, _| with_rig(1, false, |running, _| {
        running.held.store(slow, Ordering::Release);
        let site = Site::of(rig);
        assert_eq!(site.moves(rig, json!("current_use"))?, 0, "nothing was used");
        site.ask(Method::PUT, "/mode", json!({"mode": "hold"}));
        for (steps, expert) in [(40, 3), (200, 2)] {
            rig.decode(steps, 1, expert, false)?;
            running.decode(steps, 1, expert, false)?;
        }
        rig.idle()?;
        running.held.store(false, Ordering::Release);
        // Until the last swap has committed: the second one waits for the first and for its hold of 2 s.
        for _ in 0..4 {
            running.decode(100, 1, 2, false)?;
            running.idle()?;
        }
        let wanted = running.see()?.residents;
        assert_eq!((rig.driver.telemetry().swaps_requested, site.moves(rig, json!("current_use"))?), (0, 1));
        site.reach(rig, json!("current_use"), "hold")?;
        assert_eq!((rig.see()?.residents, site.moves(rig, json!("current_use"))?), (wanted, 0));
        Ok(())
    }))?; }
    Ok(())
}

/// The same with many experts in several layers, from a start at which swaps are under way.
#[test]
fn a_policy_at_rest_has_the_experts_at_which_its_swaps_end() -> Result<()> {
    for round in 0..6u64 {
        let mut coord = make_coordinator_of(1, 4, &[3, 4, 9], 24, 12)?;
        let uses = [3usize, 4, 9].map(|layer| (layer, 1, (0..24).map(|expert| (expert, 1 + (expert as u64 * [5, 7, 11][layer % 3] + 3 * round + layer as u64) % 24 * 3)).collect()));
        let used = RouteDeltaBatch { layers: uses.into(), ..Default::default() };
        coord.tick(S, Some(&used), |_| Ok(true))?;
        assert_eq!(coord.staging().active_count(), 3, "one per layer");
        let at_rest = coord.policy().clone().at_rest(&coord.projected_residents());
        for step in 1..200 {
            let tickets: Vec<_> = coord.pull_client().unwrap().inner.borrow().tickets.iter().filter(|ticket| ticket.state == State::Queued).map(|ticket| ticket.ticket).collect();
            for ticket in tickets { coord.pull_client().unwrap().set_state(ticket, State::Complete); }
            for ready in coord.repack_mut().ready.values_mut() { *ready = Ok(true); }
            coord.tick(S + step * MS, None, |_| Ok(true))?;
        }
        assert!(coord.telemetry().swaps_committed > 8 && coord.staging().active_count() == 0, "{:?}", coord.telemetry());
        assert_eq!(coord.residents(), at_rest);
    }
    Ok(())
}

/// `save` writes the use counted so far at once, and the state says so.
#[test]
fn use_is_saved_when_asked() -> Result<()> {
    use cuteafd_loader_placement::placement::saved_use::{SavedUse, StartOrder};
    let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    for card in 0..2 { fixture.configure_memory(&library, card, 1 << 30)?; }
    fixture.immediate_copies(&library)?;
    let (package, folder) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let open = || SavedUse::for_test(folder.path(), "org/model", &[2], 4);
    let (driver, _bitset0, _bitset1, _stream0, _stream1, layer) =
        build_dual_card_live_driver_harness_from(&library, package.path(), StartOrder::from_saved_for_test(open()))?;
    let site = Site::steered(Some(driver.steering()), SNAPSHOT, LONG);
    assert_eq!(site.state()["use_saved_at_ms"], Value::Null);
    let mut last = 0;
    for waves in [3, 5] {
        for _ in last..waves {
            let route = [ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 2, gate_weight: 1.0 }];
            driver.observer().record_masked_wave(layer, 1, &route, &[1]);
        }
        let asked = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis() as u64;
        // A save that began before is over by now, or the time is another.
        std::thread::sleep(Duration::from_millis(2));
        assert_eq!(site.ask(Method::POST, "/use/save", Value::Null).0, StatusCode::OK);
        let deadline = Instant::now() + Duration::from_secs(10);
        while site.state()["use_saved_at_ms"].as_u64().is_none_or(|at| at <= asked) {
            assert!(Instant::now() < deadline, "not saved");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(open().layer(layer).unwrap().0.round(), f64::from(waves));
        last = waves;
    }
    driver.drain_repack_shutdown()
}

/// What needs no driver: layers with several pools and fixed experts, and a lost link.
#[test]
fn a_map_with_pools_and_fixed_experts_becomes_the_same_goal_elsewhere() -> Result<()> {
    use crate::shared::experts::cache::{control::LayerLayout, AdaptivePerLayerPolicy};
    let pools = [[Some(0), Some(1), Some(0), Some(1), Some(1), None, None, Some(0)], [Some(0); 8]];
    let layout = GoalLayout::new(BTreeMap::from([
        (5, LayerLayout::new(5, 8, pools[0].to_vec(), [6].into(), [(0, 2), (1, 1)].into())?),
        (7, LayerLayout::new(7, 8, pools[1].to_vec(), [].into(), [(0, 3)].into())?),
    ]));
    let map = Goal::new(BTreeMap::from([(5, LayerGoal::from_slices(5, &[0, 3, 6, 7], Some(&[3, 6]))?), (7, LayerGoal::from_slices(7, &[1, 2, 4], None)?)]));
    let (mut a, mut b) = (Controller::new(layout.clone(), 9), Controller::new(layout, 1));
    let [site_a, site_b] = [&a, &b].map(|controller| Site::steered(Some(Steering { controller: controller.handle(), save: None }), SNAPSHOT, LONG));
    let residents = map.resident_maps();
    let look = |epoch| BoundarySnapshot { epoch, pinned: false, in_flight: 0, ready_to_commit: 0, current_residents: Some(&residents) };
    let read = std::thread::scope(|scope| {
        let read = scope.spawn(|| site_a.ask(Method::GET, "/map", Value::Null).1);
        let deadline = Instant::now() + LONG;
        let asked = loop {
            if let Some(asked) = a.apply_boundary(look(9)).unwrap().view_wanted { break asked; }
            assert!(Instant::now() < deadline, "nobody asks");
            std::thread::sleep(Duration::from_millis(1));
        };
        let policy = AdaptivePerLayerPolicy::new(Default::default(), &[], Default::default()).unwrap();
        a.show(asked, View { epoch: 9, map: map.clone(), to_come: residents.clone(), policy });
        read.join().unwrap()
    });
    assert_eq!(a.apply_boundary(look(9))?.view_wanted, None, "answered once");
    assert_eq!(read, json!({"epoch": 9, "map": {"package": {"id": "org/model", "revision": "4bc2b405", "layers": 2, "experts": 8}, "layers": [
        {"layer": 5, "on_card_per_pool": [2, 1], "on_card": [0, 3, 6, 7], "decode_on_card": [3, 6]},
        {"layer": 7, "on_card_per_pool": [3], "on_card": [1, 2, 4], "decode_on_card": [1, 2, 4]}]}}));
    let goal = json!({"goal": {"map": read["map"]}, "then": "locked"});
    assert_eq!(site_b.ask(Method::POST, "/goal", goal.clone()).0, StatusCode::OK);
    b.apply_boundary(look(1))?;
    assert_eq!(b.active_goal().unwrap().effective_decode_on_card(), map.effective_decode_on_card());
    assert_eq!(b.active_goal().unwrap().resident_maps(), residents);

    b.note_transport_down();
    assert_eq!(site_b.state()["transport_down"], json!(true));
    let (status, answer) = site_b.ask(Method::POST, "/goal", goal);
    assert!(status == StatusCode::CONFLICT && answer["error"]["message"].as_str().unwrap().contains("link to the Sparks"), "{answer}");
    Ok(())
}

/// As a family serves it, in a process of its own: the profile of `ApiPolicy::serve` finds the map from its first [`Boundary`] on, and an
/// idle server answers because the request rings. A loop that ticks the driver without boundaries, as V4.1's does, lends nothing.
#[test]
fn a_served_map_is_found_and_an_idle_server_takes_requests() -> Result<()> {
    const CHILD: &str = "CUTEAFD_STEERED_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = format!("{}::a_served_map_is_found_and_an_idle_server_takes_requests", module_path!().split_once("::").unwrap().1);
        let child = std::process::Command::new(std::env::current_exe()?).args(["--exact", &name, "--nocapture"]).env(CHILD, "1").output()?;
        assert!(child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"), "{child:?}");
        return Ok(());
    }
    let hub = tempfile::tempdir()?;
    let snapshot = hub.path().join("models--org--served/snapshots/12ab");
    std::fs::create_dir_all(&snapshot)?;
    cuteafd_loader_placement::plan::testing::write_kimi_tokenizer(&snapshot);
    let site = Site::with(ApiArgs::default().load()?.serve(ModelProfile::default(), &snapshot)?);
    with_rig(1, false, |rig, _| {
        rig.driver.tick()?;
        assert_eq!(site.state()["online"], json!(false));
        Boundary::Tick.run(Some(&mut rig.driver))?;
        assert_eq!(site.state()["online"], json!(true));
        // No boundary comes.
        let asked = Instant::now();
        assert_eq!((site.ask(Method::GET, "/map", Value::Null).0, asked.elapsed().as_secs()), (StatusCode::SERVICE_UNAVAILABLE, 2));
        let wake = rig.driver.wake();
        let (over, stop) = mpsc::channel::<()>();
        let site = &site;
        std::thread::scope(|scope| {
            let admin = scope.spawn(move || {
                let (status, map) = site.ask(Method::GET, "/map", Value::Null);
                assert_eq!((status, &map["map"]["package"]["id"], &map["map"]["package"]["revision"]), (StatusCode::OK, &json!("org/served"), &json!("12ab")));
                for round in 0..300 {
                    let mode = ["locked", "hold"][round % 2];
                    site.ask(Method::PUT, "/mode", json!({"mode": mode}));
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while site.state()["reported_mode"] != mode {
                        assert!(Instant::now() < deadline, "the idle server isn't woken");
                        std::thread::yield_now();
                    }
                }
                drop(over);
                wake.notify_one();
            });
            let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
            while stop.try_recv() == Err(mpsc::TryRecvError::Empty) {
                Boundary::Idle.run(Some(&mut rig.driver))?;
                let next = Boundary::Order.run(Some(&mut rig.driver))?;
                let rung = runtime.block_on(async { tokio::time::timeout(next.again.unwrap_or(LONG), next.wake.unwrap().notified()).await.is_ok() });
                assert!(rung || next.again.is_some(), "nobody rings");
            }
            admin.join().unwrap();
            Ok(())
        })
    })
}
