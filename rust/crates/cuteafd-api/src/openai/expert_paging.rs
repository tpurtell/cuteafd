//! Admin routes that read and steer online expert paging while the server runs.
//!
//! Who may ask, and how an answer looks in HTTP. What is asked and answered belongs to the engine side behind [`ExpertPaging`].
use super::ConsoleHub;
use crate::console_gate::same_origin;
use axum::{
    extract::{rejection::JsonRejection, State},
    http::StatusCode,
    middleware::{from_fn, from_fn_with_state},
    response::{IntoResponse, Response},
    routing::{get, post, put},
    Json, Router,
};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Why a request was not taken over. Nothing has changed then.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PagingRefused {
    /// There is no online paging that could be steered.
    Off,
    /// The body is not what the route takes.
    Malformed(String),
    /// It doesn't fit this server.
    Unfit(String),
    /// The engine came to no step boundary in time, or as many as may wait for one already do.
    Busy,
}

const OFF: &str = "this server has no online expert paging to steer: it needs EXPERT_SWAP_BOUNDARY=on, a layer that is partly on the \
    card, and a family whose scheduler takes these requests (DeepSeek V4.1 does not yet). A server that is still starting says so, too";

/// Online expert paging of the served engine. Only [`Self::map`] and [`Self::set_goal`] may wait for a step boundary, for seconds at
/// most. That limits this wait, not the whole answer: a busy blocking pool comes on top. A change takes effect at a later boundary, and [`Self::state`] tells when.
pub trait ExpertPaging: Send + Sync {
    fn state(&self) -> Result<Value, PagingRefused>;
    fn map(&self) -> Result<Value, PagingRefused>;
    fn set_mode(&self, body: Value) -> Result<Value, PagingRefused>;
    fn set_goal(&self, body: Value) -> Result<Value, PagingRefused>;
    fn cancel_goal(&self) -> Result<Value, PagingRefused>;
    fn save_use(&self) -> Result<Value, PagingRefused>;
}

impl std::fmt::Debug for dyn ExpertPaging {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("ExpertPaging") }
}

/// Requests that may wait for a step boundary at the same time. Each takes a thread of the pool that all routes share.
const WAITING: usize = 4;

#[derive(Clone)]
struct Paging {
    engine: Option<Arc<dyn ExpertPaging>>,
    places: Arc<Semaphore>,
}

impl Paging {
    fn of(engine: Option<Arc<dyn ExpertPaging>>) -> Self { Self { engine, places: Arc::new(Semaphore::new(WAITING)) } }

    /// For what never waits.
    fn now(&self, call: impl FnOnce(&dyn ExpertPaging) -> Answer) -> Answer { call(&**self.engine.as_ref().ok_or(PagingRefused::Off)?) }

    /// Off the async workers. A client that hangs up frees no place, the thread does.
    async fn wait(self, call: impl FnOnce(&dyn ExpertPaging) -> Answer + Send + 'static) -> Answer {
        let engine = self.engine.ok_or(PagingRefused::Off)?;
        let place = self.places.try_acquire_owned().map_err(|_| PagingRefused::Busy)?;
        tokio::task::spawn_blocking(move || {
            let _place = place;
            call(&*engine)
        }).await.expect("expert paging request panicked")
    }
}

type Body = Result<Json<Value>, JsonRejection>;
type Answer = Result<Value, PagingRefused>;

pub(super) fn routes(console: Arc<ConsoleHub>, engine: Option<Arc<dyn ExpertPaging>>) -> Router {
    Router::new()
        .route("/console/expert-paging", get(state))
        .route("/console/expert-paging/map", get(map))
        .route("/console/expert-paging/mode", put(set_mode))
        .route("/console/expert-paging/goal", post(set_goal).delete(cancel_goal))
        .route("/console/expert-paging/use/save", post(save_use))
        .with_state(Paging::of(engine))
        .layer(from_fn(same_origin))
        .layer(from_fn_with_state(console, super::console::require_admin))
}

async fn state(State(paging): State<Paging>) -> Response {
    match paging.now(|engine| engine.state()) {
        Err(PagingRefused::Off) => Json(json!({"online": false, "reason": OFF})).into_response(),
        answer => respond(answer),
    }
}

async fn map(State(paging): State<Paging>) -> Response { respond(paging.wait(|engine| engine.map()).await) }

async fn set_mode(State(paging): State<Paging>, body: Body) -> Response {
    respond(read(body).and_then(|body| paging.now(|engine| engine.set_mode(body))))
}

async fn set_goal(State(paging): State<Paging>, body: Body) -> Response {
    respond(match read(body) {
        Ok(body) => paging.wait(|engine| engine.set_goal(body)).await,
        Err(refused) => Err(refused),
    })
}

async fn cancel_goal(State(paging): State<Paging>) -> Response { respond(paging.now(|engine| engine.cancel_goal())) }

async fn save_use(State(paging): State<Paging>) -> Response { respond(paging.now(|engine| engine.save_use())) }

fn read(body: Body) -> Answer { body.map(|Json(body)| body).map_err(|error| PagingRefused::Malformed(error.body_text())) }

fn respond(answer: Answer) -> Response {
    let (status, kind, message) = match answer {
        Ok(value) => return Json(value).into_response(),
        Err(PagingRefused::Off) => (StatusCode::CONFLICT, "no_online_paging", OFF.into()),
        Err(PagingRefused::Malformed(message)) => (StatusCode::BAD_REQUEST, "invalid_request", message),
        Err(PagingRefused::Unfit(message)) => (StatusCode::CONFLICT, "refused", message),
        Err(PagingRefused::Busy) => (StatusCode::SERVICE_UNAVAILABLE, "busy", "the engine is in a long step, or others wait for it; ask again".into()),
    };
    (status, Json(json!({"error": {"type": kind, "message": message}}))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::{mpsc, Mutex}, time::Duration};

    const LONG: Duration = Duration::from_secs(20);

    /// An engine in a long step: a map takes until `go`.
    struct Stuck { waits: mpsc::Sender<()>, go: Mutex<mpsc::Receiver<()>> }

    impl ExpertPaging for Stuck {
        fn state(&self) -> Answer { Ok(json!({})) }
        fn map(&self) -> Answer {
            self.waits.send(()).unwrap();
            self.go.lock().unwrap().recv_timeout(LONG).unwrap();
            Ok(json!({}))
        }
        fn set_mode(&self, body: Value) -> Answer { Ok(body) }
        fn set_goal(&self, _: Value) -> Answer { Ok(json!({})) }
        fn cancel_goal(&self) -> Answer { Ok(json!({})) }
        fn save_use(&self) -> Answer { Ok(json!({})) }
    }

    /// However many wait for a boundary, also if their clients are gone: what needs none is answered, and the next that needs one is refused.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn those_who_wait_hold_up_nobody_else() {
        let ((waits, waiting), (go, gone)) = (mpsc::channel(), mpsc::channel());
        let paging = Paging::of(Some(Arc::new(Stuck { waits, go: Mutex::new(gone) })));
        let all = || State(paging.clone());
        let clients: Vec<_> = (0..WAITING).map(|_| tokio::spawn(map(all()))).collect();
        for _ in 0..WAITING { waiting.recv_timeout(LONG).unwrap(); }
        clients.into_iter().for_each(|client| client.abort());
        for answer in [state(all()).await, set_mode(all(), Ok(Json(json!({})))).await, cancel_goal(all()).await, save_use(all()).await] {
            assert_eq!(answer.status(), StatusCode::OK);
        }
        for answer in [map(all()).await, set_goal(all(), Ok(Json(json!({})))).await] { assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE); }
        for _ in 0..WAITING { go.send(()).unwrap(); }
        drop(tokio::time::timeout(LONG, paging.places.acquire_many(WAITING as u32)).await.unwrap().unwrap());
        assert_eq!(set_goal(all(), Ok(Json(json!({})))).await.status(), StatusCode::OK);
    }
}
