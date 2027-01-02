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

/// Why a request was not taken over. Nothing has changed then.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PagingRefused {
    /// There is no online paging that could be steered.
    Off,
    /// The body is not what the route takes.
    Malformed(String),
    /// It doesn't fit this server.
    Unfit(String),
    /// The engine came to no step boundary in time.
    Busy,
}

const OFF: &str = "this server has no online expert paging to steer: it needs EXPERT_SWAP_BOUNDARY=on, a layer that is partly on the \
    card, and a family whose scheduler takes these requests (DeepSeek V4.1 does not yet). A server that is still starting says so, too";

/// Online expert paging of the served engine. Every call answers within seconds, also while the engine is in a long step; a change
/// takes effect at a later step boundary, and [`Self::state`] tells when.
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

type Paging = Option<Arc<dyn ExpertPaging>>;
type Body = Result<Json<Value>, JsonRejection>;
type Answer = Result<Value, PagingRefused>;

pub(super) fn routes(console: Arc<ConsoleHub>, paging: Paging) -> Router {
    Router::new()
        .route("/console/expert-paging", get(state))
        .route("/console/expert-paging/map", get(map))
        .route("/console/expert-paging/mode", put(set_mode))
        .route("/console/expert-paging/goal", post(set_goal).delete(cancel_goal))
        .route("/console/expert-paging/use/save", post(save_use))
        .with_state(paging)
        .layer(from_fn(same_origin))
        .layer(from_fn_with_state(console, super::console::require_admin))
}

async fn state(State(paging): State<Paging>) -> Response {
    match ask(paging, |paging| paging.state()).await {
        Err(PagingRefused::Off) => Json(json!({"online": false, "reason": OFF})).into_response(),
        answer => respond(answer),
    }
}

async fn map(State(paging): State<Paging>) -> Response { respond(ask(paging, |paging| paging.map()).await) }

async fn set_mode(State(paging): State<Paging>, body: Body) -> Response { respond(tell(paging, body, |paging, body| paging.set_mode(body)).await) }

async fn set_goal(State(paging): State<Paging>, body: Body) -> Response { respond(tell(paging, body, |paging, body| paging.set_goal(body)).await) }

async fn cancel_goal(State(paging): State<Paging>) -> Response { respond(ask(paging, |paging| paging.cancel_goal()).await) }

async fn save_use(State(paging): State<Paging>) -> Response { respond(ask(paging, |paging| paging.save_use()).await) }

/// Off the async workers, as an answer may wait for a step boundary.
async fn ask(paging: Paging, call: impl FnOnce(&dyn ExpertPaging) -> Answer + Send + 'static) -> Answer {
    let paging = paging.ok_or(PagingRefused::Off)?;
    tokio::task::spawn_blocking(move || call(&*paging)).await.expect("expert paging request panicked")
}

async fn tell(paging: Paging, body: Body, call: impl FnOnce(&dyn ExpertPaging, Value) -> Answer + Send + 'static) -> Answer {
    let Json(body) = body.map_err(|error| PagingRefused::Malformed(error.body_text()))?;
    ask(paging, |paging| call(paging, body)).await
}

fn respond(answer: Answer) -> Response {
    let (status, kind, message) = match answer {
        Ok(value) => return Json(value).into_response(),
        Err(PagingRefused::Off) => (StatusCode::CONFLICT, "no_online_paging", OFF.into()),
        Err(PagingRefused::Malformed(message)) => (StatusCode::BAD_REQUEST, "invalid_request", message),
        Err(PagingRefused::Unfit(message)) => (StatusCode::CONFLICT, "refused", message),
        Err(PagingRefused::Busy) => (StatusCode::SERVICE_UNAVAILABLE, "busy", "the engine is in a long step; ask again".into()),
    };
    (status, Json(json!({"error": {"type": kind, "message": message}}))).into_response()
}
