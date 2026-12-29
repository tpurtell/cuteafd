//! Async HTTP serving API for the experimental `#1605` MAGI-2 482B NVFP4 AFD Audio-Video Engine:
//! - `POST /v1/videos` (T2V / I2V async job queue with progress & ETA)
//! - `POST /v1/videos/edits` (native masked `StreamEdit` video+audio editing, zero extra checkpoint!)
//! - `GET /v1/videos` & `GET /v1/videos/{id}` (job status, step progress, ETA)
//! - `GET /v1/videos/{id}/content` (streaming MP4 output from `M2CP` companion)
//! - `DELETE /v1/videos/{id}` (clean step-boundary cancellation & storage teardown)
//! - Fail-closed production backend (`ProductionMagi2Backend`, zero silent fallbacks).

pub mod backend;
pub mod m2cp;
pub mod multipart;
pub mod protocol;
pub mod server;

pub use backend::{
    JobExecutionOutput, JobProgressContext, MockFabricServeBackend, ProductionMagi2Backend,
    ServeBackend, ServeError,
};
pub use m2cp::{
    M2cpClient, M2cpDecodeRequest, M2cpDecodeResponse, M2cpEncodeRequest, M2cpEncodeResponse,
};
pub use protocol::{
    ApiErrorBody, CreateVideoEditRequest, CreateVideoRequest, HealthResponse,
    StreamEditResultSummary, VideoDeleteResponse, VideoJobResponse, VideoJobStatus,
    VideoListResponse,
};
pub use server::{build_router, serve_tcp, AppState, ServeConfig};
