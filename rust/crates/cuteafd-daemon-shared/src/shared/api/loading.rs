use anyhow::{Context, Result};
use axum::http::{header, StatusCode};
use std::future::IntoFuture;
use tokio::net::TcpListener;

/// Own the API socket throughout startup. A temporary Axum accept loop on a
/// duplicate descriptor keeps probes responsive even during synchronous loads.
pub struct LoadingListener {
    listener: Option<TcpListener>,
    responder: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl LoadingListener {
    pub async fn bind(address: &str) -> Result<Self> {
        let socket = TcpListener::bind(address)
            .await
            .with_context(|| format!("bind serving API at {address}"))?
            .into_std()?;
        let loading = TcpListener::from_std(socket.try_clone()?)?;
        let listener = TcpListener::from_std(socket)?;
        let app = axum::Router::new().fallback(|| async {
            (StatusCode::SERVICE_UNAVAILABLE, [(header::CONNECTION, "close")], "loading")
        });
        let responder = tokio::spawn(axum::serve(loading, app).into_future());
        Ok(Self { listener: Some(listener), responder })
    }

    pub async fn ready(mut self) -> TcpListener {
        // Stop accepting on the duplicate before announcing benchmark readiness.
        self.responder.abort();
        let _ = (&mut self.responder).await;
        self.listener.take().expect("ready consumes the listener once")
    }
}

impl Drop for LoadingListener {
    fn drop(&mut self) {
        // A failed or cancelled load must never detach the temporary server.
        self.responder.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn loading_returns_503_then_serves_on_the_same_socket() -> Result<()> {
        let loading = LoadingListener::bind("127.0.0.1:0").await?;
        let address = loading.listener.as_ref().unwrap().local_addr()?;
        let url = format!("http://{address}/health");
        let client = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(5)).build()?;
        let reply = client.get(&url).send().await?;
        assert_eq!(reply.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(reply.text().await?, "loading");
        assert!(TcpListener::bind(address).await.is_err());

        let listener = loading.ready().await;
        assert_eq!(listener.local_addr()?, address);
        let app = axum::Router::new().fallback(|| async { "ready" });
        let server = tokio::spawn(axum::serve(listener, app).into_future());
        assert_eq!(client.get(url).send().await?.text().await?, "ready");
        server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn failed_startup_releases_the_address() -> Result<()> {
        let loading = LoadingListener::bind("127.0.0.1:0").await?;
        let address = loading.listener.as_ref().unwrap().local_addr()?;
        drop(loading);
        tokio::task::yield_now().await;
        let _replacement = TcpListener::bind(address).await?;
        Ok(())
    }
}
