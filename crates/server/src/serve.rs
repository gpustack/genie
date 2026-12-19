//! Binding, accepting, and the bounded shutdown sequence.
//!
//! The server crate itself stays signal-agnostic: the binary owns the
//! signal handling and hands in a `CancellationToken`, which keeps the
//! whole runtime testable without sending real signals.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use crate::api::{self, Shared};
use crate::engine::{AudioEngine, DecisionEngine, Engine, ModelRouter};
use crate::Limits;

/// How long shutdown waits for in-flight requests before abandoning them.
///
/// Cancellation is expected to surface within one token boundary; the bound
/// only matters when the engine is wedged, and the process must still end.
pub const DEFAULT_TEARDOWN_TIMEOUT: Duration = Duration::from_secs(15);

/// The startup configuration, all resolved before binding.
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub model_id: String,
    pub limits: Limits,
}

/// A bound listener plus everything needed to run or test it.
pub struct Bound {
    pub addr: std::net::SocketAddr,
    pub shared: Arc<Shared>,
    listener: TcpListener,
    app: Router,
}

/// Bind the listener. Returns an error when the address is unusable.
pub async fn bind(engine: Arc<dyn Engine>, config: &ServeConfig) -> Result<Bound, String> {
    let shared = Arc::new(Shared::new(engine, config.model_id.clone(), config.limits));
    bind_shared(shared, &config.host, config.port).await
}

/// Bind a listener serving a single [`DecisionEngine`] on `POST /v1/systemone`.
pub async fn bind_decision(
    engine: Arc<dyn DecisionEngine>,
    config: &ServeConfig,
) -> Result<Bound, String> {
    let shared = Arc::new(Shared::new_decision(
        engine,
        config.model_id.clone(),
        config.limits,
    ));
    bind_shared(shared, &config.host, config.port).await
}

/// Bind a listener serving a single [`AudioEngine`] on `/v1/audio/*`.
pub async fn bind_audio(
    engine: Arc<dyn AudioEngine>,
    config: &ServeConfig,
) -> Result<Bound, String> {
    let shared = Arc::new(Shared::new_audio(
        engine,
        config.model_id.clone(),
        config.limits,
    ));
    bind_shared(shared, &config.host, config.port).await
}

async fn bind_shared(shared: Arc<Shared>, host: &str, port: u16) -> Result<Bound, String> {
    let app = api::router(shared.clone());
    let listener = TcpListener::bind((host, port))
        .await
        .map_err(|error| format!("cannot listen on {host}:{port}: {error}"))?;
    let addr = listener
        .local_addr()
        .map_err(|error| format!("cannot read the bound address: {error}"))?;
    Ok(Bound {
        addr,
        shared,
        listener,
        app,
    })
}

/// Serve until the token is cancelled, then tear down with a bound.
///
/// Shutdown stops accepting, flags the state so handlers refuse new work,
/// cancels every running generation, and waits up to [`DEFAULT_TEARDOWN_TIMEOUT`]
/// for the HTTP stack to drain before abandoning it.
pub async fn run(bound: Bound, shutdown: CancellationToken) {
    let serve = axum::serve(bound.listener, bound.app)
        .with_graceful_shutdown(shutdown.clone().cancelled_owned());
    let mut task = tokio::spawn(async move {
        if let Err(error) = serve.await {
            crate::log::server_error!("HTTP server failed: {error}");
        }
    });

    shutdown.cancelled().await;
    crate::log::server_info!("shutting down; cancelling active generations");
    bound.shared.shutdown.store(true, Ordering::SeqCst);
    let tokens = bound
        .shared
        .active
        .lock()
        .map(|active| active.clone())
        .unwrap_or_default();
    for token in tokens {
        token.store(true, Ordering::SeqCst);
    }

    match tokio::time::timeout(DEFAULT_TEARDOWN_TIMEOUT, &mut task).await {
        Ok(_) => crate::log::server_info!("stopped"),
        Err(_elapsed) => {
            task.abort();
            crate::log::server_warn!(
                "teardown did not finish within {:?}; abandoned listener task",
                DEFAULT_TEARDOWN_TIMEOUT
            );
        }
    }
}

/// Startup configuration for dynamic multi-model routing (including empty boot).
pub struct RouterServeConfig {
    pub host: String,
    pub port: u16,
    pub max_body_bytes: usize,
    pub max_audio_body_bytes: usize,
    pub block_private_image_urls: bool,
}

/// Bind a listener backed by a dynamic [`ModelRouter`].
pub async fn bind_router(
    router: Arc<dyn ModelRouter>,
    config: &RouterServeConfig,
) -> Result<Bound, String> {
    let shared = Arc::new(
        Shared::with_router(router, config.max_body_bytes)
            .with_max_audio_body_bytes(config.max_audio_body_bytes)
            .with_block_private_image_urls(config.block_private_image_urls),
    );
    bind_shared(shared, &config.host, config.port).await
}

/// Bind, serve, and tear down with a dynamic [`ModelRouter`].
pub async fn serve_router(
    router: Arc<dyn ModelRouter>,
    config: &RouterServeConfig,
    shutdown: CancellationToken,
) -> Result<(), String> {
    let bound = bind_router(router, config).await?;
    run(bound, shutdown).await;
    Ok(())
}

/// Bind, serve, and tear down; the shape the `genie serve` command calls.
pub async fn serve(
    engine: Arc<dyn Engine>,
    config: &ServeConfig,
    shutdown: CancellationToken,
) -> Result<(), String> {
    let bound = bind(engine, config).await?;
    run(bound, shutdown).await;
    Ok(())
}

/// Bind, serve, and tear down a single [`DecisionEngine`].
pub async fn serve_decision(
    engine: Arc<dyn DecisionEngine>,
    config: &ServeConfig,
    shutdown: CancellationToken,
) -> Result<(), String> {
    let bound = bind_decision(engine, config).await?;
    run(bound, shutdown).await;
    Ok(())
}

/// Bind, serve, and tear down a single [`AudioEngine`].
pub async fn serve_audio(
    engine: Arc<dyn AudioEngine>,
    config: &ServeConfig,
    shutdown: CancellationToken,
) -> Result<(), String> {
    let bound = bind_audio(engine, config).await?;
    run(bound, shutdown).await;
    Ok(())
}
