use crate::shared::api::*;
use cuteafd_api::openai::auth::ApiKey;
use std::path::PathBuf;
use std::sync::Arc;

    #[test]
    fn every_family_accepts_api_policy_options() {
        use clap::Parser;
        use crate::cli::{Cli, Commands};
        for serve in ["serve-glm", "serve-glmf", "serve-mimo", "serve-qwen4", "serve-dsv4", "serve-native"] {
            let mut argv = vec!["cuteafd", serve, "--snapshot", "/model", "--native-lib", "/native.so",
                "--api-key-file", "/key", "--enable-bench"];
            if serve == "serve-native" { argv.extend(["--peers", "127.0.0.1:9000"]); }
            let cli = Cli::try_parse_from(argv).unwrap();
            let api = match cli.command {
                Commands::ServeGlm(args) => args.api,
                Commands::ServeGlmf(args) => args.api,
                Commands::ServeMimo(args) => args.api,
                Commands::ServeQwen4(args) => args.api,
                Commands::ServeDsv4(args) => args.api,
                Commands::ServeNative(args) => args.api,
                _ => panic!("expected serving"),
            };
            assert_eq!(api.api_key_file, Some(PathBuf::from("/key")));
            assert!(api.enable_bench);
        }
    }

    #[tokio::test]
    async fn gateway_routes_mount_by_default_with_every_key_form_and_turn_off() {
        use axum::{body::Body, http::{Request, StatusCode}};
        use clap::Parser;
        use tower::ServiceExt;
        let snapshot = tempfile::tempdir().unwrap();
        cuteafd_loader::plan::testing::write_kimi_tokenizer(snapshot.path());
        assert!(!snapshot.path().join("tokenizer.json").exists());
        for (gateway, mounted) in [(None, true), (Some("off"), false)] {
            let mut argv = vec!["cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/native.so"];
            if let Some(value) = gateway { argv.extend(["--gateway", value]); }
            let crate::cli::Commands::ServeQwen4(args) = crate::cli::Cli::try_parse_from(argv).unwrap().command else { panic!() };
            assert_eq!(args.api.gateway, gateway.unwrap_or("on"));
            assert_eq!(args.api.official_model_names, "on", "official names default on in serving");
            let mut policy = args.api.load().unwrap();
            policy.key = Some(ApiKey::new("secret").unwrap());
            let profile = cuteafd_api::openai::ModelProfile::new("org/served", cuteafd_api::openai::ModelEncoding::DeepseekV41);
            let profile = policy.serve(profile, snapshot.path()).unwrap();
            assert_eq!(profile.gateway.is_some(), mounted);
            let (tx, _rx) = tokio::sync::mpsc::channel(1);
            let router = cuteafd_api::openai::router_for_model(tx, cuteafd_api::openai::NativeLimits::default(),
                Arc::new(std::sync::Mutex::new(serde_json::Value::Null)), std::time::Duration::from_secs(1),
                cuteafd_api::openai::ConsoleHub::disabled(), profile);
            let app = policy.app(router, cuteafd_api::openai::ConsoleHub::disabled());
            // Claude Code's x-api-key is accepted; a wrong key answers in Anthropic shape.
            let count = |key: &'static str| Request::post("/v1/messages/count_tokens").header("x-api-key", key)
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model":"claude-sonnet-5","messages":[{"role":"user","content":"hi"}]}"#)).unwrap();
            let response = app.clone().oneshot(count("wrong")).await.unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
            let body = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            assert_eq!(serde_json::from_slice::<serde_json::Value>(&body).unwrap()["type"], "error");
            let status = app.clone().oneshot(count("secret")).await.unwrap().status();
            assert_eq!(status, if mounted { StatusCode::OK } else { StatusCode::NOT_FOUND });
            let models = app.clone().oneshot(Request::get("/v1/models").header("authorization", "Bearer secret")
                .body(Body::empty()).unwrap()).await.unwrap();
            let listing: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(models.into_body(), 1 << 20).await.unwrap()).unwrap();
            assert_eq!(listing["data"][0]["id"], "org/served", "the served model stays first");
            assert!(listing["data"][0]["max_context_tokens"].is_u64());
            assert_eq!(listing["data"].as_array().unwrap().iter().any(|m| m["id"] == "claude-opus-5"), mounted);
        }
    }
