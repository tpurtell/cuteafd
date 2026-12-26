//! The Ling configs that share one `model_type`, as the launch fixtures hold them.
use serde_json::Value;

/// The launch fixture whose name starts with `name`.
pub fn fixture(name: &str) -> Value {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/launch-families.json")).unwrap();
    cases.into_iter().find(|case| case["name"].as_str().unwrap().starts_with(name)).unwrap()["config"].take()
}

/// `config.json` of inclusionAI/Ling-3.3-flash at dc830a57, without its list of unquantized modules.
pub fn official_config() -> Value { fixture("Ling-3.3-flash @") }
