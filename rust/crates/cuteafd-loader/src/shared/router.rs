//! Shared HF router group config parsing (`n_group` / `num_expert_group` and `topk_group`).
//!
//! Families that wire group-limited routing (e.g., DeepSeek-V3 / Ling) parse and
//! validate `(n_group, topk_group)` through [`parse_router_groups`]. Families that
//! only wire ungrouped routing retain their own explicit `n_group == 1 && topk_group == 1`
//! guards so unsupported grouped checkpoints fail closed at load time.

use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::router::validate_router_groups;
use serde_json::Value;

fn parse_optional_usize(v: &Value, family: &str, key: &str) -> Result<Option<usize>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let n = raw
                .as_u64()
                .with_context(|| format!("{family} config {key} must be an unsigned integer, got {raw}"))?;
            Ok(Some(usize::try_from(n).with_context(|| {
                format!("{family} config {key} exceeds usize: {n}")
            })?))
        }
    }
}

/// Parse an optional unsigned-integer router group field (`n_group`, `num_expert_group`,
/// or `topk_group`), defaulting only absent or `null` values to `1` and failing closed on
/// malformed non-integer JSON values (`"2"`, `-1`, `1.5`, booleans, arrays, objects).
pub fn parse_optional_router_group(v: &Value, family: &str, key: &str) -> Result<usize> {
    Ok(parse_optional_usize(v, family, key)?.unwrap_or(1))
}

/// Parse `(n_group, topk_group)` from a Hugging Face text config object and validate it
/// against [`cuteafd_core::router::validate_router_groups`].
///
/// Supports both `n_group` (DeepSeek / GLM / Hy4 / Ling) and `num_expert_group` (Kimi),
/// failing closed if both are present and disagree. Absent or `null` keys default to `1`.
pub fn parse_router_groups(
    v: &Value,
    family: &str,
    experts: usize,
    top_k: usize,
) -> Result<(usize, usize)> {
    let n_group = match (
        parse_optional_usize(v, family, "n_group")?,
        parse_optional_usize(v, family, "num_expert_group")?,
    ) {
        (Some(a), Some(b)) => {
            ensure!(
                a == b,
                "{family} config n_group ({a}) and num_expert_group ({b}) disagree"
            );
            a
        }
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => 1,
    };
    let topk_group = parse_optional_usize(v, family, "topk_group")?.unwrap_or(1);
    if let Err(err) = validate_router_groups(experts, top_k, n_group, topk_group) {
        bail!("{family} router groups: {err}");
    }
    Ok((n_group, topk_group))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_ling_and_general_group_configs() -> Result<()> {
        assert_eq!(
            parse_router_groups(&json!({"n_group": 8, "topk_group": 4}), "ling3", 512, 8)?,
            (8, 4)
        );
        assert_eq!(
            parse_router_groups(&json!({"num_expert_group": 8, "topk_group": 4}), "ling3", 512, 8)?,
            (8, 4)
        );
        assert_eq!(
            parse_router_groups(
                &json!({"n_group": 8, "num_expert_group": 8, "topk_group": 4}),
                "ling3",
                512,
                8,
            )?,
            (8, 4)
        );
        assert_eq!(parse_router_groups(&json!({}), "default", 256, 8)?, (1, 1));
        assert_eq!(
            parse_router_groups(&json!({"n_group": null, "topk_group": null}), "nulls", 256, 8)?,
            (1, 1)
        );
        assert_eq!(
            parse_router_groups(&json!({"n_group": 4, "topk_group": 2}), "small", 64, 2)?,
            (4, 2)
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_or_conflicting_group_configs() {
        assert!(parse_router_groups(
            &json!({"n_group": 8, "num_expert_group": 4, "topk_group": 4}),
            "ling3",
            512,
            8
        )
        .unwrap_err()
        .to_string()
        .contains("disagree"));

        for bad in [
            json!({"n_group": 0, "topk_group": 1}),
            json!({"n_group": 6, "topk_group": 4}),
            json!({"n_group": 8, "topk_group": 0}),
            json!({"n_group": 8, "topk_group": 9}),
            json!({"n_group": "8", "topk_group": 4}),
            json!({"n_group": 8, "topk_group": -1}),
            json!({"n_group": 1.5, "topk_group": 1}),
            json!({"n_group": true, "topk_group": 1}),
            json!({"n_group": [1], "topk_group": 1}),
            json!({"n_group": {}, "topk_group": 1}),
            json!({"n_group": 1, "topk_group": "2"}),
            json!({"n_group": 1, "topk_group": 1.5}),
            json!({"n_group": 1, "topk_group": false}),
            json!({"n_group": 1, "topk_group": []}),
            json!({"n_group": 1, "topk_group": {}}),
        ] {
            assert!(parse_router_groups(&bad, "ling3", 512, 8).is_err(), "{bad}");
        }
        assert_eq!(parse_optional_router_group(&json!({}), "test", "n_group").unwrap(), 1);
        assert_eq!(parse_optional_router_group(&json!({"n_group": null}), "test", "n_group").unwrap(), 1);
        assert_eq!(parse_optional_router_group(&json!({"n_group": 4}), "test", "n_group").unwrap(), 4);
        for bad_val in [json!("2"), json!(-1), json!(1.5), json!(true), json!([]), json!({})] {
            assert!(
                parse_optional_router_group(&json!({"n_group": bad_val}), "test", "n_group").is_err(),
                "{bad_val}"
            );
        }
        // group_size < 2 when n_group > 1
        assert!(parse_router_groups(&json!({"n_group": 8, "topk_group": 4}), "tiny", 8, 2).is_err());
        // top_k > topk_group * group_size
        assert!(parse_router_groups(&json!({"n_group": 8, "topk_group": 2}), "narrow", 16, 5).is_err());
    }
}
