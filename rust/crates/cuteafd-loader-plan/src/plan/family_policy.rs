//! Static decode-lane, verify-row, and Spark-decode capability metadata per
//! family ID. Kept in Layer 1 (`cuteafd-loader-plan`) so `resolve_decode_lanes`,
//! `resolve_decode_rows`, and `spark_executions::admit_family*` work without
//! depending on the Layer-3 multi-family registry; a Layer-3 lockstep test
//! verifies 1-for-1 equality with `plan::family::registry()`.
use super::decode_lanes::{LaneSupport, DRAFTER};
use super::decode_rows::{DecodeRowSupport, DRAFTER_SUPPORT};
use super::spark_executions::SparkDecode;

#[derive(Debug, Clone, Copy)]
pub struct FamilyPolicy {
    pub id: &'static str,
    pub decode_lanes: LaneSupport,
    pub decode_rows: DecodeRowSupport,
    pub spark_decode: Option<SparkDecode>,
}

const ONE_DRAFTER: LaneSupport = LaneSupport::One { reason: DRAFTER };

pub const FAMILY_POLICIES: &[FamilyPolicy; 27] = &[
    FamilyPolicy {
        id: "deepseek_v41",
        decode_lanes: LaneSupport::OneOrTwo { single_rtx: 1, dual_rtx: 2 },
        decode_rows: DecodeRowSupport::fixed(
            cuteafd_core::V41_VOCAB_ROWS as u32,
            cuteafd_core::MAX_DSPARK_PROPOSALS as u32,
            "V4.1 compiled verify programs cover up to 256 rows (V41_FP8_AOT / V41_TARGET_CAPACITIES / V41_VOCAB_ROWS)",
        ),
        spark_decode: Some(SparkDecode { rows: cuteafd_core::V41_VERIFY_ROWS as u32 }),
    },
    FamilyPolicy {
        id: "deepseek_v4",
        decode_lanes: LaneSupport::One {
            reason: "the second lane is not wired yet: V4 Flash, the closest shape to V4.1, is the OneOrTwo candidate awaiting its A/B on its own decode endpoint (#744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "DeepSeek V4 coordinator decode programs cover up to 128 rows (dsv4*_m128 / dsv4*2_*_m128; missing dsv4*_m256 export)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "glm5",
        decode_lanes: LaneSupport::One {
            reason: "a second lane needs its own graph set, about 3 GiB per GPU today (213 shapes), more than one onboarded layer (2.26 GiB per GPU), and the big dense core leaves little round trip to hide (predicted loss, #705, #744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "GLM 5.3 coordinator decode programs cover up to 128 rows (glm*_m128 / glm2_*_m128; missing glm*_m256 export)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "glm5_flash",
        decode_lanes: LaneSupport::One {
            reason: "the second lane is not wired yet: only the Spark-bound min card (1 RTX + 2 Sparks) can hide a round trip, and it is the OneOrTwo candidate awaiting its A/B; the 0-Spark layout has no exchange to hide (#744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "GLM Flash coordinator decode programs cover up to 128 rows (glmf*_m128 / glmf2_*_m128; missing glmf*_m256 export)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "glm54",
        decode_lanes: LaneSupport::One {
            reason: "GLM-5.4 starts on one decode lane like GLM 5.3: a second lane needs its own graph set and step \
                workspaces, and waits for a measured A/B (#1198, #744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "GLM-5.4 decode programs cover up to 128 rows (missing glm54_*_m256 export)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "mimo_v2",
        decode_lanes: LaneSupport::One {
            reason: "measured: a second lane runs MiMo Pro at 0.91-0.93x (C4-C8; duplicated coordinator weight reads) and MiMo Flash at 0.66-0.73x (C4-C16) (#709, #723, #744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            64,
            15,
            "MiMo coordinator decode programs cover 64 rows (missing mimo*_m128 export)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "qwen4",
        decode_lanes: LaneSupport::One {
            reason: "Qwen 3.8 Flash Next cards are 1 RTX + 0 Sparks: no Spark round trip for a second lane to hide, and the 5090 + 1 Spark card is memory-tight for its workspace (#744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            3,
            "Qwen4 coordinator decode programs cover up to 128 rows (qwen4_*_m64 / qwen4_*_m128)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "qwen4_moe",
        decode_lanes: LaneSupport::One {
            reason: "Qwen4 MoE prices one decode slot per coordinator; a second lane's step workspaces and \
                Spark decode execution have no measured schedule yet (#744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            64,
            3,
            "the Qwen4 MoE recipe admits one 64-row decode slot (qwen4moe_*_m64 and 64-row routed programs)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "qwen3_5",
        decode_lanes: LaneSupport::One {
            reason: "dense Qwen runs RTX-only: no Spark round trip for a second lane to hide (#744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            64,
            7,
            "dense Qwen coordinator decode programs cover 64 rows (missing qwen35/qwen38 *_m128 export)",
        ),
        spark_decode: None,
    },
    FamilyPolicy {
        id: "lfm3",
        decode_lanes: LaneSupport::One {
            reason: "RTX-resident dense LFM3 has no remote FFN latency to cover with a second decode lane (#199)",
        },
        decode_rows: DecodeRowSupport {
            single_gpu_max: 128,
            multi_gpu_max: 64,
            native_draft_block: 15,
            missing_single_gpu: "LFM3 compiled verify/decode programs cover at most 128 rows",
            missing_multi_gpu: "LFM3 on two RTX serves without a drafter, so at most 64 decode rows apply",
        },
        spark_decode: None,
    },
    FamilyPolicy {
        id: "step5",
        decode_lanes: LaneSupport::One {
            reason: "a second lane needs its own decode link, separate from the shared prefill link; low priority (#744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            64,
            3,
            "Step-5 decode runtime currently caps verify rows at 64 (pending Step-5 port, #2184)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "kimi_k3",
        decode_lanes: LaneSupport::One {
            reason: "large experts and dense core: compute-heavy Spark waves leave little round trip to hide (predicted loss, #744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            15,
            "Kimi coordinator decode programs cover at most 128 rows",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "muse_glimmer",
        decode_lanes: LaneSupport::One { reason: "RTX-only dense decoder has no remote expert latency to overlap (#1070)" },
        decode_rows: DecodeRowSupport::fixed(128, 15, "Muse-Glimmer verifies up to 128 rows"),
        spark_decode: None,
    },
    FamilyPolicy {
        id: "muse_spark",
        decode_lanes: LaneSupport::One {
            reason: "new family on the shared lane structure; a second lane waits for a measured two-lane A/B (#744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "Muse Spark decode runtime caps verify rows at 128 (missing wider decode admission)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "ergo",
        decode_lanes: LaneSupport::One {
            reason: "initial single-lane decode execution before two-lane measurement",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "Ergo decode programs cover up to 128 rows (missing ergo_*_m256 export)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "mistral_large4",
        decode_lanes: LaneSupport::One {
            reason: "one lane until a two-lane A/B wins: top-4 of 128 wide (6144) experts makes each Spark \
                decode wave short beside the 72-layer MLA core, little round trip to hide (predicted, #744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "Mistral Large 4 coordinator decode programs cover up to 128 rows (ml4*_m128 / ml42_*_m128; missing ml4*_m256 export)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "minimax_m3",
        decode_lanes: LaneSupport::One {
            reason: "decode shares the one Spark link with every prefill wave: a second lane needs its own decode link, decode \
                workspaces and drafter scratch, and no two-lane A/B exists yet (#744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "MiniMax coordinator decode programs cover up to 128 rows (minimax_*_decode_m128; missing _m256 export)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "inkling2",
        decode_lanes: LaneSupport::One {
            reason: "decode shares the one Spark link with every prefill wave; a second lane needs its own decode \
                link, decode workspaces and drafter scratch, and no two-lane A/B exists yet (#1930)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "Inkling 2 coordinator decode programs cover 128 rows (missing inkling2_*_m256 export)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "inkling2_mini",
        decode_lanes: LaneSupport::One {
            reason: "Inkling 2 Mini serves TP1 locally on one RTX GPU with one decode lane (#2701)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "Inkling 2 Mini coordinator decode programs cover 128 rows (missing inkling2_mini_*_m256 export)",
        ),
        spark_decode: None,
    },
    FamilyPolicy {
        id: "hy4_flash",
        decode_lanes: LaneSupport::One {
            reason: "Hy4-flash serving starts on one decode lane; a second lane waits for a measured two-lane A/B (#2478)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "Hy4-flash split-K decode exports cover at most 128 rows (missing hy4f*_m256)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "hy4",
        decode_lanes: LaneSupport::One {
            reason: "Hy4 serving starts on one decode lane; a second lane waits for a measured two-lane A/B (#2550, #744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "Hy4 split-K decode exports cover at most 128 rows per step (missing hy4*_m256)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "ernie55_flash",
        decode_lanes: LaneSupport::One {
            reason: "ERNIE 5.5 Flash starts on one decode lane like its Hy4-flash template; a second lane waits for a measured A/B",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            7,
            "ERNIE 5.5 Flash decode programs cover up to 128 verify rows (ernie55f*_m128; missing ernie55f*_m256)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "ling3",
        decode_lanes: LaneSupport::One {
            reason: "the ling3 engine (#506) starts with one decode lane; a second lane needs its own KDA \
                state lanes, workspaces and a two-lane A/B (#744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            3,
            "ling3 decode programs cover up to 128 rows (missing ling3_*_m256 export, #503)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "ling33",
        decode_lanes: LaneSupport::One {
            reason: "Ling-3.3-flash starts with one decode lane like Ling-3.2-flash; a second lane needs its own KDA \
                state lanes, workspaces and a two-lane A/B (#1398, #744)",
        },
        // Its drafter proposes 5 tokens a step (`dspark_config.block_size`).
        decode_rows: DecodeRowSupport::fixed(
            128,
            5,
            "Ling-3.3-flash decode programs cover up to 128 rows (missing ling33_*_m256 export)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "nemochonk",
        decode_lanes: LaneSupport::One {
            reason: "NemoChonk starts on one decode lane; a second lane needs its own GDP state lanes, \
                workspaces and a two-lane A/B (#962, #744)",
        },
        decode_rows: DecodeRowSupport::fixed(
            128,
            3,
            "NemoChonk decode programs cover up to 128 rows (native MTP depth 3, #962)",
        ),
        spark_decode: Some(SparkDecode { rows: 64 }),
    },
    FamilyPolicy {
        id: "dflash2",
        decode_lanes: ONE_DRAFTER,
        decode_rows: DRAFTER_SUPPORT,
        spark_decode: None,
    },
    FamilyPolicy {
        id: "dspark",
        decode_lanes: ONE_DRAFTER,
        decode_rows: DRAFTER_SUPPORT,
        spark_decode: None,
    },
];

pub fn family_policy(id: &str) -> Option<&'static FamilyPolicy> {
    FAMILY_POLICIES.iter().find(|entry| entry.id == id)
}
