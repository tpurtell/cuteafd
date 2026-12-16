use crate::shared::token_io::ScoreRows;
use anyhow::{ensure, Result};
use cuteafd_api::openai::{NativeConstraint, NativeFailure};
use cuteafd_ffi::{NativeLibrary, CuteafdXGrammarCompiler, CuteafdXGrammarGrammar,
    CuteafdXGrammarMatcher, CUTEAFD_XGRAMMAR_STRUCTURAL_TAG};
use std::{collections::{HashMap, VecDeque}, path::PathBuf, sync::Arc};

/// The tokenizer's stop token, the only stop id the grammar compiler is given.
const STOP_TOKEN: u32 = 1;

pub struct Compiler<'a> {
    library: &'a NativeLibrary,
    tokenizer: PathBuf,
    vocab: usize,
    /// Every stop id the grammar accepts where it may end.
    stops: Vec<u32>,
    compiler: Option<CuteafdXGrammarCompiler<'a>>,
    grammars: HashMap<NativeConstraint, Arc<CuteafdXGrammarGrammar<'a>>>,
    order: VecDeque<NativeConstraint>,
}
impl<'a> Compiler<'a> {
    /// A compiler for a DeepSeek tokenizer: `vocab` logits per row, stop id 1.
    pub fn new(library: &'a NativeLibrary, tokenizer: PathBuf, vocab: usize) -> Self {
        Self::with_vocab(library, tokenizer, vocab, vec![STOP_TOKEN])
    }

    /// A compiler for another tokenizer: `vocab` logits per row and its stop ids.
    pub fn with_vocab(library: &'a NativeLibrary, tokenizer: PathBuf, vocab: usize, stops: Vec<u32>) -> Self {
        Self { library, tokenizer, vocab, stops, compiler: None, grammars: HashMap::new(), order: VecDeque::new() }
    }
    pub fn matcher(&mut self, spec: &NativeConstraint) -> Result<State<'a>> {
        if self.compiler.is_none() {
            let stops: Vec<i32> = self.stops.iter().map(|&s| s as i32).collect();
            let tokenizer = grammar_tokenizer_json(&self.tokenizer)?;
            self.compiler = Some(self.library.xgrammar_compiler_json(&tokenizer, self.vocab, &stops)?);
        }
        let grammar = if let Some(grammar) = self.grammars.get(spec) { grammar.clone() } else {
            let grammar = Arc::new(self.compiler.as_ref().unwrap().compile(
                CUTEAFD_XGRAMMAR_STRUCTURAL_TAG, Some(&spec.0), true)
                .map_err(|error| NativeFailure::BadRequest(format!("{error:#}")))?);
            if self.grammars.len() == 64 {
                if let Some(old) = self.order.pop_front() { self.grammars.remove(&old); }
            }
            self.grammars.insert(spec.clone(), grammar.clone());
            grammar
        };
        self.order.retain(|key| key != spec);
        self.order.push_back(spec.clone());
        Ok(State { matcher: grammar.matcher()?, mask: vec![0; self.vocab.div_ceil(32)], stops: self.stops.clone(),
            terminated: false })
    }
}

fn grammar_tokenizer_json(tokenizer: &std::path::Path) -> Result<String> {
    if tokenizer.file_name().is_some_and(|name| name == "tokenizer.json") {
        let snapshot = tokenizer.parent().ok_or_else(|| anyhow::anyhow!("grammar tokenizer has no parent"))?;
        cuteafd_loader_io::cached_tokenizer(snapshot)?.grammar_tokenizer_json()
    } else {
        cuteafd_loader_io::LoadedTokenizer::from_file(tokenizer)?.grammar_tokenizer_json()
    }
}

/// Collect one mask per row, honouring each row's `needs_mask`.
///
/// `fill` reuses a single word buffer across rows, exactly like the XGrammar
/// matcher's own mask, so a row that needs no mask must be recorded as `None`
/// rather than inheriting the previous row's bits. Keeping that decision in one
/// place is what makes it testable without a compiled grammar.
fn collect_row_masks<F>(rows: usize, words: usize,
    mut fill: F,
) -> Result<Vec<Option<Vec<u32>>>>
where
    F: FnMut(usize, &mut [u32]) -> Result<bool>,
{
    let mut buffer = vec![0u32; words];
    let mut collected = Vec::with_capacity(rows);
    for index in 0..rows {
        let needs_mask = fill(index, &mut buffer)?;
        collected.push(needs_mask.then(|| buffer.clone()));
    }
    Ok(collected)
}

pub struct State<'a> {
    matcher: CuteafdXGrammarMatcher<'a>,
    mask: Vec<u32>,
    stops: Vec<u32>,
    /// The grammar accepted one of its stop tokens. XGrammar then refuses
    /// every further mask and token, so the request ends here: callers finish
    /// it (`terminated`), and any mask asked for meanwhile admits only stops.
    terminated: bool,
}
impl State<'_> {
    /// True once the grammar accepted a stop token: the request is complete.
    pub fn terminated(&self) -> bool {
        self.terminated
    }
    /// A mask that admits only the grammar's stop tokens.
    fn stop_only(&self) -> Vec<u32> {
        let mut mask = vec![0u32; self.mask.len()];
        for &stop in &self.stops {
            if let Some(word) = mask.get_mut(stop as usize / 32) {
                *word |= 1 << (stop % 32);
            }
        }
        mask
    }
    pub fn mask(&mut self) -> Result<Option<&[u32]>> {
        if self.terminated {
            self.mask = self.stop_only();
            return Ok(Some(&self.mask));
        }
        Ok(if self.matcher.fill_bitmask(&mut self.mask)? { Some(&self.mask) } else { None })
    }
    /// Commits an emitted token. Accepting a stop token terminates the grammar;
    /// a further stop is a no-op, any other token after it is an error.
    pub fn accept(&mut self, token: u32) -> Result<()> {
        if self.terminated {
            ensure!(self.stops.contains(&token), "token {token} after the request grammar ended");
            return Ok(());
        }
        ensure!(self.matcher.accept_token(token)?, "emitted token violates request grammar");
        self.terminated = self.stops.contains(&token);
        Ok(())
    }
    /// Keep the drafts the grammar accepts, stopping at the first it rejects.
    ///
    /// A grammar whose root could end here (`is_completed`) may still accept
    /// more tokens: free text around tool-call tags is always completable. So
    /// completion alone must not end the proposal, or every tool-enabled request
    /// loses speculation for all of its free text. When only the stop token is
    /// legal, the next non-stop draft is rejected here anyway. A stop-token draft
    /// (any of the compiler's stops) is never verified; the target emits the
    /// stop token itself.
    ///
    /// Drafts only speed decoding up: a grammar error here keeps the anchor
    /// alone instead of failing the request (or, worse, its whole batch).
    pub fn truncate_proposal(&self, input: &mut Vec<u32>) -> Result<()> {
        if self.terminated {
            input.truncate(1);
            return Ok(());
        }
        let kept = (|| -> Result<usize> {
            let mut branch = self.matcher.fork()?;
            for index in 1..input.len() {
                if self.stops.contains(&input[index]) || !branch.accept_token(input[index])? {
                    return Ok(index);
                }
            }
            Ok(input.len())
        })();
        input.truncate(kept.unwrap_or_else(|error| {
            tracing::warn!("grammar draft check failed, verifying the anchor alone: {error:#}");
            1
        }));
        Ok(())
    }
    /// The first `rows` masks along a verification round's hypothetical
    /// prefix: row 0 is the mask *before* any draft is accepted; row
    /// `index > 0` first accepts `input[index]` into a private fork. A
    /// terminated grammar (its anchor was a stop) admits only stops.
    fn branch_masks(&self, input: &[u32], rows: usize) -> Result<Vec<Option<Vec<u32>>>> {
        ensure!(!input.is_empty(), "grammar mask request has no emitted anchor");
        ensure!(rows <= input.len(), "grammar mask row is outside the verification round");
        if self.terminated {
            return Ok(vec![Some(self.stop_only()); rows]);
        }
        let mut branch = self.matcher.fork()?;
        collect_row_masks(rows, self.mask.len(), |index, mask| {
            // The authoritative state already contains input[0], the emitted
            // anchor. Each later row follows the preceding legal draft token.
            if index > 0 {
                ensure!(!self.stops.contains(&input[index]), "stop token in verification draft");
                ensure!(branch.accept_token(input[index])?, "illegal verification draft token");
            }
            branch.fill_bitmask(mask)
        })
    }
    /// The packed grammar mask of **one** row of a verification round, or
    /// `None` when the grammar allows every token at that row.
    ///
    /// Rows up to and including `row` are accepted into a private fork. Used to
    /// validate a device-selected masked row at retention time, where only the
    /// accepted frontier's mask is needed.
    pub fn prepare_verification_mask_row(&self, input: &[u32],
        row: usize,
    ) -> Result<Option<Vec<u32>>> {
        ensure!(row < input.len(), "grammar mask row is outside the verification round");
        Ok(self.branch_masks(input, row + 1)?.pop().flatten())
    }
    /// The packed grammar mask of every row of a verification round, in row
    /// order, or `None` for a row that needs no mask.
    ///
    /// Row 0 is the mask *before* any draft is accepted; row `index > 0` first
    /// accepts `input[index]` into a private fork. That is exactly the
    /// hypothetical-prefix mask `select_verification` uses, so the device reader
    /// produces the same masked argmax as the CPU.
    ///
    /// A row whose grammar allows every token must report `None`, never the
    /// previous row's bits: the matcher's mask buffer is reused across rows, so
    /// dropping `fill_bitmask`'s return value would silently apply a stale
    /// grammar to that row.
    pub fn prepare_verification_masks(&self, input: &[u32]) -> Result<Vec<Option<Vec<u32>>>> {
        self.branch_masks(input, input.len())
    }
    pub fn select_verification(&self, scores: &ScoreRows, offset: usize, input: &[u32]) -> Result<Vec<u32>> {
        self.prepare_verification_masks(input)?.iter().enumerate()
            .map(|(index, mask)| scores.select(offset + index, mask.as_deref()))
            .collect()
    }
    /// Stochastic twin of [`Self::select_verification`]. The grammar mask is
    /// applied first along the hypothetical draft prefix; the exact sampler then
    /// draws from the masked full-vocabulary row at the absolute emitted-token
    /// position `base_position + index`. The resulting tokens feed the same
    /// sample-and-match verifier, so an accepted draft never biases the target
    /// distribution.
    pub fn select_verification_sampled(
        &self,
        scores: &ScoreRows,
        offset: usize,
        input: &[u32],
        params: cuteafd_core::TargetSamplingParams,
        base_position: u64,
    ) -> Result<Vec<u32>> {
        self.prepare_verification_masks(input)?.iter().enumerate()
            .map(|(index, mask)| scores.sample(offset + index, mask.as_deref(), params, base_position + index as u64))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grammar_input_uses_loaded_tiktoken_without_tokenizer_json() -> Result<()> {
        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_kimi_tokenizer(dir.path());
        let document = grammar_tokenizer_json(&dir.path().join("tokenizer.json"))?;
        let value: serde_json::Value = serde_json::from_str(&document)?;
        assert_eq!(value["model"]["type"], "BPE");
        assert!(value["added_tokens"].as_array().unwrap().iter()
            .any(|token| token["content"] == "<|open|>" && token["id"] == 256));
        assert_eq!(crate::shared::prefix::marker_ids(dir.path(), &["missing", "<|open|>"])?, [256]);
        assert!(!dir.path().join("tokenizer.json").exists());
        Ok(())
    }

    #[test]
    fn native_grammar_accepts_tiktoken_snapshot_when_library_present() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else { return Ok(()); };
        // SAFETY: the library outlives every compiler and matcher in this test.
        let library = unsafe { NativeLibrary::load(path)? };
        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_kimi_tokenizer(dir.path());
        let mut compiler = Compiler::with_vocab(&library, dir.path().join("tokenizer.json"), 512, vec![257]);
        let spec = cuteafd_api::openai::NativeConstraint(serde_json::json!({
            "type":"structural_tag", "format":{"type":"ds41_json_schema", "strict":true, "json_schema":{
                "type":"object","properties":{"x":{"const":"a"}},"required":["x"],"additionalProperties":false
            }}
        }).to_string());
        let mut state = compiler.matcher(&spec)?;
        for byte in br#"{"x":"a"}"# { state.accept(u32::from(*byte))?; }
        assert!(state.matcher.is_completed()?);
        assert!(!dir.path().join("tokenizer.json").exists());
        Ok(())
    }

    #[tokio::test]
    async fn inkling_native_tool_schema_rejects_null_and_enforces_strict_parameters() -> Result<()> {
        use anyhow::Context;
        use cuteafd_api::openai::{self, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use axum::{body::Body, http::Request};
        use serde_json::json;
        use tower::ServiceExt;
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return Ok(());
        };
        // SAFETY: the test retains the native DSO until all compilers/matchers drop.
        let library = unsafe { NativeLibrary::load(path)? };
        let temp = tempfile::tempdir()?;
        let tokenizer = temp.path().join("grammar-tokenizer");
        std::fs::create_dir(&tokenizer)?;
        cuteafd_loader_placement::plan::testing::write_kimi_tokenizer(&tokenizer);
        std::fs::write(temp.path().join("chat_template.jinja"), "{{ messages[0].content }}")?;
        let markers = [(200001, "<|message_model|>"), (200008, "<|content_thinking|>"),
            (200004, "<|content_text|>"), (200049, "<|content_invoke_tool_json|>"),
            (200010, "<|end_message|>"), (200006, "<|content_model_end_sampling|>")];
        let added: serde_json::Map<String, serde_json::Value> = markers.into_iter()
            .map(|(id, content)| (id.to_string(), json!({"content":content}))).collect();
        std::fs::write(temp.path().join("tokenizer_config.json"), json!({"added_tokens_decoder":added}).to_string())?;
        let encoding = Arc::new(openai::chat::inkling2::InklingEncoding::from_snapshot(temp.path())?);
        let mut compiler = Compiler::with_vocab(&library, tokenizer.join("tokenizer.json"), 512, vec![257]);
        for strict_parameters in [false, true] {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
            let profile = ModelProfile::new("inkling-fixture", ModelEncoding::Inkling(encoding.clone()));
            let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
                std::time::Duration::from_secs(25), openai::ConsoleHub::disabled(), profile);
            let mut function = json!({"name":"lookup", "strict":true});
            if strict_parameters {
                function["parameters"] = json!({"type":"object", "properties":{"x":{"type":"string", "enum":["a"]}},
                    "required":["x"], "additionalProperties":false});
            }
            let body = json!({"model":"inkling-fixture", "messages":[{"role":"user", "content":"Call lookup"}],
                "tool_choice":"required", "tools":[{"type":"function", "function":function}]});
            let task = tokio::spawn(async move { app.oneshot(Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap() });
            let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv()).await?.context("API did not admit native schema request")?;
            let spec = request.constraint.as_ref().context("required Inkling tool has no native constraint")?;
            assert!(!spec.0.contains("allOf"));
            let wire = |args: &str| format!("<|message_model|>lookup<|content_invoke_tool_json|>{{\"name\":\"lookup\",\"args\":{args}}}<|end_message|>");
            let good = wire(if strict_parameters { r#"{"x":"a"}"# } else { "{}" });
            let mut valid = compiler.matcher(spec)?;
            for byte in good.bytes() { valid.accept(u32::from(byte))?; }
            assert!(valid.matcher.is_completed()?);
            let mut invalid_arguments = vec!["null", "[]"];
            if strict_parameters { invalid_arguments.extend([r#"{"x":"b"}"#, "{}", r#"{"x":"a","extra":true}"#]); }
            for args in invalid_arguments {
                let mut invalid = compiler.matcher(spec)?;
                assert!(wire(args).bytes().any(|byte| invalid.accept(u32::from(byte)).is_err()),
                    "native compiler accepted strict_parameters={strict_parameters} args={args}");
            }
            task.abort();
            let _ = task.await;
        }
        Ok(())
    }

    #[tokio::test]
    async fn kimi_xtml_constraints_use_native_string_tags() {
        use cuteafd_api::openai::{self, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use axum::{body::Body, http::Request};
        use serde_json::json;
        use tower::ServiceExt;
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        // SAFETY: the test retains this native DSO until all matchers are gone.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let temp = tempfile::tempdir().unwrap();
        let mut added = serde_json::Map::new();
        for (id, content) in [(163587,"<|open|>"),(163588,"<|close|>"),(163589,"<|sep|>"),(163586,"<|end_of_msg|>")] {
            added.insert(id.to_string(), json!({"content":content}));
        }
        std::fs::write(temp.path().join("tokenizer_config.json"), json!({"added_tokens_decoder":added}).to_string()).unwrap();
        std::fs::write(temp.path().join("generation_config.json"), json!({"eos_token_id":163586}).to_string()).unwrap();
        let encoding = Arc::new(openai::chat::kimi::KimiEncoding::from_snapshot(temp.path()).unwrap());
        // Byte vocabulary makes every part of an XTML delimiter span tokens.
        let mut vocab = serde_json::Map::new();
        for ch in 32u8..127 { vocab.insert((ch as char).to_string(), json!(ch-32)); }
        vocab.insert("<eos>".into(), json!(95));
        let tokenizer = temp.path().join("tokenizer.json");
        std::fs::write(&tokenizer, json!({"version":"1.0", "added_tokens":[],
            "model":{"type":"WordLevel", "vocab":vocab, "unk_token":"?"}}).to_string()).unwrap();
        for thinking in [false, true] {
            for required in [false, true] {
                let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
                let profile = ModelProfile::new("kimi-fixture", ModelEncoding::Kimi(encoding.clone()));
                let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
                    std::time::Duration::from_secs(25), cuteafd_api::openai::ConsoleHub::disabled(), profile);
                let body = json!({"model":"kimi-fixture", "messages":[{"role":"user","content":"Return JSON"}],
                    "enable_thinking":thinking, "tool_choice":if required {"required"} else {"auto"},
                    "tools":[{"type":"function","function":{"name":"lookup","strict":true,
                        "parameters":{"type":"object","properties":{"x":{"const":"a"}},"required":["x"],"additionalProperties":false}}}],
                    "response_format":{"type":"json_object"}});
                let task = tokio::spawn(async move { app.oneshot(Request::post("/v1/chat/completions")
                    .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap() });
                let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv()).await.unwrap().unwrap();
                let mut compiler = Compiler::with_vocab(&library, tokenizer.clone(), 96, vec![95]);
                let spec = request.constraint.as_ref().unwrap();
                let mut state = compiler.matcher(spec).unwrap();
                let prefix = if thinking {"reason<|close|>think<|sep|><|open|>response<|sep|>"} else {""};
                let wire = if required {
                    format!("{prefix}<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>json type=\"object\"<|sep|>{{\"x\":\"a\"}}<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>")
                } else { format!("{prefix}{{\"ok\":true}}<|close|>response<|sep|><|close|>message<|sep|>") };
                for (at, byte) in wire.bytes().enumerate() {
                    state.accept((byte-32) as u32).unwrap_or_else(|e| panic!("thinking={thinking} required={required} byte {at}: {e:#}"));
                }
                assert!(state.matcher.is_completed().unwrap());
                state.accept(95).unwrap();
                // Optional assisted tools may follow visible response text too.
                let calls = format!("{prefix}I will look it up.<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>json type=\"object\"<|sep|>{{\"x\":\"a\"}}<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>");
                let mut with_response = compiler.matcher(spec).unwrap();
                for byte in calls.bytes() { with_response.accept((byte-32) as u32).unwrap(); }
                assert!(with_response.matcher.is_completed().unwrap());
                with_response.accept(95).unwrap();
                // Schema remains active after the entire multi-token reasoning gate.
                let mut invalid = compiler.matcher(spec).unwrap();
                let bad = if required { wire.replace("\"a\"", "\"b\"") }
                    else { wire.replace("{\"ok\":true}", "not-json") };
                assert!(bad.bytes().any(|byte| invalid.accept((byte-32) as u32).is_err()));
                task.abort();
                let _ = task.await;
            }
        }
    }

    /// Muse's recipient turn under constraint, through the API's own request
    /// path and the checkpoint tokenizer: reasoning, commentary, a strict atem
    /// call (required) or a JSON answer, the stop token at completion, and the
    /// schema still enforced. Skips without the library or the snapshot.
    #[tokio::test]
    async fn muse_atem_constraints_drive_the_recipient_turn() {
        use cuteafd_api::openai::{self, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use axum::{body::Body, http::Request};
        use serde_json::json;
        use tower::ServiceExt;
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        let snapshots = std::path::Path::new(
            "/mnt/sparknest/hf-home/hub/models--meta-models--Muse-Spark-Open-816B-A42B/snapshots");
        let Some(Ok(snapshot)) = std::fs::read_dir(snapshots).ok().and_then(|mut entries| entries.next()) else {
            eprintln!("skipping: Muse snapshot absent");
            return;
        };
        let snapshot = snapshot.path();
        // SAFETY: the test retains this native DSO until all matchers are gone.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let encoding = Arc::new(openai::chat::muse::MuseEncoding::from_snapshot(&snapshot).unwrap());
        let tokenizer = cuteafd_loader_io::cached_tokenizer(&snapshot).unwrap();
        let encode = |text: &str| tokenizer.encode_ids(text).unwrap();
        for required in [false, true] {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
            let profile = ModelProfile::new("muse-fixture", ModelEncoding::Muse(encoding.clone()));
            let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
                std::time::Duration::from_secs(25), cuteafd_api::openai::ConsoleHub::disabled(), profile);
            let body = json!({"model":"muse-fixture", "messages":[{"role":"user","content":"Weather? Answer in JSON."}],
                "tool_choice":if required {"required"} else {"auto"},
                "tools":[{"type":"function","function":{"name":"get_weather","strict":true,
                    "parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer","maximum":7}},
                        "required":["city","days"],"additionalProperties":false}}}],
                "response_format":{"type":"json_object"}});
            let task = tokio::spawn(async move { app.oneshot(Request::post("/v1/chat/completions")
                .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap() });
            let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv()).await.unwrap().unwrap();
            let mut compiler = Compiler::with_vocab(&library, snapshot.join("tokenizer.json"), 202048,
                encoding.tokens().eos.clone());
            let spec = request.constraint.as_ref().unwrap();
            let lead = " to=self<|message|>Think about it.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|><|start|>assistant";
            let call = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                <atem:parameter name=\"city\">台北</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n\
                </atem:invoke>\n</atem:function_calls>";
            let answer = " to=user<|message|>{\"ok\": true}";
            let mut run = |text: &str| -> Result<bool> {
                let mut state = compiler.matcher(spec)?;
                for token in encode(text) { if state.accept(token).is_err() { return Ok(false); } }
                let done = state.matcher.is_completed()?;
                if done { state.accept(200_008)?; }
                Ok(done)
            };
            assert!(run(&format!("{lead}{call}")).unwrap(), "required={required}: the call completes");
            assert_eq!(run(&format!("{lead}{answer}")).unwrap(), !required, "required={required}: a JSON answer");
            assert!(!run(&format!("{lead}{}", call.replace(">3<", ">9<"))).unwrap(), "schema maximum enforced");
            assert!(!run(&format!("{lead}{}", call.replace(">3<", ">three<"))).unwrap(), "integer type enforced");
            assert!(!run(&format!("{lead} to=user<|message|>not json")).unwrap(), "response format enforced");
            assert!(!run(&format!(" to=get_weather<|message|>{call}")).unwrap(), "reasoning comes first");
            task.abort();
            let _ = task.await;
        }
    }

    /// CPU constrained decoding uses the actual checkpoint tokenizer and native
    /// matcher mask. Every emitted call round-trips through the API's parser
    /// and validator, including required/named/parallel and triggered tools.
    #[tokio::test]
    async fn minimax_native_constraints_round_trip_schema_arguments() {
        use cuteafd_api::openai::{self, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use axum::{body::Body, http::Request};
        use serde_json::{json, Value};
        use tower::ServiceExt;
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else { return };
        let snapshot = std::path::Path::new("/mnt/sparknest/hf-home/hub/models--MiniMaxAI--MiniMax-M3.1-Flash/snapshots/54e4e69dfc452b1e94a426c24a4fdeeaa8e3ad5e");
        if !snapshot.exists() { return; }
        // SAFETY: the native DSO outlives its compiler, grammars and matchers.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let encoding = Arc::new(openai::chat::minimax::MiniMaxEncoding::from_snapshot(snapshot).unwrap());
        let tokenizer = cuteafd_loader_io::cached_tokenizer(snapshot).unwrap();
        let n = "]<]minimax[>[";
        let args = json!({"s":"001", "i":3, "f":1.25, "b":true, "cfg":{"code":"002"}, "rows":[1,2], "union":"007"});
        let schema = json!({"type":"object", "properties":{
            "s":{"type":"string"}, "i":{"anyOf":[{"type":"integer","maximum":7},{"type":"null"}]}, "f":{"type":"number"},
            "b":{"type":"boolean"}, "cfg":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"],"additionalProperties":false},
            "rows":{"type":"array","items":{"type":"integer"}}, "union":{"type":["string","integer"]},
            "nil":{"type":"null"}}, "required":["s","i","f","b","cfg","rows","union"],"additionalProperties":false});
        let xml = format!("{n}<s>001{n}</s>{n}<i>3{n}</i>{n}<f>1.25{n}</f>{n}<b>true{n}</b>{n}<cfg>{n}<code>002{n}</code>{n}</cfg>{n}<rows>{n}<item>1{n}</item>{n}<item>2{n}</item>{n}</rows>{n}<union>007{n}</union>");
        for (choice, assisted, parallel, reasoning) in [
            (json!("required"), false, false, "<mm:think>Plan</mm:think>"),
            (json!({"type":"function","function":{"name":"lookup"}}), false, false, ""),
            (json!("auto"), true, true, "</mm:think>Checking."),
        ] {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
            let profile = ModelProfile::new("minimax-native", ModelEncoding::MiniMax(encoding.clone()));
            let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(Value::Null)),
                std::time::Duration::from_secs(25), openai::ConsoleHub::disabled(), profile);
            let body = json!({"model":"minimax-native","messages":[{"role":"user","content":"Look it up"}],
                "tool_choice":choice,"tool_decoding_assistance":assisted,"parallel_tool_calls":parallel,
                "tools":[{"type":"function","function":{"name":"lookup","strict":true,"parameters":schema}}]});
            let task = tokio::spawn(async move { app.oneshot(Request::post("/v1/chat/completions")
                .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap() });
            let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv()).await.unwrap().unwrap();
            let spec = request.constraint.as_ref().unwrap();
            assert!(spec.0.contains("minimax_tool_schema") && !spec.0.contains("style"));
            let invoke = format!("{n}<invoke name=\"lookup\">{xml}{n}</invoke>");
            let calls = if parallel { format!("{invoke}\n{invoke}") } else { invoke };
            let wire = format!("{reasoning}{n}<tool_call>\n{calls}\n{n}</tool_call>");
            let mut compiler = Compiler::with_vocab(&library, snapshot.join("tokenizer.json"), 200064, vec![200020]);
            let mut state = compiler.matcher(spec).unwrap();
            let mut generated = Vec::new();
            // Deterministic candidate logits: prefer the reference token if legal,
            // otherwise fail. This exercises exactly the serving mask/commit path.
            for token in tokenizer.encode_ids(&wire).unwrap() {
                if let Some(mask) = state.mask().unwrap() {
                    assert_ne!(mask[token as usize / 32] & (1 << (token % 32)), 0, "masked reference token {token}");
                }
                state.accept(token).unwrap();
                generated.push(token);
            }
            assert!(state.matcher.is_completed().unwrap());
            state.accept(200020).unwrap();
            let decoded = tokenizer.decode_ids(&generated, false).unwrap().text;
            assert_eq!(decoded, wire);
            let mut invalid = compiler.matcher(spec).unwrap();
            assert!(tokenizer.encode_ids(&wire.replace("<i>3", "<i>9")).unwrap().into_iter().any(|id| invalid.accept(id).is_err()));
            let mut wrong_name = compiler.matcher(spec).unwrap();
            assert!(tokenizer.encode_ids(&wire.replace("name=\"lookup\"", "name=\"other\"")).unwrap().into_iter().any(|id| wrong_name.accept(id).is_err()));
            request.events.send(Ok(openai::InferenceChunk::Ready { system_fingerprint:None,
                prompt_usage:openai::PromptUsage {prompt_tokens:10,prompt_cache_hit_tokens:0} })).unwrap();
            for ch in decoded.chars() {
                request.events.send(Ok(openai::InferenceChunk::Text {content:ch.to_string(),content_tokens:1})).unwrap();
            }
            request.events.send(Ok(openai::InferenceChunk::Finish {finish_reason:openai::InferenceFinishReason::Stop})).unwrap();
            let response = task.await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(status, axum::http::StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
            let result: Value = serde_json::from_slice(&bytes).unwrap();
            let calls = result["choices"][0]["message"]["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), if parallel {2} else {1});
            for call in calls {
                let value: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
                assert_eq!(value, args);
                // HTTP success already passed the API strict JSON-schema validator.
            }
        }
    }

    /// Mistral: optional token-delimited `[THINK]` block, then an answer or back-to-back
    /// `[TOOL_CALLS]NAME[ARGS]{json}` calls closed by the JSON object, compiled natively.
    #[tokio::test]
    async fn mistral_constraints_compile_and_enforce_calls_natively() {
        use cuteafd_api::openai::{self, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use axum::{body::Body, http::Request};
        use serde_json::json;
        use tower::ServiceExt;
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        // SAFETY: the test retains this native DSO until all matchers are gone.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let temp = tempfile::tempdir().unwrap();
        // Byte vocabulary (ids 0..95 for ASCII 32..126) plus the Mistral control tokens.
        let specials = [(95, "</s>"), (96, "[THINK]"), (97, "[/THINK]"), (98, "[TOOL_CALLS]"), (99, "[ARGS]"),
            (100, "[INST]"), (101, "[/INST]"), (102, "[AVAILABLE_TOOLS]"), (103, "[/AVAILABLE_TOOLS]"),
            (104, "[TOOL_RESULTS]"), (105, "[/TOOL_RESULTS]"), (106, "[SYSTEM_PROMPT]"), (107, "[/SYSTEM_PROMPT]"),
            (108, "[MODEL_SETTINGS]"), (109, "[/MODEL_SETTINGS]"), (110, "<s>")];
        let mut vocab = serde_json::Map::new();
        for ch in 32u8..127 { vocab.insert((ch as char).to_string(), json!(ch - 32)); }
        let added: Vec<_> = specials.iter().map(|(id, content)| json!({"id": id, "content": content, "special": true,
            "single_word": false, "lstrip": false, "rstrip": false, "normalized": false})).collect();
        let tokenizer = temp.path().join("tokenizer.json");
        std::fs::write(&tokenizer, json!({"version":"1.0", "added_tokens": added,
            "model":{"type":"WordLevel", "vocab":vocab, "unk_token":"?"}}).to_string()).unwrap();
        std::fs::write(temp.path().join("tokenizer_config.json"), json!({"bos_token":"<s>","eos_token":"</s>"}).to_string()).unwrap();
        std::fs::write(temp.path().join("generation_config.json"), json!({"eos_token_id":95}).to_string()).unwrap();
        std::fs::write(temp.path().join("chat_template.jinja"), cuteafd_api::openai::chat::mistral::TEMPLATE_FOR_TESTS).unwrap();
        let encoding = Arc::new(openai::chat::mistral::MistralEncoding::from_snapshot(temp.path()).unwrap());
        let token = |text: &str| -> Vec<u32> {
            let mut out = Vec::new();
            let mut rest = text;
            while !rest.is_empty() {
                if let Some((id, content)) = specials.iter().find(|(_, content)| rest.starts_with(content)) {
                    out.push(*id); rest = &rest[content.len()..];
                } else {
                    out.push(u32::from(rest.as_bytes()[0] - 32)); rest = &rest[1..];
                }
            }
            out
        };
        for required in [false, true] {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
            let profile = ModelProfile::new("mistral-fixture", ModelEncoding::Mistral(encoding.clone()));
            let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
                std::time::Duration::from_secs(25), cuteafd_api::openai::ConsoleHub::disabled(), profile);
            let body = json!({"model":"mistral-fixture", "messages":[{"role":"user","content":"Look it up"}],
                "tool_choice": if required {"required"} else {"auto"},
                "tools":[{"type":"function","function":{"name":"lookup","strict":true,
                    "parameters":{"type":"object","properties":{"x":{"const":"a"}},"required":["x"],"additionalProperties":false}}}]});
            let task = tokio::spawn(async move { app.oneshot(Request::post("/v1/chat/completions")
                .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap() });
            let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv()).await.unwrap().unwrap();
            assert!(request.prompt.ends_with("[/INST]"), "{}", request.prompt);
            assert!(request.stop_token_ids.contains(&95) && !request.stop_token_ids.contains(&98));
            let mut compiler = Compiler::with_vocab(&library, tokenizer.clone(), 111, vec![95]);
            let spec = request.constraint.as_ref().expect("strict tools are constrained");
            for wire in ["[THINK]plan[/THINK][TOOL_CALLS]lookup[ARGS]{\"x\":\"a\"}[TOOL_CALLS]lookup[ARGS]{\"x\":\"a\"}",
                "[TOOL_CALLS]lookup[ARGS]{\"x\":\"a\"}"] {
                let mut state = compiler.matcher(spec).unwrap();
                for (at, id) in token(wire).into_iter().enumerate() {
                    state.accept(id).unwrap_or_else(|e| panic!("required={required} {wire} token {at}: {e:#}"));
                }
                state.accept(95).unwrap();
                assert!(state.terminated());
            }
            // Arguments stay schema-checked; plain answers only pass when calls are optional.
            let mut invalid = compiler.matcher(spec).unwrap();
            assert!(token("[TOOL_CALLS]lookup[ARGS]{\"x\":\"b\"}").into_iter().any(|id| invalid.accept(id).is_err()));
            let mut plain = compiler.matcher(spec).unwrap();
            let plain_ok = token("[THINK]p[/THINK]Done.").into_iter().all(|id| plain.accept(id).is_ok())
                && plain.accept(95).is_ok();
            assert_eq!(plain_ok, !required);
            task.abort();
            let _ = task.await;
        }
    }

    /// Hy4 & Hy4-flash: every XML structural tag emits its explicit added-token
    /// ID so XGrammar masks out raw `<` / `<t` / `</` / `<a` BPE spellings and
    /// turn-2 re-rendering through `Hy4Encoding` produces 0 token divergence.
    #[tokio::test]
    async fn hy4_native_constraints_enforce_token_ids_and_preserve_turn2_prefix() {
        use axum::{body::Body, http::Request};
        use cuteafd_api::openai::{self, chat::hy4_flash, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use serde_json::{json, Value};
        use tower::ServiceExt;

        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        let snapshots = [
            (
                "hy4-exl3",
                std::path::Path::new("/mnt/sparknest/hf-home/hub/models--wrldsuksgo2mars--Hy4-EXL3-K4-MC/snapshots/67346c4bdee2d8694606b4b4db9a96442e8667b7"),
            ),
            (
                "hy4-flash-exl3",
                std::path::Path::new("/mnt/sparknest/hf-home/hub/models--wrldsuksgo2mars--Hy4-flash-EXL3-K4-MC/snapshots/cc72179113573d751ed3245e3e58d3640694378d"),
            ),
        ];
        if !snapshots.iter().any(|(_, s)| s.exists()) {
            eprintln!("skipping: Hy4 snapshots not present");
            return;
        }
        // SAFETY: the native DSO outlives its compiler, grammars and matchers.
        let library = unsafe { NativeLibrary::load(path).unwrap() };

        let mask_allowed = |mask: &[u32], vocab: usize| -> Vec<u32> {
            let mut ids = Vec::new();
            for (w_idx, &word) in mask.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                for bit in 0..32usize {
                    if (word & (1u32 << bit)) != 0 {
                        let id = w_idx * 32 + bit;
                        if id < vocab {
                            ids.push(id as u32);
                        }
                    }
                }
            }
            ids
        };
        let is_allowed = |mask: &[u32], id: u32| (mask[id as usize / 32] & (1u32 << (id % 32))) != 0;

        let weather_tool = json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        });
        let ping_tool = json!({
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Zero-argument health check.",
                "parameters": {"type": "object", "properties": {}}
            }
        });

        for (label, snapshot) in snapshots {
            if !snapshot.exists() {
                continue;
            }
            let encoding = Arc::new(hy4_flash::Hy4Encoding::from_snapshot(snapshot).unwrap());
            let ids = encoding.tokens().clone();
            assert_eq!(ids.eos, vec![120_025], "{label}");
            assert_eq!(ids.think_close, 120_030, "{label}");
            assert_eq!(ids.tool_calls, [120_035, 120_036], "{label}");
            assert_eq!(ids.tool_call, [120_033, 120_034], "{label}");
            assert_eq!(ids.arg_key, [120_040, 120_041], "{label}");
            assert_eq!(ids.arg_value, [120_042, 120_043], "{label}");

            let tokenizer = cuteafd_loader_io::cached_tokenizer(snapshot).unwrap();
            let vocab = 120_832usize;
            let mut compiler = Compiler::with_vocab(&library, snapshot.join("tokenizer.json"), vocab, ids.eos.clone());

            // Known BPE-split XML prefix tokens in Hy4's tokenizer.
            let bpe_lt = tokenizer.encode_ids("<").unwrap();
            let bpe_lt_t = tokenizer.encode_ids("<t").unwrap();
            let bpe_lt_slash = tokenizer.encode_ids("</").unwrap();
            let bpe_lt_a = tokenizer.encode_ids("<a").unwrap();
            assert_eq!(bpe_lt, vec![27], "{label}");
            assert_eq!(bpe_lt_t, vec![93_936], "{label}");
            assert_eq!(bpe_lt_slash, vec![358], "{label}");
            assert_eq!(bpe_lt_a, vec![24_011], "{label}");

            // Scenario 1: named tool_choice (exact baseline.rs template audit scenario),
            // Scenario 2: parallel required (two calls including a zero-arg call),
            // Scenario 3: auto + tool_decoding_assistance (prose + tool call),
            // Scenario 4: no_think + required.
            let scenarios = [
                (
                    "named-thinking",
                    json!({
                        "model": label,
                        "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the get_weather tool."}],
                        "tools": [weather_tool.clone()],
                        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                        "parallel_tool_calls": false,
                        "thinking": {"type": "enabled"},
                        "reasoning_effort": "low"
                    }),
                    "I should call get_weather for Paris.</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource><arg_key:opensource>unit</arg_key:opensource><arg_value:opensource>celsius</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
                    true,
                    false,
                    true,
                ),
                (
                    "parallel-required",
                    json!({
                        "model": label,
                        "messages": [{"role": "user", "content": "Check Paris weather and ping."}],
                        "tools": [weather_tool.clone(), ping_tool.clone()],
                        "tool_choice": "required",
                        "parallel_tool_calls": true,
                        "thinking": {"type": "enabled"},
                        "reasoning_effort": "high"
                    }),
                    "Calling both tools.</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource><tool_call:opensource>ping</tool_call:opensource></tool_calls:opensource>",
                    true,
                    true,
                    true,
                ),
                (
                    "auto-assisted",
                    json!({
                        "model": label,
                        "messages": [{"role": "user", "content": "Check Paris weather."}],
                        "tools": [weather_tool.clone()],
                        "tool_choice": "auto",
                        "parallel_tool_calls": false,
                        "tool_decoding_assistance": true,
                        "thinking": {"type": "enabled"},
                        "reasoning_effort": "high"
                    }),
                    "Need weather.</think:opensource>Checking now.<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
                    false,
                    false,
                    true,
                ),
                (
                    "no-think-required",
                    json!({
                        "model": label,
                        "messages": [{"role": "user", "content": "Weather in Paris?"}],
                        "tools": [weather_tool.clone()],
                        "tool_choice": "required",
                        "parallel_tool_calls": false,
                        "thinking": {"type": "disabled"}
                    }),
                    "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
                    true,
                    false,
                    false,
                ),
            ];

            for (case, req_body, wire, required, parallel, thinking) in scenarios {
                let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
                let profile = ModelProfile::new(label, ModelEncoding::Hy4Flash(encoding.clone()));
                let app = openai::router_for_model(
                    tx,
                    NativeLimits::default(),
                    Arc::new(std::sync::Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(25),
                    openai::ConsoleHub::disabled(),
                    profile,
                );
                let body_str = req_body.to_string();
                let task = tokio::spawn(async move {
                    app.oneshot(
                        Request::post("/v1/chat/completions")
                            .header("content-type", "application/json")
                            .body(Body::from(body_str))
                            .unwrap(),
                    )
                    .await
                    .unwrap()
                });
                let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv())
                    .await
                    .unwrap()
                    .unwrap();
                let spec = request.constraint.as_ref().expect("Hy4 request must be constrained");
                let mut state = compiler.matcher(spec).unwrap();
                let turn1_prompt_ids = tokenizer.encode_ids(&request.prompt).unwrap();
                let wire_ids = tokenizer.encode_ids(wire).unwrap();

                let mut prev: Option<u32> = None;
                let mut in_calls = false;
                for &tok in &wire_ids {
                    let mask = state.mask().unwrap().map(|m| m.to_vec());
                    if let Some(ref m) = mask {
                        assert!(is_allowed(m, tok), "{label}/{case}: token {tok} was masked out");
                    }
                    // Verify exact token-only masks at every structural XML tag boundary.
                    if required && ((thinking && prev == Some(ids.think_close)) || (!thinking && prev.is_none())) {
                        let m = mask.as_deref().expect("required tool_calls open must mask");
                        assert_eq!(
                            mask_allowed(m, vocab),
                            vec![ids.tool_calls[0]],
                            "{label}/{case}: right after </think:opensource>, ONLY 120035 may be allowed (not '<'=27 or '<t'=93936)"
                        );
                        assert!(!is_allowed(m, 27) && !is_allowed(m, 93_936));
                    }
                    if !required && prev == Some(ids.think_close) {
                        let m = mask.as_deref().expect("auto triggered mode excludes stray tool tokens");
                        assert!(is_allowed(m, ids.tool_calls[0]), "{label}/{case}: 120035 must be allowed in auto mode");
                        assert!(!is_allowed(m, ids.tool_call[0]), "{label}/{case}: stray 120033 must be excluded outside <tool_calls:opensource>");
                    }
                    if prev == Some(ids.tool_calls[0]) {
                        let m = mask.as_deref().expect("tool_call open must mask");
                        assert_eq!(mask_allowed(m, vocab), vec![ids.tool_call[0]], "{label}/{case}: only 120033 after 120035");
                    }
                    if prev == Some(ids.arg_key[1]) {
                        let m = mask.as_deref().expect("arg_value open must mask");
                        assert_eq!(mask_allowed(m, vocab), vec![ids.arg_value[0]], "{label}/{case}: only 120042 after 120041");
                    }
                    if prev == Some(ids.arg_value[1]) {
                        let m = mask.as_deref().expect("post arg_value must mask");
                        assert_eq!(
                            mask_allowed(m, vocab),
                            vec![ids.tool_call[1], ids.arg_key[0]],
                            "{label}/{case}: only 120034 or 120040 after 120043"
                        );
                    }
                    if prev == Some(ids.tool_call[1]) {
                        let m = mask.as_deref().expect("post tool_call must mask");
                        let expected = if parallel {
                            vec![ids.tool_call[0], ids.tool_calls[1]]
                        } else {
                            vec![ids.tool_calls[1]]
                        };
                        assert_eq!(mask_allowed(m, vocab), expected, "{label}/{case}: post 120034 mask");
                    }
                    if in_calls {
                        if let Some(ref m) = mask {
                            assert!(!is_allowed(m, 27), "{label}/{case}: raw '<'(27) must never be allowed inside <tool_calls:opensource> (before tok={tok})");
                            assert!(!is_allowed(m, 358), "{label}/{case}: raw '</'(358) must never be allowed inside <tool_calls:opensource>");
                            assert!(!is_allowed(m, 24_011), "{label}/{case}: raw '<a'(24011) must never be allowed inside <tool_calls:opensource>");
                            assert!(!is_allowed(m, 93_936), "{label}/{case}: raw '<t'(93936) must never be allowed inside <tool_calls:opensource>");
                        }
                    }

                    state.accept(tok).unwrap();
                    if tok == ids.tool_calls[0] {
                        in_calls = true;
                    }
                    prev = Some(tok);
                }

                assert!(state.matcher.is_completed().unwrap(), "{label}/{case}: grammar should be completed");
                let eos_mask = state.mask().unwrap().expect("completed grammar masks to EOS");
                assert_eq!(mask_allowed(eos_mask, vocab), ids.eos, "{label}/{case}: only EOS after 120036");
                state.accept(ids.eos[0]).unwrap();
                assert!(state.terminated());

                // Replay decoded text through the real API response pipeline and verify Turn-2 re-render matches token-for-token.
                let decoded = tokenizer.decode_ids(&wire_ids, false).unwrap().text;
                assert_eq!(decoded, wire, "{label}/{case}");
                request
                    .events
                    .send(Ok(openai::InferenceChunk::Ready {
                        system_fingerprint: None,
                        prompt_usage: openai::PromptUsage {
                            prompt_tokens: turn1_prompt_ids.len(),
                            prompt_cache_hit_tokens: 0,
                        },
                    }))
                    .unwrap();
                for ch in decoded.chars() {
                    request
                        .events
                        .send(Ok(openai::InferenceChunk::Text {
                            content: ch.to_string(),
                            content_tokens: 1,
                        }))
                        .unwrap();
                }
                request
                    .events
                    .send(Ok(openai::InferenceChunk::Finish {
                        finish_reason: openai::InferenceFinishReason::Stop,
                    }))
                    .unwrap();

                let response = task.await.unwrap();
                assert_eq!(response.status(), axum::http::StatusCode::OK);
                let resp_bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                let resp_json: Value = serde_json::from_slice(&resp_bytes).unwrap();
                let msg = &resp_json["choices"][0]["message"];
                let parsed_calls = msg["tool_calls"].as_array().expect("parsed tool_calls");
                assert_eq!(parsed_calls.len(), if parallel { 2 } else { 1 }, "{label}/{case}");

                // Build Turn-2 history exactly as baseline.rs does and re-render via Hy4Encoding.
                let mut turn2_messages = req_body["messages"].as_array().unwrap().clone();
                turn2_messages.push(json!({
                    "role": "assistant",
                    "content": msg["content"].as_str().unwrap_or(""),
                    "reasoning_content": msg["reasoning_content"].as_str().unwrap_or(""),
                    "tool_calls": parsed_calls,
                }));
                for call in parsed_calls {
                    turn2_messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": "{\"ok\": true}"
                    }));
                }
                let mut turn2_body = req_body.clone();
                turn2_body["messages"] = Value::Array(turn2_messages);
                let tool_names: Vec<String> = req_body["tools"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| t["function"]["name"].as_str().unwrap().to_owned())
                    .collect();
                let turn2_prompt = encoding
                    .render(&turn2_body, &hy4_flash::Hy4PromptOptions { tool_names })
                    .unwrap();
                let turn2_ids = tokenizer.encode_ids(&turn2_prompt).unwrap();

                let mut turn1_full = turn1_prompt_ids.clone();
                turn1_full.extend_from_slice(&wire_ids);
                turn1_full.push(ids.eos[0]);
                let common = turn1_full.iter().zip(&turn2_ids).take_while(|(a, b)| a == b).count();
                assert_eq!(
                    common,
                    turn1_full.len(),
                    "{label}/{case}: Turn-2 re-render diverged at token {common} of {}",
                    turn1_full.len()
                );

                // In auto mode, also confirm a plain text-only answer completes cleanly.
                if !required {
                    let mut plain = compiler.matcher(spec).unwrap();
                    for tok in tokenizer.encode_ids("No tool needed.</think:opensource>It is sunny in Paris.").unwrap() {
                        plain.accept(tok).unwrap();
                    }
                    assert!(plain.matcher.is_completed().unwrap());
                    plain.accept(ids.eos[0]).unwrap();
                    assert!(plain.terminated());
                }
            }
        }
    }

    /// The XGrammar matcher's mask buffer is reused across rows and
    /// `fill_bitmask` returns whether that row needs a mask at all. A row whose
    /// grammar allows every token must be recorded as `None`; recording the
    /// buffer anyway would apply the **previous** row's grammar to it, which is
    /// a wrong-answer path (the device would either report a spurious
    /// `grammar allows no target token` or silently pick a filtered token).
    ///
    /// The closure below deliberately leaves the reused buffer untouched when
    /// no mask is needed, exactly as the matcher does.
    #[test]
    fn a_row_that_needs_no_mask_does_not_inherit_the_previous_rows_bits() {
        let words = 4;
        // Masked, unmasked, masked, unmasked: reuse is exercised both ways.
        let needs = [true, false, true, false];
        let collected = collect_row_masks(needs.len(), words, |index, mask| {
            if needs[index] {
                for word in mask.iter_mut() {
                    *word = 0xAA00 + index as u32;
                }
            }
            Ok(needs[index])
        })
        .unwrap();
        assert_eq!(collected.len(), 4);
        assert_eq!(collected[0].as_deref().unwrap()[0], 0xAA00);
        assert!(collected[1].is_none(), "row 1 must not inherit row 0's bits");
        assert_eq!(collected[2].as_deref().unwrap()[0], 0xAA02);
        assert!(collected[3].is_none(), "row 3 must not inherit row 2's bits");

        // And the reverse: an unmasked first row, then masked rows.
        let needs = [false, true, true];
        let collected = collect_row_masks(needs.len(), words, |index, mask| {
            if needs[index] {
                for word in mask.iter_mut() {
                    *word = 0xBB00 + index as u32;
                }
            }
            Ok(needs[index])
        })
        .unwrap();
        assert!(collected[0].is_none(), "an unmasked first row stays None");
        assert_eq!(collected[1].as_deref().unwrap()[0], 0xBB01);
        assert_eq!(collected[2].as_deref().unwrap()[0], 0xBB02);
    }

    /// Every row of an all-unmasked or all-masked sequence keeps its own answer.
    #[test]
    fn collect_row_masks_preserves_each_rows_decision() {
        let all_unmasked = collect_row_masks(5, 4, |_, _| Ok(false)).unwrap();
        assert!(all_unmasked.iter().all(Option::is_none));
        let all_masked = collect_row_masks(5, 4, |index, mask| {
            mask[0] = index as u32;
            Ok(true)
        })
        .unwrap();
        assert_eq!(
            all_masked.iter().map(|mask| mask.as_deref().unwrap()[0]).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
    }

    /// Chunk 4b: the **real** xgrammar matcher, forked per speculative prefix row.
    ///
    /// This is the one test that exercises `prepare_verification_masks` and
    /// `prepare_verification_mask_row` against a compiled grammar (the other tests
    /// drive `collect_row_masks` with a synthetic fill). It pins the three chunk-4b
    /// constraints on the mask-preparation half of the flow:
    /// per-row masks follow the hypothetical prefix, the single-row retention
    /// variant agrees with the batch form, and the authoritative matcher is never
    /// advanced (fork/rollback: the branches are dropped, so the committed state
    /// still governs the next authoritative `accept`).
    ///
    /// Skips without `CUTEAFD_NATIVE_LIB`; uses the committed tiny tokenizer
    /// (vocab 8) so the test does not need a model snapshot.
    #[test]
    fn verification_masks_fork_per_row_without_mutating_the_authoritative_matcher() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        let compiler = library.xgrammar_compiler(&tokenizer, 8, &[6]).unwrap();
        let schema = r#"{"type":"object","properties":{"x":{"type":"string"}},"required":["x"],"additionalProperties":false}"#;
        let grammar = compiler
            .compile(cuteafd_ffi::CUTEAFD_XGRAMMAR_JSON_SCHEMA, Some(schema), true)
            .unwrap();
        let mut matcher = grammar.matcher().unwrap();
        // The committed anchor `{` (token 1) is already in the authoritative state.
        assert!(matcher.accept_token(1).unwrap(), "the anchor must be an allowed token");
        let mut state = State { matcher, mask: vec![0u32; 1], stops: vec![6], terminated: false };
        let before = state.mask().unwrap().map(<[u32]>::to_vec);

        // Hypothetical draft prefix: anchor, space, "x", colon.
        let input = [1u32, 7, 2, 3];
        let masks = state.prepare_verification_masks(&input).unwrap();
        assert_eq!(masks.len(), input.len());
        assert!(masks.iter().all(Option::is_some), "this grammar needs a mask on every row");
        // Per-row masks follow the prefix: after `{ "x"` the allowed set is no
        // longer the anchor's.
        assert_ne!(masks[0], masks[2], "row 2 must follow the x-token prefix, not the anchor");
        assert_ne!(masks[0], masks[3], "row 3 must follow the colon prefix");
        // The retention-time single-row form agrees with the batch form.
        for (row, mask) in masks.iter().enumerate() {
            let single = state.prepare_verification_mask_row(&input, row).unwrap();
            assert_eq!(mask, &single, "row {row}: single-row mask differs from the batch form");
        }
        // Fork/rollback: preparing (and dropping) every branch left the
        // authoritative state exactly where it was.
        let after = state.mask().unwrap().map(<[u32]>::to_vec);
        assert_eq!(before, after, "verification mask preparation mutated the authoritative matcher");

        // An illegal draft token is the same hard error the CPU path reports.
        let illegal = state.prepare_verification_masks(&[1, 5]).unwrap_err();
        assert!(illegal.to_string().contains("illegal verification draft token"),
            "unexpected error: {illegal}");
        // A row outside the round is rejected rather than silently clamped.
        assert!(state.prepare_verification_mask_row(&input, input.len()).is_err());
    }

    /// Drafts survive grammar truncation exactly as far as the grammar accepts
    /// them. Free text around a tag is always completable, which must not stop
    /// speculation; a finished JSON value admits only the stop token, which the
    /// proposal never carries into verification.
    #[test]
    fn truncation_keeps_every_draft_the_grammar_accepts() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        // Vocabulary: 1 `{`, 2 `"x"`, 3 `:`, 4 `"a"`, 5 `}`, 6 <eos>, 7 space.
        let compiler = library.xgrammar_compiler(&tokenizer, 8, &[6]).unwrap();

        // Free text with an optional triggered tag, like tool calls without tool_choice=required.
        let tagged = r#"{"type":"structural_tag","format":{"type":"triggered_tags","triggers":["{"],"tags":[{"type":"tag","begin":"{","content":{"type":"const_string","value":"\"a\""},"end":"}"}],"at_least_one":false,"stop_after_first":true}}"#;
        let grammar = compiler.compile(CUTEAFD_XGRAMMAR_STRUCTURAL_TAG, Some(tagged), true).unwrap();
        let mut matcher = grammar.matcher().unwrap();
        assert!(matcher.accept_token(7).unwrap(), "free text accepts the anchor");
        assert!(matcher.is_completed().unwrap(), "free text is completable, the case that used to drop drafts");
        let state = State { matcher, mask: vec![0u32; 1], stops: vec![6], terminated: false };
        let truncated = |proposal: &[u32]| { let mut input = proposal.to_vec(); state.truncate_proposal(&mut input).unwrap(); input };
        assert_eq!(truncated(&[7, 2, 3, 7, 2]), [7, 2, 3, 7, 2], "free-text drafts are all kept");
        assert_eq!(truncated(&[7, 2, 1, 4, 5, 7]), [7, 2, 1, 4, 5], "drafts continue through the tag, then stop after it");
        assert_eq!(truncated(&[7, 2, 1, 2]), [7, 2, 1], "an illegal draft inside the tag ends the proposal");
        assert_eq!(truncated(&[7, 2, 6, 3]), [7, 2], "a stop-token draft is not verified");

        // A completed JSON value admits only the stop token.
        let schema = r#"{"type":"object","properties":{"x":{"type":"string"}},"required":["x"],"additionalProperties":false}"#;
        let grammar = compiler.compile(cuteafd_ffi::CUTEAFD_XGRAMMAR_JSON_SCHEMA, Some(schema), true).unwrap();
        let mut matcher = grammar.matcher().unwrap();
        // The anchor (the closing brace) is already in the authoritative state.
        for token in [1, 2, 3, 4, 5] { assert!(matcher.accept_token(token).unwrap()); }
        assert!(matcher.is_completed().unwrap());
        let state = State { matcher, mask: vec![0u32; 1], stops: vec![6], terminated: false };
        let truncated = |proposal: &[u32]| { let mut input = proposal.to_vec(); state.truncate_proposal(&mut input).unwrap(); input };
        assert_eq!(truncated(&[5, 6, 1]), [5], "after the closing brace no draft is verified");
        assert_eq!(truncated(&[5, 1, 2]), [5], "a token past the completed value is rejected");
    }

    /// A tokenizer can have several EOS/turn-end ids. Accepting any of them
    /// terminates a private matcher: asking for its next mask then fails the
    /// worker batch. Keep every compiler stop out of speculative prefixes,
    /// while allowing the target to emit the stop from the preceding mask.
    #[test]
    fn every_compiler_stop_is_truncated_before_verification() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        // SAFETY: the test supplies the engine's native library, retained for
        // the lifetime of every compiler, grammar and matcher below.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        // Explicit compiler stops override token spelling; token 0 supplies a
        // second EOS without needing a second fixture or any model weights.
        let stops = vec![6, 0];
        let mut compiler = Compiler::with_vocab(&library, tokenizer, 8, stops.clone());
        let spec = NativeConstraint(serde_json::json!({"type":"structural_tag", "format":{
            "type":"ds41_json_schema", "strict":true,
            "json_schema":{"type":"object", "properties":{"x":{"type":"string"}},
                "required":["x"], "additionalProperties":false}
        }}).to_string());
        let mut state = compiler.matcher(&spec).unwrap();
        let mut sibling = compiler.matcher(&spec).unwrap();
        state.accept(1).unwrap();
        sibling.accept(1).unwrap();
        let before = state.mask().unwrap().map(<[u32]>::to_vec);
        let sibling_before = sibling.mask().unwrap().map(<[u32]>::to_vec);

        for stop in stops {
            let mut input = vec![1, 2, 3, 4, 5, stop, 7];
            state.truncate_proposal(&mut input).unwrap();
            assert_eq!(input, [1, 2, 3, 4, 5], "stop {stop} must never enter verification");
            let masks = state.prepare_verification_masks(&input).unwrap();
            for (row, mask) in masks.iter().enumerate() {
                assert_eq!(*mask, state.prepare_verification_mask_row(&input, row).unwrap());
            }
            let last = masks.last().unwrap().as_ref().unwrap();
            assert_ne!(last[0] & (1 << stop), 0, "the target can still select stop {stop}");

            // An accidentally untruncated caller is rejected before it can
            // terminate a branch and call fill_bitmask on it.
            let untruncated = [1, 2, 3, 4, 5, stop];
            let error = state.prepare_verification_masks(&untruncated).unwrap_err();
            assert!(error.to_string().contains("stop token in verification draft"));
            let error = state.prepare_verification_mask_row(&untruncated, 5).unwrap_err();
            assert!(error.to_string().contains("stop token in verification draft"));
            assert_eq!(state.mask().unwrap().map(<[u32]>::to_vec), before,
                "private branches must not advance the authoritative matcher");
            assert_eq!(sibling.mask().unwrap().map(<[u32]>::to_vec), sibling_before,
                "another request's matcher must remain healthy");
            assert_eq!(sibling.prepare_verification_masks(&[1, 2, 3]).unwrap().len(), 3);
        }

        for token in [2, 3, 4, 5, 0] { state.accept(token).unwrap(); }
        // The target's secondary EOS ended this request, not its sibling.
        for token in [2, 3, 4, 5, 6] { sibling.accept(token).unwrap(); }
    }

    /// The v0 smoke failure: a forced tool call's grammar accepted a stop
    /// token, decoding went on, and the next `fill_bitmask` on the terminated
    /// matcher failed the whole batch (GLM: the coordinator). Once a stop is
    /// accepted the state reports `terminated`, masks admit only stops, drafts
    /// are dropped, and no native call on the dead matcher is made.
    #[test]
    fn an_accepted_stop_terminates_the_request_without_native_errors() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        // SAFETY: the test supplies the engine's native library, retained for
        // the lifetime of every compiler, grammar and matcher below.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        let mut compiler = Compiler::with_vocab(&library, tokenizer, 8, vec![6, 0]);
        let spec = NativeConstraint(serde_json::json!({"type":"structural_tag", "format":{
            "type":"ds41_json_schema", "strict":true,
            "json_schema":{"type":"object", "properties":{"x":{"type":"string"}},
                "required":["x"], "additionalProperties":false}
        }}).to_string());
        for stop in [6u32, 0] {
            let mut state = compiler.matcher(&spec).unwrap();
            for token in [1, 2, 3, 4, 5] { state.accept(token).unwrap(); }
            assert!(!state.terminated());
            state.accept(stop).unwrap();
            assert!(state.terminated(), "stop {stop} ends the grammar");
            let only_stops = 1u32 << 6 | 1;
            assert_eq!(state.mask().unwrap().map(<[u32]>::to_vec), Some(vec![only_stops]));
            let mut proposal = vec![stop, 7, 1];
            state.truncate_proposal(&mut proposal).unwrap();
            assert_eq!(proposal, [stop], "no draft follows a terminated grammar");
            assert_eq!(state.prepare_verification_masks(&proposal).unwrap(), vec![Some(vec![only_stops])]);
            assert_eq!(state.prepare_verification_mask_row(&proposal, 0).unwrap(), Some(vec![only_stops]));
            // Another stop is harmless; anything else is a per-request error.
            state.accept(6).unwrap();
            assert!(state.accept(1).unwrap_err().to_string().contains("after the request grammar ended"));
        }
    }

    /// A grammar error in one sequence of a verify batch fails that sequence
    /// alone: its rows are still in the batch (unmasked, so row offsets hold)
    /// and its error comes back to be sent to it; the sibling keeps its masks.
    #[test]
    fn a_grammar_error_fails_one_sequence_not_the_batch() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        // SAFETY: the test supplies the engine's native library, retained for
        // the lifetime of every compiler, grammar and matcher below.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        let mut compiler = Compiler::with_vocab(&library, tokenizer, 8, vec![6]);
        let spec = NativeConstraint(serde_json::json!({"type":"structural_tag", "format":{
            "type":"ds41_json_schema", "strict":true,
            "json_schema":{"type":"object", "properties":{"x":{"type":"string"}},
                "required":["x"], "additionalProperties":false}
        }}).to_string());
        let mut broken = compiler.matcher(&spec).unwrap();
        let mut healthy = compiler.matcher(&spec).unwrap();
        broken.accept(1).unwrap();
        healthy.accept(1).unwrap();
        let sampling = cuteafd_core::TargetSamplingParams::greedy();
        let mut batch = crate::shared::token_io::SelectBatch::default();
        // `5` after `{` is illegal: an untruncated draft, as a buggy caller would send.
        let error = batch.push_sequence_isolated(sampling, Some(&broken), &[1, 5], 10);
        assert!(error.unwrap().contains("illegal verification draft token"));
        assert_eq!(batch.rows.len(), 2, "the failed sequence keeps its rows");
        assert!(batch.rows.iter().all(|row| row.mask.is_none()));
        assert!(batch.push_sequence_isolated(sampling, Some(&healthy), &[1, 2], 20).is_none());
        assert_eq!(batch.rows.len(), 4);
        assert!(batch.rows[2..].iter().all(|row| row.mask.is_some()), "the sibling keeps its grammar");
        assert_eq!(batch.rows.iter().map(|row| row.position).collect::<Vec<_>>(), [10, 11, 20, 21]);
    }
}
