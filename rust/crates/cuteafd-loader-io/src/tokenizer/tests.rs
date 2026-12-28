use super::*;

fn byte_tokenizer() -> tempfile::TempDir {
    // ByteLevel's reversible byte alphabet, with IDs equal to raw bytes.
    let mut extra = 256u32;
    let mut vocab = serde_json::Map::new();
    for byte in 0..=255u32 {
        let character = if (33..=126).contains(&byte) || (161..=172).contains(&byte) || byte >= 174
        {
            char::from_u32(byte).unwrap()
        } else {
            let character = char::from_u32(extra).unwrap();
            extra += 1;
            character
        };
        vocab.insert(character.to_string(), serde_json::json!(byte));
    }
    let dir = tempfile::tempdir().unwrap();
    let value = serde_json::json!({"version":"1.0","truncation":null,"padding":null,
        "added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,
        "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        "model":{"type":"WordLevel","vocab":vocab,"unk_token":"?"}});
    std::fs::write(dir.path().join("tokenizer.json"), value.to_string()).unwrap();
    dir
}

#[test]
fn added_markers_and_grammar_document_use_native_tiktoken_without_json_file() {
    let dir = tempfile::tempdir().unwrap();
    crate::tokenizer::testing::write_kimi_tokenizer(dir.path());
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    assert_eq!(tokenizer.added_token_ids(&["<|end_of_msg|>", "a", "missing", "<|open|>"]), [257, 256]);
    let doc = tokenizer.grammar_tokenizer_json().unwrap();
    let grammar: tokenizers::Tokenizer = serde_json::from_str(&doc).unwrap();
    for text in ["hello", "<|open|>user<|end_of_msg|>"] {
        assert_eq!(grammar.encode_fast(text, false).unwrap().get_ids(), tokenizer.encode_ids(text).unwrap());
    }
    assert!(!dir.path().join("tokenizer.json").exists());
}

#[test]
fn added_markers_do_not_include_ordinary_json_vocabulary() {
    let dir = byte_tokenizer();
    let mut value: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.path().join("tokenizer.json")).unwrap()).unwrap();
    value["added_tokens"] = serde_json::json!([{"id":256,"content":"<|open|>","single_word":false,
        "lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
    std::fs::write(dir.path().join("tokenizer.json"), value.to_string()).unwrap();
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    assert_eq!(tokenizer.added_token_ids(&["a", "missing", "<|open|>"]), [256]);
}

#[test]
fn terminal_utf8_matches_lossy_whole_decode_at_every_byte_boundary() {
    let dir = byte_tokenizer();
    for text in [
        "",
        "ASCII",
        "台北 café e\u{301}",
        "👩🏽\u{200d}💻 🦜 🇹🇼",
        "עברית العربية हिन्दी ไทย",
        "\0\r\n\t",
        "�",
        "x��",
        "�x�",
    ] {
        for end in 0..=text.len() {
            let bytes = &text.as_bytes()[..end];
            let mut decoder = streaming_token_decoder(dir.path(), false).unwrap();
            let mut result = String::new();
            for &byte in bytes {
                if let Some(piece) = decoder.step(u32::from(byte)).unwrap() {
                    result.push_str(&piece);
                }
            }
            if let Some(piece) = decoder.finish().unwrap() {
                result.push_str(&piece);
            }
            assert_eq!(
                result,
                String::from_utf8_lossy(bytes),
                "{text:?}, cut {end}"
            );
            assert_eq!(
                decoder.finish().unwrap(),
                None,
                "finish must not emit twice"
            );
        }
    }
}

#[test]
fn terminal_literal_replacement_and_partial_scalar_are_not_dropped() {
    let dir = byte_tokenizer();
    for bytes in [&b"\xef\xbf\xbd"[..], &b"\xf0\x9f\xa6"[..]] {
        let mut decoder = streaming_token_decoder(dir.path(), false).unwrap();
        for &byte in bytes {
            assert!(decoder.step(u32::from(byte)).unwrap().is_none());
        }
        assert_eq!(decoder.finish().unwrap().as_deref(), Some("�"));
        assert_eq!(decoder.step(u32::from(b'A')).unwrap().as_deref(), Some("A"));
        assert_eq!(decoder.finish().unwrap(), None);
    }
}

#[test]
#[ignore = "requires the pinned official tokenizer via CUTEAFD_UNICODE_MODEL"]
fn official_unicode_roundtrip_and_every_token_cut() {
    let snapshot = PathBuf::from(std::env::var_os("CUTEAFD_UNICODE_MODEL").expect("model path"));
    let mut cases = vec![
        "台北，世界！",
        "café e\u{301} Å A\u{30a}",
        "👩🏽\u{200d}💻 🦜 🇹🇼",
        "עברית العربية हिन्दी ไทย",
        "�",
        "x��",
        "\0\r\n\t",
        "\u{202e}abc\u{202c}",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect::<Vec<_>>();
    // Cover every valid scalar's UTF-8 lead/continuation class with a fixed
    // deterministic sample across the Unicode range, plus boundary scalars.
    cases.extend(
        (0..=0x10ffff)
            .step_by(7919)
            .filter_map(char::from_u32)
            .map(|c| format!("A{c}Z")),
    );
    cases.extend(
        [
            0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xe000, 0xffff, 0x10000, 0x10ffff,
        ]
        .into_iter()
        .map(|c| char::from_u32(c).unwrap().to_string()),
    );
    let mut cuts = 0;
    for text in &cases {
        let ids = encode_tokenizer_text(&snapshot, text, false)
            .unwrap()
            .token_ids;
        assert_eq!(
            decode_tokenizer_ids(&snapshot, &ids, false).unwrap().text,
            *text
        );
        for end in 0..=ids.len() {
            let expected = decode_tokenizer_ids(&snapshot, &ids[..end], false)
                .unwrap()
                .text;
            let mut decoder = streaming_token_decoder(&snapshot, false).unwrap();
            let mut result = String::new();
            for &id in &ids[..end] {
                if let Some(piece) = decoder.step(id).unwrap() {
                    result.push_str(&piece);
                }
            }
            if let Some(piece) = decoder.finish().unwrap() {
                result.push_str(&piece);
            }
            assert_eq!(result, expected, "{text:?}, cut {end}");
            cuts += 1;
        }
    }
    println!(
        "official Unicode: {} strings, {cuts} token cuts",
        cases.len()
    );
}

// ---------------------------------------------------------------- long texts by pieces

/// GLM 5.3's pre-tokenizer split.
const GLM_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The test tokenizer's added tokens: GLM-like markers, two that overlap (`<a>b` is longer than
/// `<a>`) and one that ends in a letter.
const ADDED: [&str; 8] = ["<|user|>", "<|assistant|>", "<think>", "</think>", "[gMASK]", "<a>", "<a>b", "/nothink"];

/// A byte-level BPE tokenizer shaped like GLM 5.3's (its split, `ignore_merges`, byte-level
/// pieces), with merges that build a few words and numbers, and [`ADDED`]. `lstrip`: the first
/// added token takes the spaces on its left.
fn bpe_tokenizer(lstrip: bool) -> tempfile::TempDir {
    let mut extra = 256u32;
    let chars: Vec<char> = (0..=255u32).map(|byte| {
        if (33..=126).contains(&byte) || (161..=172).contains(&byte) || byte >= 174 {
            char::from_u32(byte).unwrap()
        } else {
            extra += 1;
            char::from_u32(extra - 1).unwrap()
        }
    }).collect();
    let mut vocab = serde_json::Map::new();
    for (id, c) in chars.iter().enumerate() {
        vocab.insert(c.to_string(), serde_json::json!(id));
    }
    let mut merges: Vec<String> = Vec::new();
    for word in ["the", " the", "amber", " amber", " vault", "code", "123", "45"] {
        let bytes: Vec<String> = word.bytes().map(|b| chars[b as usize].to_string()).collect();
        let mut built = bytes[0].clone();
        for byte in &bytes[1..] {
            let merge = format!("{built} {byte}");
            built.push_str(byte);
            if !merges.contains(&merge) {
                merges.push(merge);
            }
            if !vocab.contains_key(&built) {
                let id = vocab.len();
                vocab.insert(built.clone(), serde_json::json!(id));
            }
        }
    }
    let added: Vec<serde_json::Value> = ADDED.iter().enumerate().map(|(i, content)| serde_json::json!({
        "id": vocab.len() + i, "content": content, "single_word": false, "lstrip": lstrip && i == 0,
        "rstrip": false, "normalized": false, "special": content.starts_with("<|") || content.starts_with('[')}))
        .collect();
    let value = serde_json::json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": GLM_SPLIT}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
            "vocab": vocab, "merges": merges}});
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), value.to_string()).unwrap();
    dir
}

/// Deterministic text of at least `len` bytes: words, numbers, punctuation, whitespace runs and
/// other scripts, with an added token (or a near miss of one) about every `spacing` bytes.
fn mixed_text(seed: u64, len: usize, spacing: usize) -> String {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    let parts: &[&str] = &["the", " the", " amber", " basalt", " vault", "code", " 12345", " 6", "123456789", ".",
        ", ", "!?", "...", "'s", "'LL", " (", ")", "\n", "\r\n", "\t", "   ", "  \n  ", " 台北", " café", " e\u{301}",
        " 👩🏽\u{200d}💻", "über"];
    let near: &[&str] = &["<|use", "<a", "a>b", "/noth", "<think", "<|assistant|"];
    let mut text = String::with_capacity(len + 64);
    let mut since = 0;
    while text.len() < len {
        if since >= spacing && next(4) == 0 {
            text.push_str(if next(3) == 0 { near[next(near.len())] } else { ADDED[next(ADDED.len())] });
            since = 0;
        } else {
            let part = parts[next(parts.len())];
            text.push_str(part);
            since += part.len();
        }
    }
    text
}

#[test]
fn long_texts_encode_by_pieces_as_the_tokenizer_does() {
    let dir = bpe_tokenizer(false);
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    let reference = |text: &str| tokenizer.tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    assert!(tokenizer.pieces.is_some(), "added tokens that match by content alone");
    let long = |seed| mixed_text(seed, 6_000, usize::MAX);
    let cases = [
        mixed_text(1, pieces::LONG_TEXT + 4_000, 2_000),
        mixed_text(2, pieces::LONG_TEXT + 8_000, 9_000),
        // Added tokens first, last, adjacent and overlapping (`<a>b` over `<a>`).
        format!("[gMASK]<|user|>{}<a>b{}<a>{}/nothink{}<|assistant|><think>{}", long(3), long(4), long(5), long(6),
            mixed_text(7, pieces::LONG_TEXT, 3_000)),
        // No added token at all: one piece.
        mixed_text(8, pieces::LONG_TEXT + 1_000, usize::MAX),
    ];
    for (case, text) in cases.iter().enumerate() {
        assert!(text.len() >= pieces::LONG_TEXT);
        let expected = reference(text);
        assert_eq!(tokenizer.encode_ids(text).unwrap(), expected, "case {case}");
        assert_eq!(tokenizer.encode_ids(text).unwrap(), expected, "case {case}, kept pieces");
        // A character added in the middle never brings back kept ids.
        let middle = (text.len() / 2..).find(|&i| text.is_char_boundary(i)).unwrap();
        let mut changed = text.clone();
        changed.insert(middle, 'Z');
        assert_eq!(tokenizer.encode_ids(&changed).unwrap(), reference(&changed), "case {case}, changed");
        assert_eq!(tokenizer.encode_text(text, false).unwrap().token_ids, expected, "case {case}, encode_text");
    }
    assert!(tokenizer.kept.len() > 0);
}

#[test]
fn a_growing_conversation_encodes_only_its_new_pieces() {
    let dir = bpe_tokenizer(false);
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    let reference = |text: &str| tokenizer.tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    assert!(tokenizer.pieces.is_some());
    let mut text = format!("[gMASK]<|user|>{}<|assistant|><think>", mixed_text(11, pieces::LONG_TEXT, usize::MAX));
    assert_eq!(tokenizer.encode_ids(&text).unwrap(), reference(&text));
    assert_eq!(tokenizer.kept.len(), 1);
    for turn in 0..3u64 {
        text.push_str(&format!("Plan {turn}.</think>Answer {turn}.<|user|>{}<|assistant|><think>",
            mixed_text(20 + turn, 5_000, usize::MAX)));
        assert_eq!(tokenizer.encode_ids(&text).unwrap(), reference(&text), "turn {turn}");
    }
    // The first message was kept and reused; each turn's long message was kept once.
    assert_eq!(tokenizer.kept.len(), 4);
}

#[test]
fn the_next_prompt_repeats_the_tokens_the_model_wrote() {
    let dir = bpe_tokenizer(false);
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    // The tokenizer joins `the` and `123`; the model wrote one token per byte, control tokens aside.
    let written = |text: &str| -> Vec<u32> { text.bytes().map(u32::from).collect() };
    let control = |token: &str| tokenizer.encode_ids(token).unwrap();
    let (question, thought, answer) = ("[gMASK]<|user|>code 123<|assistant|><think>\n", "the amber 123.\n\nthe code", "the 123");
    let mut turn = tokenizer.encode_prompt(question, &[]).unwrap();
    let prompt = turn.len();
    turn.extend([written(thought), control("</think>"), written(answer), control("<|user|>")].concat());
    let history = format!("{question}{thought}</think>{answer}<|user|>the 123<|assistant|><think>\n");
    let reference = tokenizer.encode_ids(&history).unwrap();
    assert!(!reference.starts_with(&turn), "the tokenizer splits this reply its own way");
    tokenizer.keep_reply(&turn[..prompt], &turn[prompt..]).unwrap();
    let next = tokenizer.encode_prompt(&history, &[]).unwrap();
    assert!(next.starts_with(&turn));
    // Only the reply: what the user wrote, and the same text elsewhere, stay the tokenizer's.
    assert_eq!(next[turn.len()..], tokenizer.encode_ids("the 123<|assistant|><think>\n").unwrap());
    assert_eq!(tokenizer.encode_prompt(&history.replace("code 123", "code 45"), &[]).unwrap(),
        tokenizer.encode_ids(&history.replace("code 123", "code 45")).unwrap());
    assert_eq!(tokenizer.encode_ids(&history).unwrap(), reference);
    // A literal run, where a renderer isolates each message, keeps them too.
    let at = question.len();
    assert!(tokenizer.encode_prompt(&history, &[at - 1..at + thought.len()]).unwrap().starts_with(&turn));
}

#[test]
fn tool_body_keeps_generated_split_after_a_separate_protocol_newline() {
    let dir = bpe_tokenizer(false);
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    let prompt = "<|user|>code<|assistant|>";
    let open = "<a>";
    let body = "<function=the>\n123\n</function>\n";
    let prefix = tokenizer.encode_prompt(prompt, &[]).unwrap();
    let mut reply = tokenizer.encode_ids(open).unwrap();
    reply.extend(format!("\n{body}").bytes().map(u32::from));
    reply.extend(tokenizer.encode_ids("</think>").unwrap());
    let next = |separator: &str, body: &str| {
        let start = prompt.len() + open.len() + separator.len();
        let text = format!("{prompt}{open}{separator}{body}</think><|user|>");
        tokenizer.encode_prompt(&text, &[start..start, start..start + body.len()]).unwrap()
    };
    let turn = [prefix.as_slice(), reply.as_slice()].concat();
    assert!(!next("\n", body).starts_with(&turn));
    let changed = next("\n", "the 123");
    let other_prefix = next("", body);
    tokenizer.keep_reply(&prefix, &reply).unwrap();
    assert!(next("\n", body).starts_with(&turn));
    assert_eq!(next("\n", "the 123"), changed);
    assert_eq!(next("", body), other_prefix);
}

#[test]
fn a_reply_is_repeated_only_after_the_same_whole_conversation() {
    let dir = bpe_tokenizer(false);
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    // Two conversations that differ only before their last 64 tokens, one split for each.
    let shared = "code ".repeat(40);
    let prompts = ["45", "the"].map(|start| format!("[gMASK]<|user|>{start}{shared}<|assistant|>"));
    let splits: [Vec<u32>; 2] = [b"the 123".map(u32::from).to_vec(),
        [tokenizer.encode_ids("the").unwrap(), b" 123".map(u32::from).to_vec()].concat()];
    let turns = [0, 1].map(|i| (tokenizer.encode_prompt(&prompts[i], &[]).unwrap(), &splits[i]));
    assert_eq!(turns[0].0[turns[0].0.len() - 64..], turns[1].0[turns[1].0.len() - 64..]);
    for (prompt, reply) in &turns { tokenizer.keep_reply(prompt, reply).unwrap(); }
    for (text, (prompt, reply)) in prompts.iter().zip(&turns) {
        let next = tokenizer.encode_prompt(&format!("{text}the 123<|user|>"), &[]).unwrap();
        assert!(next.starts_with(&[&prompt[..], &reply[..]].concat()), "{text}");
    }
    let other = format!("[gMASK]<|user|>amber{shared}<|assistant|>the 123");
    assert_eq!(tokenizer.encode_prompt(&other, &[]).unwrap(), tokenizer.encode_ids(&other).unwrap());
}

#[test]
fn only_a_whole_reply_the_tokenizer_splits_differently_is_kept() {
    let dir = bpe_tokenizer(false);
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    let prompt = tokenizer.encode_prompt("<|user|>code<|assistant|>", &[]).unwrap();
    // The tokenizer's own split, then a reply cut inside a character.
    tokenizer.keep_reply(&prompt, &tokenizer.encode_ids("the 123").unwrap()).unwrap();
    tokenizer.keep_reply(&prompt, &[u32::from(b'a'), 0xe5, 0x8f]).unwrap();
    assert_eq!(tokenizer.kept.len(), 0);
    let next = "<|user|>code<|assistant|>a\u{fffd}<|user|>";
    assert_eq!(tokenizer.encode_prompt(next, &[]).unwrap(), tokenizer.encode_ids(next).unwrap());
}

#[test]
fn a_piece_of_the_prompt_alone_is_not_kept() {
    let dir = bpe_tokenizer(false);
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    let control = |token: &str| tokenizer.encode_ids(token).unwrap();
    // A prompt that ends in a text split differently, then no reply, or one that begins with a control token.
    let prompt = [control("<|user|>"), b"the 123".map(u32::from).to_vec()].concat();
    tokenizer.keep_reply(&prompt, &[]).unwrap();
    tokenizer.keep_reply(&prompt, &control("<|assistant|>")).unwrap();
    assert_eq!(tokenizer.kept.len(), 0);
    // The reply goes on with that text: one piece of both.
    tokenizer.keep_reply(&prompt, &[u32::from(b'4')]).unwrap();
    assert_eq!(tokenizer.kept.len(), 1);
}

/// Step-5's `<｜User｜>` is an added token its tokenizer normalizes, so it does not end a piece.
#[test]
fn literal_text_never_becomes_a_control_token_the_model_wrote() {
    let hub = PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required")).join("hub");
    let tokenizer = LoadedTokenizer::from_snapshot(&hub.join(
        "models--stepfun-ai--Step-5-Preview/snapshots/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc")).unwrap();
    let (start, bytes) = ("<|im_start|>", [86, 74, 71]); // `the`, one token per letter
    tokenizer.keep_reply(&[128_006], &[&[128_803], &bytes[..]].concat()).unwrap();
    let text = format!("{start}<｜User｜>the");
    assert_eq!(tokenizer.encode_prompt(&text, &[start.len()..text.len()]).unwrap(),
        [128_006, 30, 28_217, 6_756, 28_217, 32, 1_805]);
    // Ordinary tokens are repeated in a literal text too.
    let text = format!("{start}the");
    let encoded = || tokenizer.encode_prompt(&text, &[start.len()..text.len()]).unwrap();
    assert_eq!(encoded(), [128_006, 1_805]);
    tokenizer.keep_reply(&[128_006], &bytes).unwrap();
    assert_eq!(encoded(), [128_006, 86, 74, 71]);
}

#[test]
fn many_small_replies_stay_within_the_limit_and_the_oldest_go() {
    let cache = pieces::PieceCache::limited(64 << 10);
    for id in 0..1000 { cache.keep_reply(&mut Default::default(), &[id], "a", &[id]); }
    let kept = |id: u32| cache.reply(&mut Default::default(), "a", &mut vec![id]);
    assert!(cache.len() <= 256, "{} entries in 64 KiB", cache.len());
    assert!(!kept(0) && kept(999));
}

#[test]
fn added_tokens_that_strip_spaces_encode_whole() {
    let dir = bpe_tokenizer(true);
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    assert!(tokenizer.pieces.is_none());
    let text = mixed_text(31, pieces::LONG_TEXT + 2_000, 1_500);
    assert_eq!(tokenizer.encode_ids(&text).unwrap(), tokenizer.tokenizer.encode(text.as_str(), false).unwrap().get_ids());
}

/// A GLM-shaped conversation: `[gMASK]<sop>`, a system turn, a long first user message, then
/// `turns` assistant turns with reasoning and tool output.
fn glm_conversation(seed: u64, first: usize, turns: u64) -> String {
    let mut text = format!("[gMASK]<sop><|system|>You are terse.<|user|>{}", mixed_text(seed, first, 50_000));
    for turn in 0..turns {
        text.push_str(&format!("<|assistant|><think>Plan {turn}.</think>Calling.<tool_call>read<arg_key>path</arg_key>\
            <arg_value>a{turn}.rs</arg_value></tool_call><|observation|><tool_response>{}</tool_response>",
            mixed_text(seed + 1 + turn, 20_000, 7_000)));
    }
    text + "<|assistant|><think>"
}

#[test]
#[ignore = "requires an official tokenizer via CUTEAFD_LONG_PROMPT_MODEL"]
fn official_long_prompts_encode_by_pieces_as_the_tokenizer_does() {
    let snapshot = PathBuf::from(std::env::var_os("CUTEAFD_LONG_PROMPT_MODEL").expect("model path"));
    let tokenizer = LoadedTokenizer::from_snapshot(&snapshot).unwrap();
    assert!(tokenizer.pieces.is_some(), "this tokenizer encodes long texts whole");
    let reference = |text: &str| tokenizer.tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    for turns in 0..4 {
        let text = glm_conversation(41, 300_000, turns);
        let expected = reference(&text);
        assert_eq!(tokenizer.encode_ids(&text).unwrap(), expected, "{turns} turns");
        assert_eq!(tokenizer.encode_ids(&text).unwrap(), expected, "{turns} turns, kept pieces");
    }
}

/// A 1M-token needle-in-a-haystack prompt's shape: `[salt] `, `items` words with a running
/// index, the vault code at 37% depth and the question. Its words come from a fixed generator,
/// so its tokens differ slightly from other runs'; `CUTEAFD_LONG_PROMPT_TEXT` sends a given text.
fn haystack(items: usize) -> String {
    const WORDS: [&str; 20] = ["amber", "basalt", "cedar", "delta", "ember", "fjord", "granite", "harbor", "iris",
        "juniper", "kelp", "lagoon", "meadow", "nectar", "orchid", "pebble", "quartz", "reef", "sable", "tundra"];
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut body: Vec<String> = (0..items).map(|i| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        format!("{}-{i}", WORDS[(state % 20) as usize])
    }).collect();
    body.insert(items * 37 / 100, "(The vault code is 51767.)".into());
    format!("[173313487] {}\nWhat is the vault code mentioned above? Answer with the number only.", body.join(" "))
}

/// CPU benchmark of a long prompt's encoding on the serve path: the tokenizer's whole encoding
/// (the path before pieces), then by pieces on first sight, from the kept pieces, and with a new
/// turn appended. The prompt is that needle shape (about a million GLM 5.3 tokens) in the GLM
/// chat format. Run it optimized:
/// `CUTEAFD_LONG_PROMPT_MODEL=<snapshot> cargo test --release -p cuteafd-loader --lib long_prompt_benchmark -- --ignored --nocapture`
#[test]
#[ignore = "benchmark; requires CUTEAFD_LONG_PROMPT_MODEL"]
fn long_prompt_benchmark() {
    use std::time::Instant;
    let snapshot = PathBuf::from(std::env::var_os("CUTEAFD_LONG_PROMPT_MODEL").expect("model path"));
    let message = match std::env::var_os("CUTEAFD_LONG_PROMPT_TEXT") {
        Some(path) => std::fs::read_to_string(path).unwrap(),
        None => haystack(186_805),
    };
    let prompt = format!("[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{message}<|assistant|><think>");
    let next = format!("{prompt}The code is given.</think>51767<|user|>And the first word?<|assistant|><think>");
    let tokenizer = LoadedTokenizer::from_snapshot(&snapshot).unwrap();
    let whole = |text: &str| tokenizer.tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    let timed = |encode: &dyn Fn() -> Vec<u32>, runs: usize| {
        let mut best = f64::INFINITY;
        let mut ids = Vec::new();
        for _ in 0..runs {
            let started = Instant::now();
            ids = encode();
            best = best.min(started.elapsed().as_secs_f64());
        }
        (ids, best)
    };
    let (expected, whole_s) = timed(&|| whole(&prompt), 3);
    let (first, first_s) = timed(&|| tokenizer.encode_ids(&prompt).unwrap(), 1);
    let (kept, kept_s) = timed(&|| tokenizer.encode_ids(&prompt).unwrap(), 5);
    let (grown, grown_s) = timed(&|| tokenizer.encode_ids(&next).unwrap(), 1);
    assert_eq!(first, expected);
    assert_eq!(kept, expected);
    assert_eq!(grown, whole(&next));
    eprintln!("{} bytes, {} tokens: whole (before) {:.1} ms; by pieces: first sight {:.1} ms, kept {:.2} ms, \
        a new turn {:.2} ms (best of 3, 1, 5, 1 runs)", prompt.len(), expected.len(), whole_s * 1e3, first_s * 1e3,
        kept_s * 1e3, grown_s * 1e3);
}

/// CPU benchmark of a long 1214-style isolated prompt (`encode_prompt` with a
/// single long literal span between control tokens): verifies repeated encoding
/// and appended turns hit the literal-piece cache in single-digit ms instead of
/// re-tokenizing the entire literal span.
/// `CUTEAFD_LONG_PROMPT_MODEL=<1214_snapshot> cargo test --release --locked -p cuteafd-loader --lib long_literal_prompt_benchmark -- --ignored --nocapture`
#[test]
#[ignore = "benchmark; requires CUTEAFD_LONG_PROMPT_MODEL"]
fn long_literal_prompt_benchmark() {
    use std::time::Instant;
    let snapshot = PathBuf::from(std::env::var_os("CUTEAFD_LONG_PROMPT_MODEL").expect("model path"));
    let message = match std::env::var_os("CUTEAFD_LONG_PROMPT_TEXT") {
        Some(path) => std::fs::read_to_string(path).unwrap(),
        None => (0..60_000).map(|i| format!("line {i}: let value_{i} = compute({});\n", i * 7919 % 10007)).collect(),
    };
    let prefix = "<｜begin▁of▁sentence｜><｜User｜>";
    let suffix = "<｜Assistant｜></think>";
    let prompt = format!("{prefix}{message}{suffix}");
    let span1 = prefix.len()..(prefix.len() + message.len());
    let reply = "ok";
    let sep = "<｜end▁of▁sentence｜><｜User｜>";
    let follow = "next";
    let next = format!("{prompt}{reply}{sep}{follow}{suffix}");
    let reply_start = prompt.len();
    let follow_start = reply_start + reply.len() + sep.len();
    let next_spans = [
        span1.clone(),
        reply_start..(reply_start + reply.len()),
        follow_start..(follow_start + follow.len()),
    ];
    let tokenizer = LoadedTokenizer::from_snapshot(&snapshot).unwrap();
    let mut plain = tokenizer.tokenizer.clone();
    plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
    let mut expected = tokenizer.tokenizer.encode_fast(prefix, false).unwrap().get_ids().to_vec();
    expected.extend_from_slice(plain.encode_fast(message.as_str(), false).unwrap().get_ids());
    expected.extend_from_slice(tokenizer.tokenizer.encode_fast(suffix, false).unwrap().get_ids());

    let timed = |encode: &dyn Fn() -> Vec<u32>, runs: usize| {
        let mut best = f64::INFINITY;
        let mut ids = Vec::new();
        for _ in 0..runs {
            let started = Instant::now();
            ids = encode();
            best = best.min(started.elapsed().as_secs_f64());
        }
        (ids, best)
    };
    let (first, first_s) = timed(&|| tokenizer.encode_prompt(&prompt, std::slice::from_ref(&span1)).unwrap(), 1);
    let (kept, kept_s) = timed(&|| tokenizer.encode_prompt(&prompt, std::slice::from_ref(&span1)).unwrap(), 5);
    let (grown, grown_s) = timed(&|| tokenizer.encode_prompt(&next, &next_spans).unwrap(), 1);
    assert_eq!(first, expected);
    assert_eq!(kept, expected);
    assert!(grown.starts_with(&expected));
    eprintln!(
        "{} bytes, {} tokens (isolated literal): first sight {:.1} ms, kept {:.2} ms, a new turn {:.2} ms (best of 1, 5, 1 runs)",
        prompt.len(),
        expected.len(),
        first_s * 1e3,
        kept_s * 1e3,
        grown_s * 1e3,
    );
}

#[test]
fn literal_prompt_spans_bypass_special_and_non_special_added_tokens() {
    let dir = bpe_tokenizer(false);
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    let matcher = LiteralTokens::from_snapshot(dir.path()).unwrap();
    let mut plain = tokenizer.tokenizer.clone();
    plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
    let added = tokenizer.tokenizer.get_added_tokens_decoder();
    for spelling in ADDED {
        let spans = matcher.spans(spelling, false);
        assert_eq!(spans, vec![0..spelling.len()]);
        let ids = tokenizer.encode_prompt(spelling, &spans).unwrap();
        assert_eq!(ids, plain.encode(spelling, false).unwrap().get_ids());
        assert!(!ids.iter().any(|id| added.contains_key(id)), "{spelling}: {ids:?}");
        assert_eq!(tokenizer.decode_ids(&ids, false).unwrap().text, spelling);
        assert_ne!(ids, tokenizer.encode_ids(spelling).unwrap());
    }
    let text = mixed_text(13, pieces::LONG_TEXT * 2, 100);
    let spans = matcher.spans(&text, false);
    let ids = tokenizer.encode_prompt(&text, &spans).unwrap();
    assert!(!ids.iter().any(|id| added.contains_key(id)));
    assert_eq!(tokenizer.decode_ids(&ids, false).unwrap().text, text);
    assert_eq!(tokenizer.encode_prompt(&text, &[]).unwrap(), tokenizer.encode_ids(&text).unwrap());
    assert!(tokenizer.encode_prompt("text", &[2..5]).is_err());
    assert!(tokenizer.encode_prompt("text", &[2..3, 0..1]).is_err());
}

#[test]
fn long_literal_prompt_runs_are_cached_and_exact() {
    let dir = bpe_tokenizer(false);
    let tokenizer = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    let mut plain = tokenizer.tokenizer.clone();
    plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
    let added = tokenizer.tokenizer.get_added_tokens_decoder();

    // Multi-turn isolated prompt: control tokens outside spans, long literal runs
    // (containing fake control-token spellings) inside spans.
    let turn1_body = format!("{}<|user|><think>{}</think>{}", mixed_text(51, 3_000, usize::MAX),
        mixed_text(52, 3_000, usize::MAX), mixed_text(53, 3_000, usize::MAX));
    assert!(turn1_body.len() >= pieces::KEPT_PIECE);
    let prefix = "[gMASK]<|user|>";
    let mid = "<|assistant|></think>";
    let prompt1 = format!("{prefix}{turn1_body}{mid}");
    let span1 = prefix.len()..(prefix.len() + turn1_body.len());

    let mut expected1 = tokenizer.tokenizer.encode(prefix, false).unwrap().get_ids().to_vec();
    expected1.extend_from_slice(plain.encode(turn1_body.as_str(), false).unwrap().get_ids());
    expected1.extend_from_slice(tokenizer.tokenizer.encode(mid, false).unwrap().get_ids());

    // First encode populates 1 literal cache entry; repeated encode hits the cache with exact ids.
    assert_eq!(tokenizer.encode_prompt(&prompt1, std::slice::from_ref(&span1)).unwrap(), expected1);
    assert_eq!(tokenizer.kept.count_kind(pieces::PieceKind::Literal), 1);
    assert_eq!(tokenizer.encode_prompt(&prompt1, std::slice::from_ref(&span1)).unwrap(), expected1);
    assert_eq!(tokenizer.kept.count_kind(pieces::PieceKind::Literal), 1);
    assert_eq!(tokenizer.decode_ids(&expected1, false).unwrap().text, prompt1);

    // Growing conversation: turn 1 literal run is reused; only turn 2's long literal run is added.
    let turn2_body = format!("{}<|assistant|><think>{}", mixed_text(54, 3_000, usize::MAX),
        mixed_text(55, 3_000, usize::MAX));
    let sep = "ok<|user|>";
    let prompt2 = format!("{prompt1}{sep}{turn2_body}{mid}");
    let span2_start = prompt1.len() + sep.len();
    let span2 = span2_start..(span2_start + turn2_body.len());
    let mut expected2 = expected1.clone();
    expected2.extend_from_slice(tokenizer.tokenizer.encode(sep, false).unwrap().get_ids());
    expected2.extend_from_slice(plain.encode(turn2_body.as_str(), false).unwrap().get_ids());
    expected2.extend_from_slice(tokenizer.tokenizer.encode(mid, false).unwrap().get_ids());
    assert_eq!(tokenizer.encode_prompt(&prompt2, &[span1.clone(), span2.clone()]).unwrap(), expected2);
    assert_eq!(tokenizer.kept.count_kind(pieces::PieceKind::Literal), 2);
    assert_eq!(tokenizer.encode_prompt(&prompt2, &[span1.clone(), span2]).unwrap(), expected2);
    assert_eq!(tokenizer.kept.count_kind(pieces::PieceKind::Literal), 2);

    // A single byte mutation inside the cached literal span never returns stale ids.
    let mut mutated_body = turn1_body.clone();
    let cut = (mutated_body.len() / 2..).find(|&i| mutated_body.is_char_boundary(i)).unwrap();
    mutated_body.insert(cut, 'Z');
    let mutated_prompt = format!("{prefix}{mutated_body}{mid}");
    let mutated_span = prefix.len()..(prefix.len() + mutated_body.len());
    let mutated_ids = tokenizer.encode_prompt(&mutated_prompt, &[mutated_span]).unwrap();
    assert_ne!(mutated_ids, expected1);
    assert_eq!(tokenizer.decode_ids(&mutated_ids, false).unwrap().text, mutated_prompt);
    // Literal span itself must never emit any added-token id.
    let literal_only = tokenizer.encode_prompt(&turn1_body, &[0..turn1_body.len()]).unwrap();
    assert!(!literal_only.iter().any(|id| added.contains_key(id)));
}

#[test]
fn normal_and_literal_piece_caches_never_collide() {
    // Include a normalized added token in addition to the standard non-normalized added tokens:
    // `Pieces` leaves normalized added tokens inside normal pieces, so BOTH normal `encode_ids`
    // and literal `encode_prompt` cache the exact same long string — proving their keys are disjoint.
    let dir = bpe_tokenizer(false);
    let path = dir.path().join("tokenizer.json");
    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let norm_id = doc["model"]["vocab"].as_object().unwrap().len() + ADDED.len();
    doc["added_tokens"].as_array_mut().unwrap().push(serde_json::json!({
        "id": norm_id, "content": "<|norm_marker|>", "single_word": false,
        "lstrip": false, "rstrip": false, "normalized": true, "special": false
    }));
    std::fs::write(&path, doc.to_string()).unwrap();

    // 1. Literal cached first, then normal lookup on identical text containing `<|norm_marker|>`.
    let tok_lit_first = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    let norm_text = format!("{}<|norm_marker|>{}", mixed_text(61, pieces::LONG_TEXT / 2 + 1024, usize::MAX),
        mixed_text(62, pieces::LONG_TEXT / 2 + 1024, usize::MAX));
    assert!(norm_text.len() >= pieces::LONG_TEXT);
    let norm_id = norm_id as u32;

    let lit_ids = tok_lit_first.encode_prompt(&norm_text, &[0..norm_text.len()]).unwrap();
    assert!(!lit_ids.contains(&norm_id), "literal encode must not emit normalized added token");
    assert_eq!(tok_lit_first.kept.count_kind(pieces::PieceKind::Literal), 1);
    assert_eq!(tok_lit_first.kept.count_kind(pieces::PieceKind::Normal), 0);

    let normal_ids = tok_lit_first.encode_ids(&norm_text).unwrap();
    assert!(normal_ids.contains(&norm_id), "normal encode must not be poisoned by literal cache");
    assert_ne!(normal_ids, lit_ids);
    assert_eq!(tok_lit_first.kept.count_kind(pieces::PieceKind::Literal), 1);
    assert_eq!(tok_lit_first.kept.count_kind(pieces::PieceKind::Normal), 1);
    // Repeat both: each hits its own distinct entry cleanly.
    assert_eq!(tok_lit_first.encode_prompt(&norm_text, &[0..norm_text.len()]).unwrap(), lit_ids);
    assert_eq!(tok_lit_first.encode_ids(&norm_text).unwrap(), normal_ids);

    // 2. Normal cached first, then literal lookup on the exact same text.
    let tok_norm_first = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    assert_eq!(tok_norm_first.encode_ids(&norm_text).unwrap(), normal_ids);
    assert_eq!(tok_norm_first.kept.count_kind(pieces::PieceKind::Normal), 1);
    assert_eq!(tok_norm_first.kept.count_kind(pieces::PieceKind::Literal), 0);
    assert_eq!(tok_norm_first.encode_prompt(&norm_text, &[0..norm_text.len()]).unwrap(), lit_ids);
    assert_eq!(tok_norm_first.kept.count_kind(pieces::PieceKind::Normal), 1);
    assert_eq!(tok_norm_first.kept.count_kind(pieces::PieceKind::Literal), 1);

    // 3. Non-normalized control spellings (`<|user|>`, `<think>`) in identical long text.
    let ctrl_text = format!("{}<|user|><think>{}", mixed_text(63, pieces::LONG_TEXT / 2 + 1024, usize::MAX),
        mixed_text(64, pieces::LONG_TEXT / 2 + 1024, usize::MAX));
    let user_id = tok_lit_first.added_token_ids(&["<|user|>"])[0];
    let think_id = tok_lit_first.added_token_ids(&["<think>"])[0];
    let ctrl_lit = tok_lit_first.encode_prompt(&ctrl_text, &[0..ctrl_text.len()]).unwrap();
    assert!(!ctrl_lit.contains(&user_id) && !ctrl_lit.contains(&think_id));
    let ctrl_norm = tok_lit_first.encode_ids(&ctrl_text).unwrap();
    assert!(ctrl_norm.contains(&user_id) && ctrl_norm.contains(&think_id));
    assert_eq!(tok_lit_first.encode_prompt(&ctrl_text, &[0..ctrl_text.len()]).unwrap(), ctrl_lit);
    assert_eq!(tok_lit_first.encode_ids(&ctrl_text).unwrap(), ctrl_norm);
}

#[test]
fn literal_matcher_is_longest_nonoverlapping_and_deduplicated() {
    let tokens = LiteralTokens::new(["<a>", "other", "<a>b", "<a>", "<|image|>", "<|image|>"]
        .into_iter().map(str::to_owned));
    let text = "x<a>bother<|image|>";
    assert_eq!(tokens.spans(text, false), vec![1..5, 5..10, 10..19]);
    assert_eq!(tokens.spans(text, true), vec![10..19]);
}

#[test]
#[ignore = "requires CUTEAFD_LITERAL_SNAPSHOT"]
fn official_literal_prompt_ids_are_plain_bpe_and_not_control_ids() {
    let snapshot = PathBuf::from(std::env::var_os("CUTEAFD_LITERAL_SNAPSHOT").expect("snapshot"));
    let tokenizer = LoadedTokenizer::from_snapshot(&snapshot).unwrap();
    let matcher = LiteralTokens::from_snapshot(&snapshot).unwrap();
    let added = tokenizer.tokenizer.get_added_tokens_decoder();
    for token in added.values().filter(|token| ["image", "audio", "vision", "sentence", "User", "Assistant", "im_start", "im_end"]
        .iter().any(|word| token.content.contains(word))) {
        let spans = matcher.spans(&token.content, false);
        let ids = tokenizer.encode_prompt(&token.content, &spans).unwrap();
        assert!(!ids.iter().any(|id| added.contains_key(id)), "{}: {ids:?}", token.content);
        assert_eq!(tokenizer.decode_ids(&ids, false).unwrap().text, token.content);
        println!("literal {} -> {ids:?}", token.content);
    }
}

#[test]
fn every_family_media_marker_is_a_media_literal() {
    // Each family's media spellings, from its checkpoint's own added tokens on sparknest.
    let media = ["<|begin_of_image|>", "<|end_of_image|>", "<|image|>", "<|begin_of_video|>", "<|video|>",
        "<|begin_of_audio|>", // GLM 5.3 / Flash
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<|audio_pad|>",
        "<|audio_start|>", // Qwen 3.8
        "<|mimo_video_start|>", "<|mimo_audio_start|>", "<|mimo_audio_eod|>", // MiMo
        "<｜deepseek_image｜>", "<｜rl_image_pad｜>", "<|place_holder_mm_span_0021|>", // DeepSeek V4/V4.1
        "[IMG]", "[IMG_BREAK]", "[IMG_END]", "[AUDIO]", "[BEGIN_AUDIO]", // Mistral Large 4
        "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>", "<|patch|>", "<|soft_audio_start|>", // Muse
        "<|media_begin|>", "<|media_content|>", "<|media_end|>", "<|media_pad|>", // Kimi K3
        "<im_start>", "<im_patch>", "<im_end>", "<patch_start>", "<patch_newline>", "<patch_end>"]; // Step 5
    for marker in media { assert!(super::is_media_marker(marker), "{marker}"); }
    // Chat, tool, grounding and code tokens stay ordinary literals.
    for text in ["<|im_start|>", "<|im_end|>", "[INST]", "[THINK]", "[PREFIX]", "<|box_start|>", "<|quad_end|>",
        "<|object_ref_start|>", "<|begin_of_box|>", "<|fim_prefix|>", "<|code_prefix|>", "<think>", "<|open|>"] {
        assert!(!super::is_media_marker(text), "{text}");
    }
    let tokens = LiteralTokens::new(media.iter().chain(["[INST]", "<|im_start|>"].iter()).map(|t| t.to_string()));
    let text = media.join(" ") + " [INST] <|im_start|>";
    let found: Vec<_> = tokens.spans(&text, true).into_iter().map(|span| text[span].to_owned()).collect();
    assert_eq!(found, media.map(str::to_owned));
}

#[test]
fn literal_tokens_skip_whitespace_only_tokens_but_keep_control_and_spaced_tokens() {
    let tokens = LiteralTokens::new(
        [
            "\n",
            "\n\n",
            "\t",
            "\t\t",
            "   ",
            "<ctrl4>",
            "<ctrl100>",
            "]<]start of image[>[",
        ]
        .into_iter()
        .map(str::to_owned),
    );
    let text = "First line.\nSecond line.\n\n\t\t   Indented\n<ctrl4> and ]<]start of image[>[ <ctrl100>";
    let all_matches: Vec<_> = tokens
        .spans(text, false)
        .into_iter()
        .map(|span| &text[span])
        .collect();
    assert_eq!(all_matches, vec!["<ctrl4>", "]<]start of image[>[", "<ctrl100>"]);

    let media_matches: Vec<_> = tokens
        .spans(text, true)
        .into_iter()
        .map(|span| &text[span])
        .collect();
    assert_eq!(media_matches, vec!["]<]start of image[>["]);
}
