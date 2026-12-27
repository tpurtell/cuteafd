//! The dump on the CPU fixture, whose programs compute nothing: a stand-in writes the numbers of every layer into the
//! engine's own buffers where the layer would have left them.
use super::*;
use crate::families::ling33::{
    golden::GoldenArgs,
    layers::{Kernel, Op, Schedule, Value as Field, Weight},
    scheduler::fixture::{on_cards, Launched, Rig, Setup, MARKS},
};
use crate::shared::{prefill_pipeline::prefill_units, qwen::scheduler::seal_appends};
use clap::Parser;
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_ling33::families::ling33::{testing::official_config, Ling33Config};
use serde_json::json;
use std::cell::Cell;

/// Rows of the prompt, and the ones among them whose states are kept.
const ROWS: usize = 100;
const FIRST: usize = ROWS - KEPT;

fn text() -> Vec<u32> { (0..ROWS as u32).map(|n| 3 + n % 200).collect() }

/// The bits of a BF16 number of row `row` after `layer`, another one for every layer, row and neighbour.
fn state(layer: usize, row: usize, column: usize) -> u16 { ((layer + 1) << 12 | (row % 32) << 7 | column % 128) as u16 }
fn route(layer: usize, row: usize, n: usize) -> i32 { (layer * 100_000 + row * 10 + n) as i32 }

/// Writes what a layer would leave into the buffers of its step, then lets the recorder read them.
struct Painted<'a> {
    inner: Box<dyn Taps + 'a>,
    library: &'a NativeLibrary,
    hidden: usize,
    topk: usize,
    /// By wave: the streams and the routes on GPU 0.
    planes: [(Buffer, Buffer); 2],
    /// The first row of the call in the prompt. A decode step moves it on after its last layer.
    row: Rc<Cell<usize>>,
    layers: usize,
}

impl Taps for Painted<'_> {
    fn tap(&self, boundary: usize, hidden: Buffer, normed: Option<Buffer>, rows: TapRows) -> Result<()> {
        let wave = self.planes.iter().position(|(own, _)| own.ptr == hidden.ptr).context("not GPU 0's stream of a step or a unit")?;
        assert_eq!(normed.is_some(), boundary == self.layers);
        let (first, count) = (self.row.get(), if wave == 0 { 1 } else { ROWS });
        let each = |columns: usize| (0..count).flat_map(move |row| (0..columns).map(move |column| (first + row, column)));
        let states = each(self.hidden).flat_map(|(row, column)| state(boundary - 1, row, column).to_le_bytes()).collect::<Vec<_>>();
        let routes = each(self.topk).flat_map(|(row, n)| route(boundary - 1, row, n).to_le_bytes()).collect::<Vec<_>>();
        self.library.copy_h2d(view(hidden, 0, states.len())?, &states)?;
        self.library.copy_h2d(view(self.planes[wave].1, 0, routes.len())?, &routes)?;
        if wave == 0 && boundary == self.layers { self.row.set(first + 1); }
        self.inner.tap(boundary, hidden, normed, rows)
    }
}

fn with_gpus(gpus: usize, run: impl for<'a> FnOnce(Rig<'a>) -> Result<()>) -> Result<()> { with_records(gpus, MlaKvLayout::Fp8, run) }

fn with_records(gpus: usize, kv: MlaKvLayout, run: impl for<'a> FnOnce(Rig<'a>) -> Result<()>) -> Result<()> {
    on_cards(Setup { gpus, waves: if kv.is_bms() { 1 } else { 2 }, plan: |_, planned| planned, marks: MARKS, sparks: &[], kv }, run)
}

fn read(path: &Path) -> Result<(Value, Vec<u8>)> {
    let bytes = std::fs::read(path)?;
    let end = 8 + u64::from_le_bytes(bytes[..8].try_into()?) as usize;
    assert_eq!(end % 8, 0);
    let header: Value = serde_json::from_slice(&bytes[8..end])?;
    let mut expected = serde_json::to_vec(&header)?;
    expected.resize(expected.len().next_multiple_of(8), b' ');
    assert_eq!(&bytes[8..end], expected.as_slice());
    Ok((header, bytes[end..].to_vec()))
}

/// Both files have every layer once, in the right shapes, with the numbers that were in the buffers of GPU 0 at the end of the
/// layer: of the prompt's last rows, and of the rows that were decoded one by one.
#[test]
fn a_file_has_the_numbers_of_every_layer() -> Result<()> {
    for gpus in [1, 2] {
        with_gpus(gpus, |mut rig| {
            let library = rig.fixture().1;
            let (layers, hidden, topk, vocab) = (rig.cfg().layers, rig.cfg().hidden, rig.cfg().topk, rig.cfg().vocab);
            let recording = attach(&mut rig.backend);
            let row = Rc::new(Cell::new(0));
            let plane = |wave| -> Result<_> { Ok((rig.backend.engine().buffer(0, wave, Buf::Hidden)?, rig.backend.engine().buffer(0, wave, Buf::RouteIds)?)) };
            let planes = [plane(0)?, plane(1)?];
            let inner = rig.backend.host().taps.take().context("no recorder")?;
            rig.backend.host().taps = Some(Box::new(Painted { inner, library, hidden, topk, planes, row: row.clone(), layers }));
            let dir = tempfile::tempdir()?;
            for decoded in [false, true] {
                row.set(if decoded { FIRST } else { 0 });
                let dump = record(&rig.backend, &recording, &text(), decoded, usize::from(decoded), None)?;
                let path = dir.path().join(format!("{decoded}.safetensors"));
                write(&path, &dump, &[("mode", "test".into())])?;
                assert!(write(&path, &dump, &[]).is_err(), "a file that is there is written over");

                let (header, data) = read(&path)?;
                let part = |name: &str| -> (&Value, &[u8]) {
                    let entry = &header[name];
                    let at = |n: usize| entry["data_offsets"][n].as_u64().unwrap() as usize;
                    (entry, &data[at(0)..at(1)])
                };
                // The prefill keeps the logits of its last 64 rows, as many as a step may have.
                let (routed, scored) = if decoded { (KEPT, KEPT) } else { (ROWS, 64) };
                let first = ROWS - routed;
                let mut names = vec!["__metadata__".to_owned(), "tokens".into(), "logits.top_ids".into(), "logits.top_values".into()];
                assert_eq!(header["__metadata__"], json!({ "mode": "test" }));
                let (entry, bytes) = part("tokens");
                assert_eq!((&entry["dtype"], &entry["shape"]), (&json!("I32"), &json!([ROWS])));
                assert_eq!(bytes, text().iter().flat_map(|token| token.to_le_bytes()).collect::<Vec<_>>());
                for (name, dtype) in [("logits.top_ids", "I32"), ("logits.top_values", "F32")] {
                    assert_eq!((&part(name).0["dtype"], &part(name).0["shape"]), (&json!(dtype), &json!([scored, vocab.min(TOP)])));
                }
                for layer in 0..layers {
                    let name = format!("layer.{layer}.hidden");
                    let (entry, bytes) = part(&name);
                    assert_eq!((&entry["dtype"], &entry["shape"]), (&json!("F32"), &json!([KEPT, hidden])));
                    let wanted = (FIRST..ROWS).flat_map(|row| (0..hidden).map(move |column| (row, column)))
                        .flat_map(|(row, column)| (u32::from(state(layer, row, column)) << 16).to_le_bytes()).collect::<Vec<_>>();
                    assert!(bytes == wanted, "{name} on {gpus} GPUs, decoded {decoded}");
                    names.push(name);
                    if !rig.cfg().is_moe(layer) { continue; }
                    let name = format!("layer.{layer}.experts");
                    let (entry, bytes) = part(&name);
                    assert_eq!((&entry["dtype"], &entry["shape"]), (&json!("I32"), &json!([routed, topk])));
                    let wanted = (first..ROWS).flat_map(|row| (0..topk).flat_map(move |n| route(layer, row, n).to_le_bytes())).collect::<Vec<_>>();
                    assert!(bytes == wanted, "{name} on {gpus} GPUs, decoded {decoded}");
                    names.push(name);
                }
                names.sort();
                let mut found = header.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
                found.sort();
                assert_eq!(found, names);
                assert_eq!(header.as_object().unwrap().values().filter_map(|entry| entry["data_offsets"][1].as_u64()).max(), Some(data.len() as u64));
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// The places of a prompt with an image: T, H and W of row `row`, each another number.
struct Places(Cell<usize>);

impl RowPositions for Places {
    fn rows(&self, start: usize, rows: usize) -> Result<Vec<i64>> {
        self.0.set(self.0.get() + 1);
        Ok((start..start + rows).flat_map(|row| [row as i64, 1000 + row as i64, 2000 + row as i64]).collect())
    }
}

/// With an image the request runs with the image's rows and its places, prefilled and decoded, and the file also has what
/// the tower gave for the rows of the image and the places of all rows, one axis after the other.
#[test]
fn a_file_with_an_image_has_what_the_tower_gave_and_the_places_of_the_rows() -> Result<()> {
    use cuteafd_engine::media::EmbeddingCache;
    use cuteafd_loader_io::media::ImageKey;
    with_gpus(1, |mut rig| {
        let hidden = rig.cfg().hidden;
        let recording = attach(&mut rig.backend);
        // Six rows of an image from row 10 on, each number of them another BF16 value.
        let (key, features) = (ImageKey([7; 32]), (0..6 * hidden).flat_map(|n| (0x3c00 + n as u16 % 512).to_le_bytes()).collect::<Vec<u8>>());
        let mut cache = EmbeddingCache::new(features.len());
        let pin = cache.reserve(key, features.len())?;
        let mut media = RequestMedia::new(vec![cuteafd_core::MediaSpan { start: 10, len: 6, key: key.into() }], hidden, ROWS)?;
        media.attach(cache.complete(key, features.clone().into())?)?;
        drop(pin);
        let places = Rc::new(Places(Cell::new(0)));
        let seen = Seen { media, positions: places.clone() };
        let dir = tempfile::tempdir()?;
        for decoded in [false, true] {
            let asked = places.0.get();
            let dump = record(&rig.backend, &recording, &text(), decoded, usize::from(decoded), Some(&seen))?;
            // The calls of the request asked for their rows' places, and the file for all of them once.
            assert!(places.0.get() >= asked + 2, "decoded {decoded}: {} calls for places", places.0.get() - asked);
            let path = dir.path().join(format!("{decoded}.safetensors"));
            write(&path, &dump, &[])?;
            let (header, data) = read(&path)?;
            let part = |name: &str| -> (&Value, &[u8]) {
                let entry = &header[name];
                (entry, &data[entry["data_offsets"][0].as_u64().unwrap() as usize..entry["data_offsets"][1].as_u64().unwrap() as usize])
            };
            let (entry, bytes) = part("projected");
            assert_eq!((&entry["dtype"], &entry["shape"]), (&json!("F32"), &json!([6, hidden])));
            assert!(bytes == features.chunks_exact(2).flat_map(|value| bf16(value).to_le_bytes()).collect::<Vec<_>>(), "decoded {decoded}");
            let (entry, bytes) = part("positions");
            assert_eq!((&entry["dtype"], &entry["shape"]), (&json!("I32"), &json!([3, ROWS])));
            let wanted = [0, 1000, 2000].into_iter().flat_map(|axis| (0..ROWS as i32).flat_map(move |row| (axis + row).to_le_bytes())).collect::<Vec<_>>();
            assert!(bytes == wanted, "decoded {decoded}");
            assert_eq!(header["layer.0.hidden"]["shape"], json!([KEPT, hidden]));
        }
        // Without an image the file has neither.
        let plain = record(&rig.backend, &recording, &text(), false, 0, None)?;
        assert!(plain.vision.is_none());
        Ok(())
    })
}

/// Every launch with its operands, and every copy between the GPUs, is the same with the dump and without it, in the same
/// order. Without it the list has no taps. The decoded rows go over the end of a page, which BMS records seal there.
#[test]
fn the_launches_are_the_same_with_the_dump_and_without() -> Result<()> {
    const ROWS: usize = 130;
    const FIRST: usize = ROWS - KEPT;
    let text = || (0..ROWS as u32).map(|n| 3 + n % 200).collect::<Vec<_>>();
    for (gpus, kv) in [1, 2].into_iter().flat_map(|gpus| [MlaKvLayout::Fp8, MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8].map(|kv| (gpus, kv))) {
        with_records(gpus, kv, |mut rig| {
            let (fixture, library) = rig.fixture();
            let queued = |rig: &Rig<'_>, run: &mut dyn FnMut() -> Result<()>| -> Result<(Vec<Launched>, Vec<[usize; 5]>)> {
                rig.backend.engine().drain()?;
                fixture.forget_peer_operations(library)?;
                rig.record()?;
                run()?;
                let launched = rig.all_launched()?;
                let copies = fixture.peer_operations(library)?.into_iter().map(|op| [op.stream, op.dst, op.src, op.bytes, op.flag]).collect();
                Ok((launched, copies))
            };
            assert!(rig.backend.host().taps.is_none() && !rig.backend.engine().list.ops.iter().any(|op| matches!(op, Op::Tap { .. })));
            let plain = rig.backend.engine().list.ops.clone();
            // The calls of a dump, as a request makes them.
            let mut without = Vec::new();
            for decoded in [false, true] {
                without.push(queued(&rig, &mut || {
                    let (backend, tokens) = (&rig.backend, text());
                    let mut pool = RefPagePool::new(backend.engine().layout.units(), UNIT_ROWS);
                    let mut request = backend.placement(pool.alloc(pools::units(ROWS)).context("units")?, 0);
                    if !decoded { return backend.prefill_tapped(&mut request, &tokens, 64, Vec::new(), &pool).map(drop); }
                    backend.prefill_device(&mut request, &tokens[..FIRST], 0, &pool)?;
                    tokens[FIRST..].chunks(1).try_for_each(|token| {
                        backend.score_device(&mut [(&mut request, token)], &pool)?;
                        seal_appends(backend, UNIT_ROWS, [(&request, request.len - 1..request.len)])
                    })
                })?);
            }
            // Rows 122 to 129 complete the second page: one seal for all MLA layers of a GPU, before the next row's first launch.
            let seals = without[1].0.iter().enumerate().filter(|(_, launch)| launch.name.contains("bms_seal")).map(|(at, _)| at).collect::<Vec<_>>();
            let prefilled = without[1].0.iter().rposition(|launch| launch.name.contains("prefill")).context("no prefill")?;
            assert_eq!(seals.iter().filter(|&&at| at > prefilled).count(), if kv.is_bms() { 2 } else { 0 }, "{kv} on {gpus} GPUs");
            let recording = attach(&mut rig.backend);
            for (decoded, without) in [false, true].into_iter().zip(&without) {
                let with = queued(&rig, &mut || record(&rig.backend, &recording, &text(), decoded, 0, None).map(drop))?;
                assert!(!with.0.is_empty() && with.1.is_empty() == (gpus == 1));
                // Which receive buffer an exchange uses goes on from call to call, so both have to begin with the same one.
                assert!(with == *without, "other launches or copies with {kv} on {gpus} GPUs, decoded {decoded}");
            }
            let tapped = &rig.backend.engine().list.ops;
            assert_eq!(tapped.iter().filter(|op| !matches!(op, Op::Tap { .. })).cloned().collect::<Vec<_>>(), plain);
            Ok(())
        })?;
    }
    Ok(())
}

/// In the list of the real model a tap comes once after each of the 72 layers, on GPU 0, right behind the launch that adds
/// the layer's last output to the stream, and the routes of that layer are still the last ones.
#[test]
fn a_tap_sees_the_stream_after_its_layer() -> Result<()> {
    let cfg = Ling33Config::from_hf(&official_config())?;
    for gpus in [1, 2] {
        let list = Schedule::new(&cfg, gpus, &(1..=cfg.layers).collect::<Vec<_>>());
        let (mut next, mut routed) = (1, None);
        for (at, op) in list.ops.iter().enumerate() {
            match *op {
                Op::SelectRoutes { layer } => routed = Some(layer),
                Op::Tap { boundary } => {
                    assert_eq!(boundary, next);
                    next += 1;
                    let weight = if boundary == cfg.layers { Weight::FinalNorm } else { Weight::InputNorm(boundary) };
                    assert!(matches!(&list.ops[at - 1], Op::Program { kernel: Kernel::Norm, pointers, scalars }
                        if pointers.contains(&("residual", Buf::Hidden)) && pointers.contains(&("delta0", Buf::Delta))
                            && pointers.contains(&("weight", Buf::Weight(weight))) && scalars.contains(&Field::Fixed(1))), "before the tap {boundary}");
                    if cfg.is_moe(boundary - 1) { assert_eq!(routed, Some(boundary - 1)); }
                    assert!(list.runs_on(at, 0) && !list.runs_on(at, 1));
                    // The last launch of the layer before, or its exchange, lies before that norm.
                    assert!(list.layers[boundary - 1].front.start < at - 1 && list.layers[boundary - 1].land.end == at - 1);
                }
                _ => {}
            }
        }
        assert_eq!(next, 73);
    }
    Ok(())
}

#[test]
fn the_highest_logits_come_first() {
    let mut row = vec![0.0; TOP + 5];
    (row[7], row[3], row[9], row[TOP + 4]) = (2.0, 2.0, -1.0, 5.0);
    let (ids, values) = top(&row);
    assert_eq!((ids.len(), &ids[..5], &values[..5]), (TOP, &[TOP as i32 + 4, 3, 7, 0, 1][..], &[5.0, 2.0, 2.0, 0.0, 0.0][..]));
    assert!(!ids.contains(&9));
    assert_eq!(top(&[1.0, 3.0]), (vec![1, 0], vec![3.0, 1.0]));
}

#[test]
fn token_files_are_lists_or_cases() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let of = |value: Value, decoded: bool| -> Result<Vec<u32>> {
        let path = dir.path().join("tokens.json");
        std::fs::write(&path, value.to_string())?;
        tokens(&path, decoded)
    };
    let ids = (5..13).collect::<Vec<u32>>();
    assert_eq!(of(json!(ids), false)?, ids);
    assert_eq!(of(json!({ "rendered": "<role>", "tokens": ids, "template_sha256": "5c" }), false)?, ids);
    for (value, decoded, message) in [(json!(ids), true, "8 ids"), (json!(vec![1; 257]), false, "257 ids"), (json!([]), false, "0 ids"),
        (json!({ "rendered": "" }), false, "no JSON list"), (json!([-1, 2, 3, 4, 5, 6, 7, 8]), false, "no JSON list")] {
        let error = format!("{:#}", of(value, decoded).expect_err(message));
        assert!(error.contains(message), "{error}");
    }
    Ok(())
}

/// The routes of a prefill are read from the first flight slot, so no dump may be cut into two units.
#[test]
fn a_dump_is_one_unit_and_short_ones_keep_every_logit() -> Result<()> {
    for (unit, waves) in [(256, 1), (256, 4), (1024, 4), (2752, 3)] {
        for rows in KEPT..=MOST { assert_eq!(prefill_units(rows, unit, waves, MIN_ROWS)?, [0..rows], "{unit} x {waves}"); }
    }
    with_gpus(1, |mut rig| {
        let recording = attach(&mut rig.backend);
        let kept = rig.cfg().vocab.min(TOP);
        for (rows, scored) in [(KEPT, KEPT), (21, 21), (MOST, 64)] {
            let tokens = (0..rows as u32).map(|n| 3 + n % 200).collect::<Vec<_>>();
            assert_eq!(record(&rig.backend, &recording, &tokens, false, 0, None)?.top_ids.len(), scored * kept);
        }
        assert!(record(&rig.backend, &recording, &[1; MOST + 1], false, 0, None).is_err());
        Ok(())
    })
}

#[test]
fn a_dump_takes_the_place_of_the_checks() {
    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        args: GoldenArgs,
    }
    let parse = |flags: &[&str]| Line::try_parse_from(["ling33-golden", "--snapshot", "/s", "--native-lib", "/n.so"].iter().chain(flags));
    let dump = parse(&["--dump-hidden", "a", "--dump-tokens", "t", "--dump-decode", "b"]).unwrap_or_else(|error| panic!("{error}")).args.dump;
    assert!(dump.dump_hidden.is_some() && dump.dump_tokens.is_some() && dump.dump_decode.is_some());
    assert!(parse(&[]).is_ok_and(|line| line.args.dump.dump_hidden.is_none()));
    for flags in [&["--dump-hidden", "a"][..], &["--dump-tokens", "t"], &["--dump-decode", "b"],
        &["--dump-hidden", "a", "--dump-tokens", "t", "--report", "r"], &["--dump-hidden", "a", "--dump-tokens", "t", "--tokens", "t"]] {
        assert!(parse(flags).is_err(), "{flags:?}");
    }
}
