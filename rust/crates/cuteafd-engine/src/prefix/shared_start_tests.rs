// The snapshot at the start of the first user message (#1298): what later conversations restore,
// what it costs, and that it never displaces its own request's prompt or turn end.
use super::points::{first_header, plan_shared};

const USER: [u32; 2] = [7, 3];
const SYSTEM: usize = 1101; // ends inside a page

/// A prompt behind the common system part; the user header itself is common too.
fn conversation(user: u32) -> Vec<u32> {
    let mut prompt = seq(100, SYSTEM);
    prompt.extend(USER);
    prompt.extend(seq(10_000 + user * 1000, 40));
    prompt
}

fn admit_new(cache: &mut PrefixCache<Shared>, fake: &Fake, ring: usize, prompt: &[u32]) -> (usize, bool, Placement) {
    let admitted = cache.admit(fake, prompt, prompt.len() + 8, false,
        |pages| Placement { pages, ring, len: 0, ring_from: 0 }).unwrap();
    (admitted.resume, admitted.source.is_some_and(|source| source.host), admitted.placement)
}

/// Prefill, points, prompt end and a turn of three tokens, as the shared scheduler does them.
/// Every forward checks that all rows before it are those of an uncached prefill.
fn finish(cache: &mut PrefixCache<Shared>, fake: &Fake, mut p: Placement, prompt: &[u32], point: bool) -> Vec<u32> {
    let shared = if point { first_header(prompt, &USER) } else { None };
    let plan = plan_shared(p.len, prompt.len(), |_| 512, &[], shared, 0, 1, PointPolicy::default(), &[]);
    let mut logits = Vec::new();
    for (index, &end) in plan.chunks.iter().enumerate() {
        logits = fake.forward(&mut p, &prompt[..end]).unwrap();
        for &(_, at) in plan.points.iter().filter(|&&(chunk, _)| chunk == index) {
            assert!(cache.capture(fake, SnapshotKind::Prompt, &prompt[..at], &p, After::default()).unwrap());
        }
    }
    cache.capture(fake, SnapshotKind::Prompt, prompt, &p, After::from_logits(&logits, true)).unwrap();
    let mut turn = prompt.to_vec();
    turn.extend(seq(90_000, 3));
    let logits = fake.forward(&mut p, &turn).unwrap();
    cache.capture(fake, SnapshotKind::Turn, &turn, &p, After::from_logits(&logits, true)).unwrap();
    cache.release(fake, &p.pages).unwrap();
    turn
}

fn settle(cache: &mut PrefixCache<Shared>, fake: &Fake) {
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
}

#[test]
fn a_second_conversation_restores_the_shared_start_and_adds_no_snapshot_of_it() {
    for host in [false, true] {
        let fake = Fake::new(1200, 4, if host { 2 } else { 16 });
        let mut cache = if host { cache(&fake, 16, 1 << 20) } else {
            PrefixCache::new(fake.layout(), config(16, fake.slots), None).unwrap()
        };
        for user in 0..3 {
            let prompt = conversation(user);
            let (resume, _, p) = admit_new(&mut cache, &fake, 0, &prompt);
            // Not the two header tokens behind it: only the snapshot's exact end can be restored.
            assert_eq!(resume, if user == 0 { 0 } else { SYSTEM });
            let turn = finish(&mut cache, &fake, p, &prompt, true);
            settle(&mut cache, &fake);
            assert_eq!(cache.stats().entries_prompt, 2 + user as usize, "one start, one end per conversation");
            // The follow-up turn goes on at the turn end and plans no point.
            let mut next = turn.clone();
            next.extend(seq(95_000, 9));
            assert_eq!(cache.peek_media(&next, &[], false), turn.len());
            let plan = plan_shared(turn.len(), next.len(), |_| 512, &[], first_header(&next, &USER), 0, 1, PointPolicy::default(), &[]);
            assert!(plan.points.is_empty());
        }
    }
}

#[test]
fn conversations_that_start_together_keep_one_snapshot_of_their_start() {
    let used = |together: bool| {
        let fake = Fake::new(2400, 4, 2);
        let mut cache = cache(&fake, 16, 1 << 20);
        let prompts = [conversation(0), conversation(1)];
        if together {
            let placed: Vec<_> = prompts.iter().enumerate().map(|(ring, prompt)| {
                let (resume, _, p) = admit_new(&mut cache, &fake, ring, prompt);
                assert_eq!(resume, 0, "looked up before the other one captured");
                p
            }).collect();
            for (p, prompt) in placed.into_iter().zip(&prompts) { finish(&mut cache, &fake, p, prompt, true); }
        } else {
            for prompt in &prompts {
                let (_, _, p) = admit_new(&mut cache, &fake, 0, prompt);
                finish(&mut cache, &fake, p, prompt, true);
            }
        }
        settle(&mut cache, &fake);
        let stats = cache.stats();
        assert_eq!((stats.entries_prompt, stats.entries_turn), (3, 2));
        assert_eq!(stats.marks_in_use + stats.marks_on_host, 5, "one mark for the start, one per end");
        assert_eq!(stats.capture_skips, 0);
        stats.host.unwrap().bytes_used
    };
    // Two that both computed the start keep its 275 full pages twice. The scheduler lets the second wait for the
    // snapshot instead (`maybe_follow`).
    let start = (SYSTEM / ROWS * ROWS * ROW) as u64;
    assert_eq!(used(true), used(false) + start, "each request that computed the start keeps its own pages");
}

#[test]
fn the_shared_start_never_costs_its_request_the_prompt_or_turn_end() {
    // Host off: from a single mark slot and a single entry a kind; host on: its two staging slots.
    let cases = [(false, 1, 1), (false, 1, 16), (false, 2, 1), (false, 2, 16), (false, 3, 16), (true, 2, 1), (true, 2, 16)];
    for (host, slots, entries) in cases {
        let kept = |point: bool| {
            let fake = Fake::new(1200, 4, slots);
            let mut cache = if host { cache(&fake, entries, 1 << 20) } else {
                PrefixCache::new(fake.layout(), config(entries, slots), None).unwrap()
            };
            let prompt = conversation(0);
            let (_, _, p) = admit_new(&mut cache, &fake, 0, &prompt);
            let turn = finish(&mut cache, &fake, p, &prompt, point);
            assert_eq!(cache.stats().capture_skips, 0);
            [&prompt, &turn].map(|end| {
                let mut next = end.clone();
                next.push(1);
                cache.peek_media(&next, &[], false) == end.len()
            })
        };
        let (with, without) = (kept(true), kept(false));
        assert_eq!(with, without, "host {host}, {slots} slots, {entries} entries: [prompt end, turn end]");
        assert!(with[1]);
    }
}

#[test]
fn host_pressure_drops_conversation_ends_before_the_shared_start() {
    let fake = Fake::new(4000, 4, 2);
    // The start takes about 139 chunks of 64 bytes, each conversation about eight more.
    let host = HostConfig { bytes: 190 * 64, chunk_bytes: 64, min_tokens: 1, ..HostConfig::default() };
    let mut cache = PrefixCache::new(fake.layout(), config(40, fake.slots), Some((host, Shared(fake.mem.clone())))).unwrap();
    let mut cold_skips = 0;
    for user in 0..20 {
        let prompt = conversation(user);
        let (resume, _, p) = admit_new(&mut cache, &fake, 0, &prompt);
        assert_eq!(resume, if user == 0 { 0 } else { SYSTEM }, "conversation {user}");
        let mut next = finish(&mut cache, &fake, p, &prompt, true);
        settle(&mut cache, &fake);
        let end = next.len();
        next.push(1);
        assert_eq!(cache.peek_media(&next, &[], false), end, "conversation {user} keeps its own turn end");
        // No time passes here between the start and the first prompt end: pages still being
        // written can't be shared yet, and this quota has no room for the start twice.
        if user == 0 { cold_skips = cache.stats().host_store_skips; }
    }
    let stats = cache.stats();
    assert!(stats.host.as_ref().unwrap().host_evictions > 0, "no pressure: {stats:?}");
    assert_eq!(stats.host_store_skips, cold_skips, "the common start must not block the room its conversations need");
    // Nothing left on the device: the start comes back from the host, byte for byte.
    cache.clear(&fake).unwrap();
    let prompt = conversation(50);
    let (resume, from_host, p) = admit_new(&mut cache, &fake, 1, &prompt);
    assert_eq!((resume, from_host), (SYSTEM, true));
    finish(&mut cache, &fake, p, &prompt, true);
    let mut first = conversation(0);
    first.push(1);
    assert_eq!(cache.peek_media(&first, &[], false), SYSTEM, "the oldest conversation's own end is gone");
}

#[test]
fn host_pressure_spares_the_other_live_conversations() {
    let fake = Fake::new(4000, 4, 2);
    let host = HostConfig { bytes: 190 * 64, chunk_bytes: 64, min_tokens: 1, ..HostConfig::default() };
    let mut cache = PrefixCache::new(fake.layout(), config(40, fake.slots), Some((host, Shared(fake.mem.clone())))).unwrap();
    // One conversation stays live on its own turn end while others fill the host tier.
    let (_, _, p) = admit_new(&mut cache, &fake, 0, &conversation(0));
    let turn = finish(&mut cache, &fake, p, &conversation(0), true);
    settle(&mut cache, &fake);
    let mut next = turn.clone();
    next.extend(seq(95_000, 9));
    let (resume, _, mut live) = admit_new(&mut cache, &fake, 1, &next);
    assert_eq!(resume, turn.len());
    for user in 1..20 {
        let prompt = conversation(user);
        let (_, _, p) = admit_new(&mut cache, &fake, 0, &prompt);
        finish(&mut cache, &fake, p, &prompt, true);
        settle(&mut cache, &fake);
    }
    assert!(cache.stats().host.unwrap().host_evictions > 0);
    assert_eq!(cache.peek_media(&next, &[], false), turn.len());
    fake.forward(&mut live, &next).unwrap();
    cache.release(&fake, &live.pages).unwrap();
}

#[test]
fn follower_forks_at_capture_while_producer_still_owns_the_partial_page() {
    for host in [false, true] {
        let fake = Fake::new(2400, 4, 2);
        let mut cache = if host { cache(&fake, 16, 1 << 20) } else {
            PrefixCache::new(fake.layout(), config(16, fake.slots), None).unwrap()
        };
        let (a, b) = (conversation(0), conversation(1));
        let (_, _, mut producer) = admit_new(&mut cache, &fake, 0, &a);
        assert_eq!(cache.peek_media(&b, &[], false), 0);
        fake.forward(&mut producer, &a[..SYSTEM]).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Prompt, &a[..SYSTEM], &producer, After::default()).unwrap());

        // No settlement or producer retirement between capture and admission.
        let (resume, _, mut follower) = admit_new(&mut cache, &fake, 1, &b);
        assert_eq!(resume, SYSTEM);
        fake.forward(&mut producer, &a).unwrap();
        fake.forward(&mut follower, &b).unwrap();
        // Recheck both histories after the two divergent writes.
        fake.forward(&mut producer, &a).unwrap();
        fake.forward(&mut follower, &b).unwrap();
        cache.release(&fake, &producer.pages).unwrap();
        cache.release(&fake, &follower.pages).unwrap();
    }
}
