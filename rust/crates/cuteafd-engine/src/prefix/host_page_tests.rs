// Which snapshots share a page in the host tier (#1726, #1732): those that hold the same device page or
// were restored from the same host page, never two requests that computed the same tokens themselves.

/// Host pages in use: `bytes_used` without the marks.
fn host_pages(cache: &PrefixCache<Shared>) -> u64 {
    let host = cache.stats().host.unwrap();
    (host.bytes_used - host.resident_snapshots * (WINDOW * ROW) as u64) / (ROWS * ROW) as u64
}

/// Two requests compute the same leading pages, each in its own way, so with other bytes (an [`Fake::epoch`]
/// stands for a prefill shape, or for decode instead of prefill). Whichever came first, each snapshot
/// comes back whole from the host as its own request left it: the fake checks every row.
#[test]
fn requests_that_compute_the_same_pages_get_their_own_back_from_the_host() {
    let common = seq(100, 5 * ROWS);
    let request = |epoch: u32| {
        // The earlier request is short, the long one ends inside a page.
        let mut tokens = common.clone();
        tokens.extend(seq(1000 * (epoch + 1), if epoch == 0 { 2 } else { 4 * ROWS + 3 }));
        tokens
    };
    for order in [[0, 1], [1, 0]] {
        let fake = Fake::new(48, 2, 2);
        let mut cache = cache(&fake, 4, 1 << 20);
        for epoch in order {
            fake.epoch.set(epoch);
            let prompt = request(epoch);
            let (resume, _, p) = serve(&mut cache, &fake, 0, &prompt, &[7, 8, 9], prompt.len() + 3);
            assert_eq!(resume, 0);
            settle(&mut cache, &fake);
            cache.release(&fake, &p.pages).unwrap();
            cache.clear(&fake).unwrap();
        }
        for epoch in [0, 1] {
            fake.epoch.set(epoch);
            let mut next = request(epoch);
            next.extend([7, 8, 9, 10]);
            let mut hit = cache.admit(&fake, &next, next.len(), false,
                |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
            assert_eq!((hit.resume, hit.source.unwrap().host), (next.len() - 1, true));
            fake.forward(&mut hit.placement, &next).unwrap_or_else(|row| panic!("order {order:?}, request {epoch}: {row}"));
            cache.release(&fake, &hit.placement.pages).unwrap();
            cache.clear(&fake).unwrap();
        }
    }
}

/// Conversations behind one shared start keep one host copy of it: while they follow one another on the
/// device, and when several of them come back from the host at the same time, each into its own device pages.
#[test]
fn conversations_that_go_on_from_one_start_share_its_host_pages() {
    for together in [1, 3] {
        let fake = Fake::new(together * 700, 4, 2);
        let mut cache = cache(&fake, 16, 1 << 20);
        let mut chats: Vec<_> = (0..3).map(conversation).collect();
        for prompt in &mut chats {
            let (_, _, p) = admit_new(&mut cache, &fake, 0, prompt);
            *prompt = finish(&mut cache, &fake, p, prompt, true);
            settle(&mut cache, &fake);
        }
        let start = (SYSTEM / ROWS) as u64;
        let before = host_pages(&cache);
        assert!(before < 2 * start, "{before} pages");
        cache.clear(&fake).unwrap();
        for group in chats.chunks_mut(together) {
            let live: Vec<_> = group.iter_mut().enumerate().map(|(ring, tokens)| {
                let end = tokens.len();
                tokens.extend(seq(95_000, 9));
                let (resume, host, p) = admit_new(&mut cache, &fake, ring, tokens);
                assert_eq!((resume, host), (end, true));
                p
            }).collect();
            for (tokens, p) in group.iter_mut().zip(live) {
                finish(&mut cache, &fake, p, tokens, true);
                settle(&mut cache, &fake);
            }
            cache.clear(&fake).unwrap();
        }
        // Nine more tokens and three of an answer each: a few pages, not the start again.
        let grown = host_pages(&cache) - before;
        assert!(grown <= 3 * 8, "{together} together: {grown} more pages, the start has {start}");
    }
}

/// A diagnostic request restores its own snapshot from the host while other prompts stay on the device.
#[test]
fn a_request_left_to_the_host_takes_no_device_snapshot() {
    let fake = Fake::new(48, 4, 4);
    let mut cache = cache(&fake, 4, 1 << 20);
    let prompts = [seq(100, 4 * ROWS + 1), seq(500, 4 * ROWS + 1)];
    for prompt in &prompts {
        let (_, _, p) = serve(&mut cache, &fake, 0, prompt, &[], prompt.len() + 1);
        cache.release(&fake, &p.pages).unwrap();
    }
    cache.leave_to_host(&fake, &prompts[0], &[]).unwrap();
    assert_eq!(cache.stats().evictions, 1);
    // The second prompt adds no promotion: its device snapshot is still there.
    for prompt in &prompts {
        let (resume, _, p) = admit_new(&mut cache, &fake, 1, prompt);
        assert_eq!((resume, cache.stats().host_promotions), (prompt.len(), 1));
        cache.release(&fake, &p.pages).unwrap();
    }
}
