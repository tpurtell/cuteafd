//! What the tests of the cache and of the families share.
use super::*;
use crate::{formats::fitq2::RoutedLayerStaging, placement::expert_cache::Fitq2PartialCacheAdmission};

impl SavedUse {
    /// The saved use in `dir` of a package that exists by name only.
    pub fn for_test(dir: &Path, name: &str, routed: &[usize], experts: usize) -> Self {
        Self::open(dir, Package { name: name.into(), bytes: 1, layers: routed.len(), experts }, routed)
    }

    /// Waves and appearances of a layer.
    pub fn layer(&self, layer: usize) -> Option<(f64, &[f64])> {
        self.record.layers.iter().find(|l| l.layer == layer).map(|l| (l.seen, l.uses.as_slice()))
    }
}

impl StartOrder {
    pub fn from_saved_for_test(saved: SavedUse) -> Self { Self::choose(None, Some(Arc::new(saved))) }
}

/// Per card the experts of each partially resident layer.
pub type Residents = Vec<BTreeMap<usize, Vec<usize>>>;

pub fn partial_residents(layers: &[(usize, RoutedLayerStaging)]) -> BTreeMap<usize, Vec<usize>> {
    layers.iter().filter_map(|(layer, staging)| {
        staging.resident_experts.as_ref()?;
        let mask = staging.resident_bitset();
        Some((*layer, (0..staging.experts).filter(|e| mask[e / 64] >> (e % 64) & 1 != 0).collect()))
    }).collect()
}

/// What a family admitted.
pub struct Admitted {
    pub residents: Residents,
    /// Where a server with a fixed map would save its use.
    pub saves: Option<Arc<SavedUse>>,
}

/// The residents of an admission, which have to be those of its own plan and ledger.
pub fn admitted(cache: &Fitq2PartialCacheAdmission) -> Admitted {
    let cards: Residents = std::iter::once(&cache.rtx_layers).chain(cache.card1.as_ref().map(|card| &card.rtx_layers))
        .map(|layers| partial_residents(layers)).collect();
    assert!(!cards[0].is_empty(), "no partial layer");
    for residents in &cards {
        for (&layer, experts) in residents {
            assert_eq!(experts, &cache.plan.layer(layer).expect("a planned layer").resident_experts, "layer {layer}");
        }
    }
    assert_eq!(cache.plan.ledger.other_bytes, 0);
    Admitted { residents: cards, saves: cache.saved_use.clone() }
}

/// One family's admission with and without saved use. `admit` gets the folder of the launch or a diagnostic ranking.
/// `dir` is an empty folder.
pub fn check_family(
    dir: &Path,
    view: &CheckpointView,
    routed: &[usize],
    experts: usize,
    admit: impl Fn(Option<SavedUseDir>, Option<BTreeMap<usize, Vec<usize>>>) -> Admitted,
) {
    // A server saves whenever it has a folder, also after a start from the diagnostic ranking.
    let admit = |launch: Option<SavedUseDir>, ranking| {
        let folder = launch.is_some();
        let Admitted { residents, saves } = admit(launch, ranking);
        assert_eq!(saves.as_deref().map(|saved| saved.path().parent() == Some(dir)), folder.then_some(true), "where the server saves");
        residents
    };
    let launch = || Some(SavedUseDir::new(dir));
    let save = |use_of: &dyn Fn(usize, usize) -> u64| {
        let order = StartOrder::new(None, launch().as_ref(), view, routed, experts);
        let mut saved = SavedUse::clone(order.saved().unwrap());
        saved.record.layers.clear();
        for &layer in routed { saved.add(layer, 10_000, &(0..experts).map(|e| use_of(layer, e)).collect::<Vec<_>>()); }
        saved.write().unwrap();
        saved.path().to_owned()
    };
    let today = admit(None, None);
    assert_eq!(admit(launch(), None), today, "no file, another start");

    // The most used ones are the highest numbers, in the next file the odd ones. Both as the diagnostic ranking of the
    // same order, which has been tested per family and has slots of the experts' own codes.
    // Identical shares across layers keep this comparison valid under global ranking too.
    save(&|_, e| e as u64);
    let planned = launch();
    let learned = admit(planned.clone(), None);
    let reversed: BTreeMap<_, _> = routed.iter().map(|&layer| (layer, (0..experts).rev().collect())).collect();
    assert_ne!(learned, today);
    assert_eq!(learned, admit(None, Some(reversed.clone())));
    assert!(learned.iter().all(|card| *card == learned[0]), "the cards differ");

    // The file is replaced between the plan and the start of the server.
    let path = save(&|_, e| 1 + (e % 2) as u64);
    assert_eq!(admit(planned, None), learned, "one process, two maps");
    let odd = admit(launch(), None);
    let odd_first = (1..experts).step_by(2).chain((0..experts).step_by(2)).collect::<Vec<_>>();
    assert_eq!(odd, admit(None, Some(routed.iter().map(|&layer| (layer, odd_first.clone())).collect())));
    assert_ne!(odd, learned);
    assert_eq!(admit(launch(), Some(reversed)), learned, "a diagnostic ranking wins");

    std::fs::write(path, "{").unwrap();
    assert_eq!(admit(launch(), None), today, "a damaged file, another start");
}
