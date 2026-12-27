//! Immutable component contracts and finite decision domains, prepared once.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Choice {
    pub variable: usize,
    pub option: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct Activation {
    /// Any clause activates the component; all choices in a clause must hold.
    /// An empty clause is unconditional, while no clauses means never.
    pub clauses: Vec<Vec<Choice>>,
}
impl Activation {
    pub fn always() -> Self {
        Self {
            clauses: vec![vec![]],
        }
    }
    pub fn choice(variable: usize, option: usize) -> Self {
        Self {
            clauses: vec![vec![Choice { variable, option }]],
        }
    }
    pub(super) fn active(&self, selected: &[usize]) -> bool {
        self.clauses
            .iter()
            .any(|clause| clause.iter().all(|c| selected[c.variable] == c.option))
    }
    pub(super) fn guaranteed(&self, domains: &[Vec<usize>]) -> bool {
        self.clauses
            .iter()
            .any(|clause| clause.iter().all(|c| domains[c.variable] == [c.option]))
    }
    fn overlaps(&self, other: &Self) -> bool {
        self.clauses.iter().any(|left| other.clauses.iter().any(|right| {
            let mut choices = BTreeMap::new();
            left.iter().chain(right).all(|choice| choices.insert(choice.variable, choice.option)
                .is_none_or(|old| old == choice.option))
        }))
    }
    pub(super) fn local_variable(&self) -> Option<usize> {
        let variable = self.clauses.first()?.first()?.variable;
        self.clauses
            .iter()
            .all(|c| c.len() == 1 && c[0].variable == variable)
            .then_some(variable)
    }
}

/// One executable physical drafter placement, priced from its actual producers
/// and consumers. Traffic excludes startup-only immutable weight replication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftHomeAlternative { pub gpu: u8, pub traffic_bytes_per_cycle: u64 }

/// One bundled-media candidate. The lowest preference wins; candidates that
/// differ only in the coordinator GPU share one value, so the memory left free
/// decides between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderOption { pub vision_on: bool, pub preference: usize }
#[cfg(test)]
impl EncoderOption {
    /// Candidates that never tie, in this order.
    pub(super) fn ordered(vision_on: &[bool]) -> Vec<Self> {
        vision_on.iter().enumerate().map(|(preference, &vision_on)| Self { vision_on, preference }).collect()
    }
}

#[derive(Debug, Clone)]
pub enum Variable {
    /// A small family-declared list of correlated attention assignments.
    /// Avoid independent binary decisions for contiguous boundaries.
    AttentionProfiles {
        layers: Vec<usize>,
        values: Vec<Vec<LayerMode>>,
    },
    Attention {
        layer: usize,
        values: Vec<LayerMode>,
    },
    Prefill(Vec<PrefillShape>),
    Lanes(Vec<u64>),
    Embedding(Vec<EmbeddingHome>),
    /// Ordered coordinator homes for one drafter; lower index is preferred.
    DraftHome(Vec<u8>),
    /// Executable homes with explicit hot-path traffic (same facts in plan/serve).
    DraftHomeTraffic(Vec<DraftHomeAlternative>),
    /// Ordered coordinator homes for the single vocabulary head.
    HeadHome(Vec<u8>),
    /// Ordered coordinator homes for the single Spark intake owner.
    IntakeHome(Vec<u8>),
    /// Bundled-media candidates; the option index is the family recipe's
    /// placement index and breaks a full tie.
    Encoder(Vec<EncoderOption>),
    /// Fallback rank set for this routed group, after the selected ordered
    /// onboarding prefixes have claimed their local layers. No per-layer
    /// optional local home is introduced.
    ExpertHome {
        layers: Vec<usize>,
        rank_sets: Vec<Vec<u8>>,
    },
    /// One ordered count profile per destination. Count k owns layers[..k];
    /// the order and its exact costs are family facts, not a subset search.
    /// TP2 destinations name both GPUs but count each layer only once.
    Onboard {
        layers: Vec<usize>,
        destination: Vec<u8>,
        counts: Vec<usize>,
    },
}
impl Variable {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::AttentionProfiles { values, .. } => values.len(),
            Self::Attention { values, .. } => values.len(),
            Self::Prefill(values) => values.len(),
            Self::Lanes(values) => values.len(),
            Self::Embedding(values) => values.len(),
            Self::DraftHome(values) | Self::HeadHome(values) | Self::IntakeHome(values) => values.len(),
            Self::DraftHomeTraffic(values) => values.len(),
            Self::Encoder(values) => values.len(),
            Self::ExpertHome { rank_sets, .. } => rank_sets.len(),
            Self::Onboard { counts, .. } => counts.len(),
        }
    }
    pub(super) fn onboard(&self, option: usize) -> u64 {
        match self {
            Self::Onboard { counts, .. } => counts[option] as u64,
            _ => 0,
        }
    }
    pub(super) fn draft_traffic(&self, option: usize) -> u64 {
        match self { Self::DraftHomeTraffic(values) => values[option].traffic_bytes_per_cycle, _ => 0 }
    }
    pub(super) fn onboard_layers(&self, option: usize) -> &[usize] {
        match self {
            Self::Onboard { layers, counts, .. } => &layers[..counts[option]],
            _ => &[],
        }
    }
}

#[derive(Debug, Clone)]
pub struct Requires {
    pub when: Choice,
    pub any_of: Vec<Choice>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BytePiece {
    pub first: u64,
    pub last: u64,
    pub bytes_at_first: u64,
    pub bytes_per_page: u64,
    /// Round the whole affine request independently, not its per-page slope.
    /// Requests at or below `SMALL` share driver blocks and are not rounded.
    pub granularity: u64,
    /// Equal, independently rounded backings the affine request is split into
    /// (for example one KV page allocation per attention layer). Each backing
    /// round-up applies on its own; `1` charges the affine request once.
    pub backings: u64,
}
impl BytePiece {
    pub(super) fn raw_at(&self, pages: u64) -> Result<u64, Refusal> {
        self.bytes_per_page.checked_mul(pages - self.first)
            .and_then(|n| self.bytes_at_first.checked_add(n))
            .ok_or(Refusal::Overflow("component curve"))
    }
    /// One backing's requested bytes, or `None` when the split is not exact.
    pub(super) fn request(&self, raw: u64) -> Option<u64> {
        if self.backings == 0 || raw % self.backings != 0 { None } else { Some(raw / self.backings) }
    }
    /// Whether every page count of this affine interval splits into whole
    /// equal backings, which is what the exact O(1) inverse relies on.
    pub(super) fn splits_exactly(&self) -> bool {
        self.backings != 0 && self.bytes_at_first % self.backings == 0
            && self.bytes_per_page % self.backings == 0
    }
    pub(super) fn at(&self, pages: u64) -> Result<u64, Refusal> {
        if self.granularity == 0 {
            return Err(Refusal::InvalidFact("zero curve granularity".into()));
        }
        let raw = self.raw_at(pages)?;
        let request = self.request(raw)
            .ok_or_else(|| Refusal::InvalidFact("curve backings do not divide the request".into()))?;
        if self.granularity == super::granularity::SM120_ALLOCATION_GRANULARITY_BYTES {
            return super::granularity::sm120_request_backing(request)?
                .checked_mul(self.backings)
                .ok_or(Refusal::Overflow("rounded component curve"));
        }
        request.div_ceil(self.granularity).checked_mul(self.granularity)
            .and_then(|n| n.checked_mul(self.backings))
            .ok_or(Refusal::Overflow("rounded component curve"))
    }
    /// Each backing rounds on its own: `backings * ceil(raw / backings / G) * G
    /// <= available` iff `raw <= (available / (G * backings)) * G * backings`.
    /// A backing at or below the shared threshold costs its own bytes instead.
    pub(super) fn last_affordable(&self, available: u64) -> Result<Option<u64>, Refusal> {
        if self.granularity == 0 || self.backings == 0 {
            return Err(Refusal::InvalidFact("zero curve granularity".into()));
        }
        let unit = self.granularity.checked_mul(self.backings)
            .ok_or(Refusal::Overflow("curve affordable backings"))?;
        let rounded = (available / unit).checked_mul(unit)
            .ok_or(Refusal::Overflow("curve affordable backings"))?;
        // A backing request at or below the shared small threshold costs its own
        // bytes, so a sub-threshold pool fits its exact extent.
        let ceiling = if self.granularity == super::granularity::SM120_ALLOCATION_GRANULARITY_BYTES {
            let shared = self.backings
                .checked_mul(super::granularity::SM120_SHARED_REQUEST_BYTES)
                .ok_or(Refusal::Overflow("curve affordable backings"))?;
            let exact = (available.min(shared) / self.backings)
                .checked_mul(self.backings)
                .ok_or(Refusal::Overflow("curve affordable backings"))?;
            rounded.max(exact)
        } else {
            rounded
        };
        Ok(if ceiling < self.bytes_at_first { None }
            else if self.bytes_per_page == 0 { Some(self.last) }
            else { Some(self.last.min(self.first.saturating_add(
                (ceiling - self.bytes_at_first) / self.bytes_per_page))) })
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByteCurve(pub Vec<BytePiece>);
impl ByteCurve {
    pub fn fixed(bytes: u64, maximum: u64) -> Self {
        Self::linear(bytes, 0, maximum)
    }
    pub fn linear(bytes_at_first: u64, bytes_per_page: u64, maximum: u64) -> Self {
        Self::linear_rounded(bytes_at_first, bytes_per_page, maximum, 1)
    }
    /// One physical driver request per page-scaled owner, rounded up to the
    /// driver's allocation granularity. The rounded extent is the charge, so an
    /// owner that is exactly one `cudaMalloc` never needs a separate tail.
    pub fn linear_rounded(bytes_at_first: u64, bytes_per_page: u64, maximum: u64,
        granularity: u64) -> Self {
        Self(vec![BytePiece {
            first: 1,
            last: maximum,
            bytes_at_first,
            bytes_per_page,
            granularity,
            backings: 1,
        }])
    }
    /// An affine pool the runtime allocates as `backings` equal pages, each
    /// rounded up to `granularity` on its own (one KV page allocation per
    /// attention layer). The split must be exact at every page count.
    pub fn paged(bytes_at_first: u64, bytes_per_page: u64, granularity: u64, backings: u64,
        maximum: u64) -> Self {
        Self(vec![BytePiece {
            first: 1,
            last: maximum,
            bytes_at_first,
            bytes_per_page,
            granularity,
            backings,
        }])
    }
    pub fn at(&self, pages: u64) -> Result<u64, Refusal> {
        self.piece(pages)?.at(pages)
    }
    pub(super) fn piece(&self, pages: u64) -> Result<&BytePiece, Refusal> {
        self.0
            .iter()
            .find(|p| p.first <= pages && pages <= p.last)
            .ok_or_else(|| Refusal::InvalidFact("component curve has no page interval".into()))
    }
    pub(super) fn validate(&self, maximum: u64) -> Result<(), Refusal> {
        let mut next = 1;
        for piece in &self.0 {
            if piece.first != next || piece.first > piece.last || piece.last > maximum {
                return Err(Refusal::InvalidFact(
                    "component curve has a gap, overlap or invalid interval".into(),
                ));
            }
            if !piece.splits_exactly() {
                return Err(Refusal::InvalidFact(
                    "component curve backings do not split every page exactly".into(),
                ));
            }
            piece.at(piece.last)?;
            next = piece
                .last
                .checked_add(1)
                .ok_or(Refusal::Overflow("curve interval"))?;
        }
        if next
            != maximum
                .checked_add(1)
                .ok_or(Refusal::Overflow("maximum pages"))?
        {
            return Err(Refusal::InvalidFact(
                "component curve does not cover page domain".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub enum ComponentKind {
    Allocation {
        template: Allocation,
        shape: Vec<ByteCurve>,
        offset: Option<ByteCurve>,
        deferred: bool,
        /// Only policy reserves can be replaced. Runtime is also a reporting
        /// category for physical occupancy such as context and loaded code.
        replaceable: bool,
    },
    Sequential(Sequential),
    Reservation(Reservation),
    Allowance(Allowance),
    /// Named physical occupancy that persists under a policy reserve override.
    PhysicalAllowance(Allowance),
    /// `bytes` is the physical backing extent, not its driver residency.
    DriverPageTables { model: DriverPageTableModel, location: Location, lifetime: Lifetime, backing: String },
    /// Weight residency can outlive or precede the future allocation ledger.
    ResidentWeight(ResidentWeight),
    AllocationGranularity(AllocationGranularity),
    /// Dynamic SM120 shared-block rounding over every live coordinator sub-MiB
    /// direct `cudaMalloc` request (`<= SM120_SHARED_REQUEST_BYTES`) at the
    /// active selection and pool page count. Covers both fixed and page-scaled
    /// backings without enumerating the selection Cartesian product.
    SmallRequestPool { location: Location },
}
#[derive(Debug, Clone)]
pub struct Component {
    pub activation: Activation,
    pub bytes: ByteCurve,
    pub kind: ComponentKind,
}
impl Component {
    pub fn allocation(
        template: Allocation,
        bytes: ByteCurve,
        deferred: bool,
        maximum: u64,
    ) -> Self {
        let replaceable = matches!(template.category, Category::Runtime | Category::Reserved);
        Self::allocation_with_policy(template, bytes, deferred, maximum, replaceable)
    }

    /// A fixed physical owner kept in the allocation ledger under any reserve policy.
    pub fn fixed_occupancy(template: Allocation, maximum: u64) -> Self {
        let bytes = ByteCurve::fixed(template.bytes, maximum);
        Self::allocation_with_policy(template, bytes, false, maximum, false)
    }

    fn allocation_with_policy(
        template: Allocation,
        bytes: ByteCurve,
        deferred: bool,
        maximum: u64,
        replaceable: bool,
    ) -> Self {
        let shape = template
            .shape
            .iter()
            .map(|&n| ByteCurve::fixed(n, maximum))
            .collect();
        let offset = template
            .view
            .as_ref()
            .map(|v| ByteCurve::fixed(v.offset, maximum));
        Self {
            activation: Activation::always(),
            bytes,
            kind: ComponentKind::Allocation {
                template,
                shape,
                offset,
                deferred,
                replaceable,
            },
        }
    }
    pub fn resident_weight(owner: ResidentWeight, bytes: ByteCurve) -> Self {
        Self {
            activation: Activation::always(),
            bytes,
            kind: ComponentKind::ResidentWeight(owner),
        }
    }

    /// Raw byte buffers keep their sole shape dimension equal to their extent.
    pub fn byte_extent(&mut self, bytes: ByteCurve) -> Result<(), Refusal> {
        let ComponentKind::Allocation {
            template, shape, ..
        } = &mut self.kind
        else {
            return Err(Refusal::InvalidFact("byte extent for an allowance".into()));
        };
        if template.dtype != "bytes" || shape.len() != 1 {
            return Err(Refusal::InvalidFact(
                "byte extent for a typed tensor".into(),
            ));
        }
        *shape = vec![bytes.clone()];
        self.bytes = bytes;
        Ok(())
    }
    pub(super) fn charge(&self) -> Option<(Location, Lifetime, bool)> {
        match &self.kind {
            ComponentKind::Allocation { template, .. } if template.view.is_none() => {
                Some((template.location, template.lifetime, false))
            }
            ComponentKind::Allocation { .. } => None,
            ComponentKind::Sequential(group) => group
                .members
                .first()
                .map(|a| (a.location, a.lifetime, false)),
            ComponentKind::Reservation(r) => Some((r.location, r.lifetime, false)),
            ComponentKind::Allowance(a) | ComponentKind::PhysicalAllowance(a) => Some((a.location, a.lifetime, true)),
            ComponentKind::DriverPageTables { location, lifetime, .. } => Some((*location, *lifetime, true)),
            ComponentKind::ResidentWeight(_) | ComponentKind::SmallRequestPool { .. } => None,
            ComponentKind::AllocationGranularity(owner) => Some((owner.location, owner.lifetime, true)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Contract {
    pub phase_order: PhaseOrder,
    /// Family-resolved once, before components price the selected reply storage.
    pub spark_reply_formats: Option<SparkReplyFormats>,
    pub resident_weight_limit: Option<ResidentWeights>,
    pub page_rows: u64,
    /// Legal pool sizes are multiples of this many physical pages.
    pub pool_page_multiple: u64,
    pub maximum_pages: u64,
    pub gpus: usize,
    pub variables: Vec<Variable>,
    pub requires: Vec<Requires>,
    pub components: Vec<Component>,
}
impl Contract {
    pub fn fixed(page_rows: u64, maximum_pages: u64, gpus: usize, facts: Facts) -> Self {
        let mut components: Vec<_> = facts
            .allocations
            .into_iter()
            .map(|a| {
                Component::allocation(
                    a.clone(),
                    ByteCurve::fixed(a.bytes, maximum_pages),
                    false,
                    maximum_pages,
                )
            })
            .chain(facts.deferred.into_iter().map(|a| {
                Component::allocation(
                    a.clone(),
                    ByteCurve::fixed(a.bytes, maximum_pages),
                    true,
                    maximum_pages,
                )
            }))
            .collect();
        components.extend(facts.sequential.into_iter().map(|group| Component {
            activation: Activation::always(),
            bytes: ByteCurve::fixed(group.peak(), maximum_pages),
            kind: ComponentKind::Sequential(group),
        }));
        components.extend(facts.reservations.into_iter().map(|r| Component {
            activation: Activation::always(),
            bytes: ByteCurve::fixed(r.bytes, maximum_pages),
            kind: ComponentKind::Reservation(r),
        }));
        components.extend(facts.allowances.into_iter().map(|a| Component {
            activation: Activation::always(),
            bytes: ByteCurve::fixed(a.bytes, maximum_pages),
            kind: ComponentKind::Allowance(a),
        }));
        components.extend(facts.driver_page_tables.into_iter().map(|mapping| Component {
            activation: Activation::always(),
            bytes: ByteCurve::fixed(mapping.mapped_bytes, maximum_pages),
            kind: ComponentKind::DriverPageTables {
                model: mapping.model, location: mapping.location, lifetime: mapping.lifetime, backing: mapping.backing,
            },
        }));
        components.extend(facts.allocation_granularity.into_iter().map(|owner| Component {
            activation: Activation::always(),
            bytes: ByteCurve::fixed(owner.bytes().unwrap_or(0), maximum_pages),
            kind: ComponentKind::AllocationGranularity(owner),
        }));
        components.extend(facts.resident_weights.into_iter().map(|owner| {
            let bytes = ByteCurve::fixed(owner.weights.0, maximum_pages);
            Component::resident_weight(owner, bytes)
        }));
        Self {
            phase_order: facts.phase_order,
            spark_reply_formats: None,
            resident_weight_limit: None,
            page_rows,
            pool_page_multiple: 1,
            maximum_pages,
            gpus,
            variables: vec![],
            requires: vec![],
            components,
        }
    }
    pub fn set_byte_extent(&mut self, id: &str, curve: ByteCurve) -> Result<(), Refusal> {
        let component = self
            .components
            .iter_mut()
            .find(|c| {
                matches!(&c.kind,
            ComponentKind::Allocation { template, .. } if template.id == id)
            })
            .ok_or_else(|| Refusal::InvalidFact(format!("unknown component {id}")))?;
        component.byte_extent(curve)
    }
    /// Portable CUDA host backings map into every coordinator context. Aliases
    /// do not register storage again; Spark arena page tables have their own row.
    /// A pinned allowance (a probe-selected Spark link envelope: its endpoint
    /// rings are cudaHostAlloc Portable|Mapped) maps like an owner, keyed by
    /// its source, so its page tables are charged before the link exists.
    pub fn add_driver_page_tables(&mut self) {
        self.components.retain(|component| !matches!(component.kind,
            ComponentKind::DriverPageTables { model: DriverPageTableModel::Sm120Portable, .. }));
        let mut mappings = Vec::new();
        for component in &self.components {
            let owner = match &component.kind {
                ComponentKind::Allocation { template, .. }
                    if template.location == Location::PINNED && template.view.is_none() =>
                    Some((template.id.clone(), template.lifetime)),
                ComponentKind::Sequential(group) if group.members.first()
                    .is_some_and(|member| member.location == Location::PINNED) =>
                    Some((group.id.clone(), group.members[0].lifetime)),
                ComponentKind::Allowance(allowance) if allowance.location == Location::PINNED =>
                    Some((allowance.source.clone(), allowance.lifetime)),
                _ => None,
            };
            if let Some((backing, lifetime)) = owner {
                for gpu in 0..self.gpus {
                    mappings.push(Component {
                        activation: component.activation.clone(),
                        bytes: component.bytes.clone(),
                        kind: ComponentKind::DriverPageTables {
                            model: DriverPageTableModel::Sm120Portable,
                            location: Location::coordinator(gpu as u8), lifetime, backing: backing.clone(),
                        },
                    });
                }
            }
        }
        self.components.extend(mappings);
    }
    /// Charge each coordinator GPU's SM120 shared-block rounding (`round_2M(S) - S`)
    /// dynamically over every live sub-MiB request (`<= 1 MiB`) at the active
    /// placement selection and pool page count, covering both fixed and
    /// page-scaled allocations without enumerating selection combinations.
    pub fn add_small_request_pool(&mut self) {
        self.components.retain(|component| !matches!(component.kind, ComponentKind::SmallRequestPool { .. }));
        for gpu in 0..self.gpus {
            self.components.push(Component {
                activation: Activation::always(),
                bytes: ByteCurve::fixed(0, self.maximum_pages),
                kind: ComponentKind::SmallRequestPool { location: Location::coordinator(gpu as u8) },
            });
        }
    }
    pub fn facts(&self, selected: &[usize], pages: u64) -> Result<Facts, Refusal> {
        self.decisions(selected)?;
        let mut result = Facts { allocation_granularity: vec![], driver_page_tables: vec![], resident_weights: vec![],
            phase_order: self.phase_order,
            allocations: vec![],
            deferred: vec![],
            sequential: vec![],
            reservations: vec![], allowances: vec![],
        };
        for component in &self.components {
            if !component.activation.active(selected) {
                continue;
            }
            let bytes = component.bytes.at(pages)?;
            if bytes == 0 && !matches!(component.kind,
                ComponentKind::ResidentWeight(_)
                | ComponentKind::AllocationGranularity(_)
                | ComponentKind::SmallRequestPool { .. }) {
                continue;
            }
            match &component.kind {
                ComponentKind::Allocation {
                    template,
                    shape,
                    offset,
                    deferred,
                    ..
                } => {
                    let mut allocation = template.clone();
                    allocation.bytes = bytes;
                    allocation.shape = shape
                        .iter()
                        .map(|curve| curve.at(pages))
                        .collect::<Result<_, _>>()?;
                    if let (Some(view), Some(offset)) = (&mut allocation.view, offset) {
                        view.offset = offset.at(pages)?;
                    }
                    if *deferred {
                        result.deferred.push(allocation);
                    } else {
                        result.allocations.push(allocation);
                    }
                }
                ComponentKind::Sequential(group) => {
                    if bytes != group.peak() {
                        return Err(Refusal::InvalidFact(
                            "sequential peak differs from members".into(),
                        ));
                    }
                    result.sequential.push(group.clone());
                }
                ComponentKind::Reservation(template) => {
                    let mut reservation = template.clone();
                    reservation.bytes = bytes;
                    result.reservations.push(reservation);
                }
                ComponentKind::Allowance(template) | ComponentKind::PhysicalAllowance(template) => {
                    let mut allowance = template.clone();
                    allowance.bytes = bytes;
                    result.allowances.push(allowance);
                }
                ComponentKind::DriverPageTables { model, location, lifetime, backing } => {
                    result.driver_page_tables.push(DriverPageTable {
                        model: *model, location: *location, lifetime: *lifetime, backing: backing.clone(), mapped_bytes: bytes,
                    });
                }
                ComponentKind::AllocationGranularity(owner) => {
                    if bytes != owner.bytes()? {
                        return Err(Refusal::InvalidFact("cudaMalloc granularity curve differs from physical inventory".into()));
                    }
                    result.allocation_granularity.push(owner.clone());
                }
                ComponentKind::ResidentWeight(template) => {
                    let mut owner = template.clone();
                    owner.weights = ResidentWeights(bytes);
                    result.resident_weights.push(owner);
                }
                ComponentKind::SmallRequestPool { location } => {
                    result.allowances.extend(super::granularity::pooled_small_requests_at(
                        &self.components, selected, pages, *location, self.phase_order,
                    )?);
                }
            }
        }
        Ok(result)
    }
    pub fn decisions(&self, selected: &[usize]) -> Result<Decisions, Refusal> {
        if selected.len() != self.variables.len()
            || selected
                .iter()
                .zip(&self.variables)
                .any(|(&o, v)| o >= v.len())
        {
            return Err(Refusal::InvalidFact("invalid contract assignment".into()));
        }
        let mut attention = BTreeMap::new();
        let mut prefill = None;
        let mut lanes = None;
        let mut onboard_layers = vec![vec![]; self.gpus];
        let mut expert_homes = BTreeMap::new();
        let mut remote_homes = BTreeMap::new();
        let mut embedding = None;
        let mut draft_home = None;
        let mut head_home = None;
        let mut intake_home = None;
        let mut encoder = None;
        for (variable, &option) in self.variables.iter().zip(selected) {
            match variable {
                Variable::AttentionProfiles { layers, values } => {
                    for (&layer, &mode) in layers.iter().zip(&values[option]) {
                        attention.insert(layer, mode);
                    }
                }
                Variable::Attention { layer, values } => {
                    attention.insert(*layer, values[option]);
                }
                Variable::Prefill(values) => {
                    prefill = Some(values[option]);
                }
                Variable::Lanes(values) => {
                    lanes = Some(values[option]);
                }
                Variable::Embedding(values) => {
                    if embedding.replace(values[option]).is_some() {
                        return Err(Refusal::InvalidFact("duplicate embedding domain".into()));
                    }
                }
                Variable::DraftHome(values) => {
                    if draft_home.replace(values[option]).is_some() {
                        return Err(Refusal::InvalidFact("duplicate draft home domain".into()));
                    }
                }
                Variable::DraftHomeTraffic(values) => {
                    if draft_home.replace(values[option].gpu).is_some() {
                        return Err(Refusal::InvalidFact("duplicate draft home domain".into()));
                    }
                }
                Variable::HeadHome(values) => {
                    if head_home.replace(values[option]).is_some() {
                        return Err(Refusal::InvalidFact("duplicate head home domain".into()));
                    }
                }
                Variable::IntakeHome(values) => {
                    if intake_home.replace(values[option]).is_some() {
                        return Err(Refusal::InvalidFact("duplicate intake home domain".into()));
                    }
                }
                Variable::Encoder(_) => {
                    if encoder.replace(option).is_some() {
                        return Err(Refusal::InvalidFact("duplicate encoder domain".into()));
                    }
                }
                Variable::ExpertHome { layers, rank_sets } => {
                    for &layer in layers {
                        if remote_homes.insert(layer, ExpertDestination::Sparks {
                            ranks: rank_sets[option].clone(),
                        }).is_some() {
                            return Err(Refusal::InvalidFact("overlapping remote expert groups".into()));
                        }
                    }
                }
                Variable::Onboard { destination, .. } => {
                    let layers = variable.onboard_layers(option);
                    for &layer in layers {
                        if expert_homes.insert(layer, ExpertDestination::Coordinator {
                            gpus: destination.clone(),
                        }).is_some() {
                            return Err(Refusal::PinConflict);
                        }
                    }
                    for &gpu in destination {
                        onboard_layers[gpu as usize].extend(layers);
                    }
                }
            }
        }
        if attention.keys().copied().ne(0..attention.len()) {
            return Err(Refusal::InvalidFact(
                "noncontiguous attention layers".into(),
            ));
        }
        for layers in &mut onboard_layers {
            layers.sort_unstable();
        }
        for (layer, home) in remote_homes {
            expert_homes.entry(layer).or_insert(home);
        }
        Ok(Decisions {
            spark_reply_formats: self.spark_reply_formats,
            attention: attention.into_values().collect(),
            onboard_layers,
            expert_homes,
            embedding,
            draft_home,
            draft_traffic_bytes_per_cycle: self.variables.iter().zip(selected).try_fold(0u64, |sum,(variable,&option)|
                sum.checked_add(variable.draft_traffic(option)).ok_or(Refusal::Overflow("drafter traffic per cycle")))?,
            head_home,
            intake_home,
            encoder,
            prefill: prefill
                .ok_or_else(|| Refusal::InvalidFact("missing prefill domain".into()))?,
            lanes: lanes.ok_or_else(|| Refusal::InvalidFact("missing lane domain".into()))?,
        })
    }
    pub(super) fn validate_home_budgets(&self, budgets: &[Budget]) -> Result<(), Refusal> {
        let covered = |location| budgets.iter().any(|budget| budget.locations.contains(&location));
        for component in &self.components {
            if let ComponentKind::ResidentWeight(owner) = &component.kind {
                if !covered(owner.location) {
                    return Err(Refusal::InvalidFact(format!("resident weight {} has no physical budget", owner.id)));
                }
            }
            if let ComponentKind::SmallRequestPool { location } = &component.kind {
                if !covered(*location) {
                    return Err(Refusal::InvalidFact("small-request pool has no physical budget".into()));
                }
            }
        }
        for variable in &self.variables {
            match variable {
                Variable::Embedding(values) => {
                    if values.iter().any(|home| !covered(home.location())) {
                        return Err(Refusal::InvalidFact("embedding home has no physical budget".into()));
                    }
                }
                Variable::DraftHome(values) | Variable::HeadHome(values) | Variable::IntakeHome(values) => {
                    if values.iter().any(|&gpu| !covered(Location::coordinator(gpu))) {
                        return Err(Refusal::InvalidFact("owner home has no physical budget".into()));
                    }
                }
                Variable::DraftHomeTraffic(values) => {
                    if values.iter().any(|home| !covered(Location::coordinator(home.gpu))) {
                        return Err(Refusal::InvalidFact("drafter home has no physical budget".into()));
                    }
                }
                Variable::ExpertHome { rank_sets, .. } => {
                    if rank_sets.iter().flatten().any(|&rank| !budgets.iter().any(|budget| {
                        budget.locations.iter().any(|location| location.device == Device::Spark(rank)
                            && matches!(location.domain, Domain::Device | Domain::Managed))
                    })) {
                        return Err(Refusal::InvalidFact("expert rank has no physical budget".into()));
                    }
                }
                Variable::Onboard { destination, .. } => {
                    if destination.iter().any(|&gpu| !covered(Location::coordinator(gpu))) {
                        return Err(Refusal::InvalidFact("local expert home has no physical budget".into()));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
    pub(super) fn validate(&self) -> Result<(), Refusal> {
        if self.page_rows == 0
            || self.pool_page_multiple == 0
            || self.page_rows.checked_mul(self.pool_page_multiple).is_none()
            || self.maximum_pages == 0
            || self.maximum_pages == u64::MAX
            || self.gpus == 0
        {
            return Err(Refusal::InvalidFact(
                "zero or overflowing contract extent".into(),
            ));
        }
        let mut attention = BTreeSet::new();
        let mut remote_layers = BTreeSet::new();
        let (mut prefill, mut lanes, mut embedding) = (0, 0, 0);
        let mut encoder = false;
        let mut draft_home = false;
        let mut head_home = false;
        let mut intake_home = false;
        for variable in &self.variables {
            if variable.len() == 0 {
                return Err(Refusal::Unsupported);
            }
            match variable {
                Variable::AttentionProfiles { layers, values } => {
                    if layers.is_empty() || layers.iter().any(|&layer| !attention.insert(layer))
                        || values.iter().enumerate().any(|(index, modes)| {
                            modes.len() != layers.len() || values[..index].contains(modes)
                                || modes.iter().any(|mode| matches!(mode,
                                    LayerMode::Whole { gpu, .. } if usize::from(*gpu) >= self.gpus))
                        })
                    {
                        return Err(Refusal::InvalidFact("invalid attention profile domain".into()));
                    }
                }
                Variable::Attention { layer, values } => {
                    if !attention.insert(*layer)
                        || values.iter().any(|v| {
                            matches!(v,
                        LayerMode::Whole { gpu, .. } if usize::from(*gpu) >= self.gpus)
                        })
                    {
                        return Err(Refusal::InvalidFact("invalid attention domain".into()));
                    }
                }
                Variable::Prefill(values) => {
                    prefill += 1;
                    if values.iter().any(|v| v.rows == 0 || v.waves == 0) {
                        return Err(Refusal::InvalidPin("zero prefill shape"));
                    }
                }
                Variable::Lanes(values) => {
                    lanes += 1;
                    if values.contains(&0) {
                        return Err(Refusal::InvalidFact("zero lanes".into()));
                    }
                }
                Variable::Embedding(values) => {
                    embedding += 1;
                    if values.iter().enumerate().any(|(index, home)| {
                        values[..index].contains(home)
                            || matches!(home, EmbeddingHome::Device(gpu) if usize::from(*gpu) >= self.gpus)
                    }) {
                        return Err(Refusal::InvalidFact("invalid embedding domain".into()));
                    }
                }
                Variable::DraftHome(values) | Variable::HeadHome(values) | Variable::IntakeHome(values) => {
                    let seen = match variable {
                        Variable::DraftHome(_) => &mut draft_home,
                        Variable::HeadHome(_) => &mut head_home,
                        Variable::IntakeHome(_) => &mut intake_home,
                        _ => unreachable!(),
                    };
                    if *seen || values.iter().enumerate().any(|(index, &gpu)|
                        usize::from(gpu) >= self.gpus || values[..index].contains(&gpu)) {
                        return Err(Refusal::InvalidFact("invalid owner home domain".into()));
                    }
                    *seen = true;
                }
                Variable::DraftHomeTraffic(values) => {
                    if draft_home || values.iter().enumerate().any(|(index,home)|
                        usize::from(home.gpu)>=self.gpus || values[..index].iter().any(|old|old.gpu==home.gpu)) {
                        return Err(Refusal::InvalidFact("invalid drafter traffic home domain".into()));
                    }
                    draft_home=true;
                }
                Variable::Encoder(_) => {
                    if encoder {
                        return Err(Refusal::InvalidFact("invalid encoder domain".into()));
                    }
                    encoder = true;
                }
                Variable::ExpertHome { layers, rank_sets } => {
                    if layers.is_empty()
                        || layers.iter().any(|&layer| !remote_layers.insert(layer))
                        || rank_sets.iter().enumerate().any(|(index, ranks)| {
                            ranks.is_empty() || ranks.windows(2).any(|pair| pair[0] >= pair[1])
                                || rank_sets[..index].contains(ranks)
                        })
                    {
                        return Err(Refusal::InvalidFact("invalid remote expert domain".into()));
                    }
                }
                Variable::Onboard {
                    layers,
                    destination,
                    counts,
                } => {
                    if layers.is_empty()
                        || layers.iter().collect::<BTreeSet<_>>().len() != layers.len()
                        || destination.is_empty()
                        || destination.iter().any(|&g| usize::from(g) >= self.gpus)
                        || destination.windows(2).any(|pair| pair[0] >= pair[1])
                        || counts.iter().any(|&k| k > layers.len())
                        || counts.windows(2).any(|pair| pair[0] >= pair[1])
                    {
                        return Err(Refusal::InvalidFact("invalid onboard count profile".into()));
                    }
                }
            }
        }
        if prefill != 1 || lanes != 1 || embedding > 1 {
            return Err(Refusal::InvalidFact(
                "prefill/lane/embedding domains must be unique".into(),
            ));
        }
        let choice_valid = |c: &Choice| {
            self.variables
                .get(c.variable)
                .is_some_and(|v| c.option < v.len())
        };
        for constraint in &self.requires {
            if !choice_valid(&constraint.when) || !constraint.any_of.iter().all(&choice_valid) {
                return Err(Refusal::InvalidFact(
                    "invalid compatibility constraint".into(),
                ));
            }
        }
        for component in &self.components {
            if !component
                .activation
                .clauses
                .iter()
                .flatten()
                .all(&choice_valid)
            {
                return Err(Refusal::InvalidFact("invalid component activation".into()));
            }
            component.bytes.validate(self.maximum_pages)?;
            if component.charge().is_some_and(|(_, life, _)|
                !self.phase_order.at_or_before(life.first, life.last)) {
                return Err(Refusal::InvalidFact("component lifetime contradicts family phase order".into()));
            }
            if let ComponentKind::ResidentWeight(owner) = &component.kind {
                if owner.id.is_empty() || matches!(owner.location.device,
                    Device::Coordinator(gpu) if usize::from(gpu) >= self.gpus)
                    || !matches!(owner.location,
                        Location { device: Device::Coordinator(_) | Device::Spark(_), domain: Domain::Device | Domain::Managed }
                        | Location { device: Device::Host, domain: Domain::Host | Domain::Pinned })
                {
                    return Err(Refusal::InvalidFact(format!("invalid resident weight {}", owner.id)));
                }
            }
            if let ComponentKind::AllocationGranularity(owner) = &component.kind {
                if component.bytes != ByteCurve::fixed(owner.bytes()?, self.maximum_pages) {
                    return Err(Refusal::InvalidFact("variable cudaMalloc granularity inventory".into()));
                }
            }
            if let ComponentKind::SmallRequestPool { location } = &component.kind {
                if !matches!(location, Location { device: Device::Coordinator(gpu), domain: Domain::Device }
                    if usize::from(*gpu) < self.gpus)
                    || component.bytes != ByteCurve::fixed(0, self.maximum_pages)
                {
                    return Err(Refusal::InvalidFact("invalid SM120 sub-MiB request pool component".into()));
                }
            }
            if let ComponentKind::Reservation(reservation) = &component.kind {
                let facts = Facts { allocation_granularity: vec![], driver_page_tables: vec![], resident_weights: vec![], phase_order: self.phase_order, allocations: vec![], deferred: vec![],
                    sequential: vec![], reservations: vec![reservation.clone()], allowances: vec![] };
                validate_owners(&facts)?;
            }
            if let ComponentKind::Sequential(group) = &component.kind {
                group.validate(self.phase_order)?;
                if component.bytes != ByteCurve::fixed(group.peak(), self.maximum_pages) {
                    return Err(Refusal::InvalidFact("invalid sequential peak curve".into()));
                }
            }
            if let ComponentKind::Allocation { shape, offset, .. } = &component.kind {
                for curve in shape.iter().chain(offset) {
                    curve.validate(self.maximum_pages)?;
                }
            }
        }
        let mut allocations = BTreeMap::<&str, Vec<&Component>>::new();
        for component in &self.components {
            if let ComponentKind::Allocation { template, .. } = &component.kind {
                allocations.entry(&template.id).or_default().push(component);
            }
        }
        let mut weights = BTreeMap::<&str, Vec<&Component>>::new();
        for component in &self.components {
            let ComponentKind::ResidentWeight(owner) = &component.kind else { continue };
            let peers = weights.entry(&owner.id).or_default();
            if peers.iter().any(|other| component.activation.overlaps(&other.activation)) {
                return Err(Refusal::InvalidFact(format!("overlapping resident weight {}", owner.id)));
            }
            peers.push(component);
            for other in allocations.get(owner.id.as_str()).into_iter().flatten() {
                if let ComponentKind::Allocation { template, .. } = &other.kind {
                    if component.activation.overlaps(&other.activation)
                        && (template.view.is_some() || template.location != owner.location)
                    {
                        return Err(Refusal::InvalidFact(format!("resident weight {} is not a physical backing", owner.id)));
                    }
                }
            }
        }
        let mut small_pools = BTreeMap::<Location, Vec<&Component>>::new();
        for component in &self.components {
            let ComponentKind::SmallRequestPool { location } = &component.kind else { continue };
            let peers = small_pools.entry(*location).or_default();
            if peers.iter().any(|other| component.activation.overlaps(&other.activation)) {
                return Err(Refusal::InvalidFact("overlapping SM120 sub-MiB request pool".into()));
            }
            peers.push(component);
        }
        if !small_pools.is_empty() {
            for component in &self.components {
                match &component.kind {
                    ComponentKind::Allowance(owner) | ComponentKind::PhysicalAllowance(owner) => {
                        if owner.source.starts_with(SUB_MIB_POOL_GROUP)
                            && small_pools.get(&owner.location).into_iter().flatten()
                                .any(|pool| component.activation.overlaps(&pool.activation))
                        {
                            return Err(Refusal::InvalidFact("duplicate static and dynamic SM120 sub-MiB request pools".into()));
                        }
                    }
                    ComponentKind::Allocation { template, offset: None, deferred: false, .. } => {
                        if super::granularity::small_pool_allocation_eligible(template, template.location)
                            && small_pools.get(&template.location).into_iter().flatten()
                                .any(|pool| component.activation.overlaps(&pool.activation))
                        {
                            super::granularity::validate_small_pool_curve_monotonicity(&template.id, &component.bytes)?;
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}
