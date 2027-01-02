//! Online expert paging as an admin reads and steers it while the server runs: the engine's side of `/console/expert-paging`.
//!
//! Everything goes through the [controller](super::control): a request is checked here, left there, and taken over by the engine
//! thread at a boundary. Nothing here decides which experts move; it has no setting for how.

use super::{
    control::{goal_remaining_count, ControlError, ControllerHandle, Goal, GoalLayout, LayerGoal, LayerLayout, Mode, View},
    save_use::SaveNow,
};
use cuteafd_api::openai::{ExpertPaging, PagingRefused as Refused};
use cuteafd_loader_placement::plan::checkpoint::{index_path, index_totals, model_name};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, OnceLock},
    time::Duration,
};

/// How long a request waits for a step boundary, not how long its whole answer takes. Longer than the steps of a
/// server that decodes. In a long prefill the boundaries can lie further apart.
const WAIT: Duration = Duration::from_secs(2);

/// What a driver lends to the admin routes.
pub(super) struct Steering {
    pub controller: ControllerHandle,
    /// `None` without a folder to save the use in.
    pub save: Option<SaveNow>,
}

/// The map that this process serves, from its first [`Boundary`](super::Boundary) on. A scheduler that runs none takes no requests, and
/// its map never gets here.
pub(super) static SERVED: OnceLock<Steering> = OnceLock::new();

/// The paged part of a package, by facts that it already states. Maps are exchanged only between servers with the same. Two packages
/// that agree in all of it and still differ give each other a less useful set of experts on the card, never other results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Package {
    /// The name of the folder if it is no download. Its path can be another one on every host.
    id: String,
    revision: Option<String>,
    /// What tells packages apart that have no revision.
    #[serde(skip_serializing_if = "Option::is_none")]
    index: Option<Index>,
    /// Those that are paged.
    layers: usize,
    experts: usize,
}

/// The totals of the safetensors index, 0 without one.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Index { tensors: usize, bytes: u64 }

impl std::fmt::Display for Package {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} at revision {} with {} paged layers of {} experts", self.id, self.revision.as_deref().unwrap_or("(none)"), self.layers, self.experts)?;
        self.index.map_or(Ok(()), |Index { tensors, bytes }| write!(f, " in {tensors} tensors of {bytes} B"))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    layer: usize,
    /// Experts of one kind share the places of a pool: how many of each are on the card.
    on_card_per_pool: Vec<usize>,
    on_card: Vec<usize>,
    /// Those of `on_card` that the card computes in decode; the Sparks compute the others.
    decode_on_card: Vec<usize>,
}

/// The one form of a map: what a server gives, another one takes as a goal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Map {
    package: Package,
    layers: Vec<Layer>,
}

fn per_pool(layout: &LayerLayout) -> Vec<usize> { layout.pool_quotas.values().copied().collect() }

impl Map {
    fn of(package: Package, layout: &GoalLayout, map: &Goal) -> Self {
        let layers = layout.layers().iter().zip(map.layers.values()).map(|((&layer, layout), set)| Layer {
            layer,
            on_card_per_pool: per_pool(layout),
            on_card: set.resident.iter().copied().collect(),
            decode_on_card: set.effective_decode_on_card().iter().copied().collect(),
        }).collect();
        Self { package, layers }
    }

    /// Refuses a map of another package or for other numbers of places.
    fn goal(self, here: &Package, layout: &GoalLayout) -> Result<Goal, Refused> {
        if self.package != *here {
            return Err(Refused::Unfit(format!("the map belongs to {}, and this server has {here}", self.package)));
        }
        let mut layers = BTreeMap::new();
        for Layer { layer, on_card_per_pool, on_card, decode_on_card } in self.layers {
            let places = per_pool(layout.layer(layer).ok_or_else(|| unfit(ControlError::UnknownLayer { layer_id: layer }))?);
            if on_card_per_pool != places {
                return Err(Refused::Unfit(format!("layer {layer} of the map has {on_card_per_pool:?} experts per pool on the card, and here it has {places:?}")));
            }
            let goal = LayerGoal::from_slices(layer, &on_card, Some(&decode_on_card)).map_err(unfit)?;
            if layers.insert(layer, goal).is_some() { return Err(Refused::Unfit(format!("the map has layer {layer} twice"))); }
        }
        let goal = Goal::new(layers);
        layout.validate_goal(&goal).map_err(unfit)?;
        Ok(goal)
    }
}

fn unfit(error: ControlError) -> Refused { Refused::Unfit(error.to_string()) }

fn read<T: DeserializeOwned>(body: Value) -> Result<T, Refused> {
    serde_json::from_value(body).map_err(|error| Refused::Malformed(error.to_string()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModeRequest { mode: Mode }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GoalRequest {
    goal: Source,
    /// The mode once the goal is reached.
    then: Mode,
    /// Only tell how many experts would move.
    #[serde(default)]
    dry_run: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Source {
    Map(Map),
    /// What `run` works towards with the use counted so far.
    CurrentUse,
}

/// The served map and the package it belongs to.
pub(crate) struct Paging {
    id: String,
    revision: Option<String>,
    index: Option<Index>,
    served: &'static OnceLock<Steering>,
    wait: Duration,
}

impl Paging {
    pub fn of(snapshot: &Path) -> Self { Self::with(snapshot, &SERVED, WAIT) }

    pub(super) fn with(snapshot: &Path, served: &'static OnceLock<Steering>, wait: Duration) -> Self {
        let (name, folder) = (model_name(snapshot), snapshot.file_name().map(|name| name.to_string_lossy().into_owned()));
        // A folder that is no download is named by its path.
        let (id, revision) = match folder {
            Some(folder) if name == snapshot.display().to_string() => (folder, None),
            _ => (name, snapshot.ancestors().zip(snapshot.ancestors().skip(1))
                .find(|(_, parent)| parent.file_name().is_some_and(|name| name == "snapshots"))
                .and_then(|(revision, _)| Some(revision.file_name()?.to_str()?.to_owned()))),
        };
        let index = revision.is_none().then(|| {
            let (tensors, bytes) = index_path(snapshot).map(|index| index_totals(&index)).unwrap_or_default();
            Index { tensors, bytes }
        });
        Self { id, revision, index, served, wait }
    }

    fn steering(&self) -> Result<&'static Steering, Refused> { self.served.get().ok_or(Refused::Off) }

    fn package(&self, layout: &GoalLayout) -> Package {
        let experts = layout.layers().values().map(|layer| layer.total_experts).max().unwrap_or(0);
        Package { id: self.id.clone(), revision: self.revision.clone(), index: self.index, layers: layout.layers().len(), experts }
    }

    fn view(&self, controller: &ControllerHandle) -> Result<Arc<View>, Refused> { controller.view(self.wait).ok_or(Refused::Busy) }
}

impl ExpertPaging for Paging {
    fn state(&self) -> Result<Value, Refused> {
        let Steering { controller, save } = self.steering()?;
        let mut state = serde_json::to_value(controller.status()).expect("a status is JSON");
        state["online"] = true.into();
        state["use_saved_at_ms"] = json!(save.as_ref().and_then(SaveNow::saved_at_ms));
        Ok(state)
    }

    fn map(&self) -> Result<Value, Refused> {
        let controller = &self.steering()?.controller;
        let (view, layout) = (self.view(controller)?, controller.layout());
        Ok(json!({"epoch": view.epoch, "map": Map::of(self.package(layout), layout, &view.map)}))
    }

    fn set_mode(&self, body: Value) -> Result<Value, Refused> {
        let controller = &self.steering()?.controller;
        controller.set_mode(read::<ModeRequest>(body)?.mode);
        self.state()
    }

    fn set_goal(&self, body: Value) -> Result<Value, Refused> {
        let controller = &self.steering()?.controller;
        let (GoalRequest { goal, then, dry_run }, layout) = (read(body)?, controller.layout());
        let (goal, view) = match goal {
            Source::Map(map) => (map.goal(&self.package(layout), layout)?, None),
            Source::CurrentUse => {
                let view = self.view(controller)?;
                (Goal::from_resident_maps(view.policy.clone().at_rest(&view.to_come)), Some(view))
            }
        };
        if dry_run {
            let view = view.map_or_else(|| self.view(controller), Ok)?;
            return Ok(json!({"moves": goal_remaining_count(layout, &view.to_come, &goal).map_err(unfit)?}));
        }
        if controller.status().transport_down {
            return Err(Refused::Unfit("the link to the Sparks is lost, and no expert can move until the server starts again".into()));
        }
        controller.set_goal(goal, then).map_err(unfit)?;
        self.state()
    }

    fn cancel_goal(&self) -> Result<Value, Refused> {
        self.steering()?.controller.clear_goal();
        self.state()
    }

    fn save_use(&self) -> Result<Value, Refused> {
        if !self.steering()?.save.as_ref().is_some_and(SaveNow::ask) {
            return Err(Refused::Unfit("this server has no usage folder (--usage-dir) to save the use in".into()));
        }
        self.state()
    }
}
