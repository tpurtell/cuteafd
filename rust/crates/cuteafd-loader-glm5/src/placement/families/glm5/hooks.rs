//! Hook-local native owners, composed beside target rows and caches. These are
//! allocation facts only; experts, exchanges and serving owners join separately.
use crate::families::glm5::core::CoreRankLayout;
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use cuteafd_loader_placement::{placement::planner::Allocation, placement::planner::ByteCurve, placement::planner::Component, placement::planner::Lifetime, placement::planner::Location, placement::planner::Phase, placement::planner::Refusal, placement::planner::View};
use cuteafd_core::memory_layout::Category;

#[derive(Debug, Clone)]
pub struct HookBuffers {
    pub device: u8,
    pub maximum_pages: u64,
    pub core: Option<CoreRankLayout>,
}

struct Builder {
    prefix: String,
    device: u8,
    maximum: u64,
    out: Vec<Component>,
}
impl Builder {
    fn add(
        &mut self,
        name: &str,
        bytes: u64,
        lifetime: Lifetime,
        category: Category,
        view: Option<(String, u64)>,
    ) -> Result<(), Refusal> {
        if bytes == 0 {
            return Err(Refusal::InvalidFact(format!("empty GLM hook owner {name}")));
        }
        let mut allocation = Allocation::buffer(
            format!("{}.{name}", self.prefix),
            Location::coordinator(self.device),
            bytes,
            lifetime,
            category,
            "GLM target hooks",
        );
        if let Some((backing, offset)) = view {
            allocation.view = Some(View {
                backing: format!("{}.{backing}", self.prefix),
                offset,
            });
        }
        self.out.push(Component::allocation(
            allocation,
            ByteCurve::fixed(bytes, self.maximum),
            false,
            self.maximum,
        ));
        Ok(())
    }
    fn projection(
        &mut self,
        name: &str,
        layout: &ProjectionScratchLayout,
        lifetime: Lifetime,
        category: Category,
    ) -> Result<(), Refusal> {
        if !(1..=4096).contains(&layout.rows) {
            return Err(Refusal::InvalidFact("GLM hook projection rows".into()));
        }
        let storage = layout
            .storage()
            .map_err(|e| Refusal::InvalidFact(format!("GLM hook projection: {e}")))?;
        for (owner, bytes) in storage.owners {
            self.add(
                &format!("{name}.storage.{}", owner.replace(' ', "_")),
                bytes as u64,
                lifetime,
                category,
                None,
            )?;
        }
        for (&field, &bytes) in &layout.extents {
            let (owner, offset) = if let Some(&offset) = storage.route_offsets.get(field) {
                ("route_arena", offset)
            } else {
                (field, 0)
            };
            self.add(
                &format!("{name}.view.{field}"),
                bytes as u64,
                lifetime,
                category,
                Some((format!("{name}.storage.{owner}"), offset as u64)),
            )?;
        }
        Ok(())
    }
}

impl HookBuffers {
    pub fn components(&self) -> Result<Vec<Component>, Refusal> {
        if self.device > 1 || self.maximum_pages == 0 {
            return Err(Refusal::InvalidFact("GLM hook device/capacity".into()));
        }
        let mut b = Builder {
            prefix: format!("glm.target.gpu.{}", self.device),
            device: self.device,
            maximum: self.maximum_pages,
            out: Vec::new(),
        };
        for (index, kind) in ["decode", "prefill"].into_iter().enumerate() {
            // Decode hooks live in the workspace the startup warm pass allocates.
            // Prefill hooks live in lanes allocated by the first live prefill after Ready.
            let workspace = Lifetime {
                first: if kind == "prefill" {
                    Phase::Growth
                } else {
                    Phase::Warmup
                },
                last: Phase::Growth,
            };
            if let Some(core) = &self.core {
                let projection = if index == 0 {
                    &core.decode
                } else {
                    &core.prefill
                };
                if let Some(projection) = projection {
                    b.projection(
                        &format!("{kind}.core.projection"),
                        projection,
                        workspace,
                        Category::Workspace,
                    )?;
                }
                if core.native_scratch[index] > 0 {
                    b.add(&format!("{kind}.core.native.scratch"), core.native_scratch[index] as u64,
                        workspace, Category::Workspace, None)?;
                }
                if let Some(stages) = &core.stages {
                    for (&field, &bytes) in &stages[index].extents {
                        b.add(
                            &format!("{kind}.core.stage.{field}"),
                            bytes as u64,
                            workspace,
                            Category::Workspace,
                            None,
                        )?;
                    }
                }
            }
        }
        if let Some(core) = &self.core {
            for (name, bytes, category) in [
                ("target_head", core.fp8_head_scratch, Category::Workspace),
                ("draft_head", core.fp8_draft_head_scratch, Category::Drafter),
            ] {
                if let Some(bytes) = bytes {
                    b.add(&format!("core.{name}.fp8_scratch"), bytes as u64,
                        Lifetime::TARGET, category, None)?;
                }
            }
            // bind_core/bind_draft_core_head allocate after target KV, before warmup.
            for (name, layout, category) in [
                ("target_head", &core.target_head, Category::Workspace),
                ("draft_head", &core.draft_head, Category::Drafter),
            ] {
                if let Some(layout) = layout {
                    b.projection(&format!("core.{name}"), layout, Lifetime::TARGET, category)?;
                }
            }
        }
        Ok(b.out)
    }
}

#[cfg(test)]
mod tests;
