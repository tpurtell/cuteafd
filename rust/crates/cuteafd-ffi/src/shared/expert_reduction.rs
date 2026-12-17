//! Which compiled expert capacities may serve decode rows: those whose reduction
//! recipe equals m1's, so a row keeps its bits whatever the wave's row count.

/// Frozen compatibility set shared by native and EXL3 expert execution.
/// Launch capacity may vary; every decode variant must match canonical m1 sums.
#[derive(Debug)]
pub struct ExpertReductionPlan {
    decode: Vec<(usize, usize)>,
    decode_rows: usize,
    stream_capacities: Vec<(usize, crate::V41ExpertReduction)>,
}

impl ExpertReductionPlan {
    pub fn new<S: Eq + std::fmt::Debug>(variants: &[(usize, S)], decode_rows: usize) -> anyhow::Result<Self> {
        use anyhow::{ensure, Context};
        let canonical = &variants
            .iter()
            .find(|(capacity, _)| *capacity == 1)
            .context("expert package needs canonical m1 reduction")?
            .1;
        ensure!(
            variants.iter().all(|(capacity, _)| *capacity > 0),
            "expert export capacity must be positive"
        );
        let maximum = variants
            .iter()
            .map(|(capacity, _)| *capacity)
            .max()
            .context("empty expert reduction package")?;
        let mut decode: Vec<_> = variants
            .iter()
            .enumerate()
            .filter(|(_, (capacity, signature))| *capacity <= decode_rows && signature == canonical)
            .map(|(index, (capacity, _))| (*capacity, index))
            .collect();
        decode.sort_unstable();
        ensure!(decode.last().is_some_and(|&(capacity, _)| capacity >= maximum.min(decode_rows)),
            "expert package has no export covering {} decode rows with canonical m1 reduction {canonical:?}; admitted capacity/recipes: {variants:?}; export a matching capacity",
            maximum.min(decode_rows));
        let decode_rows = decode.last().unwrap().0;
        Ok(Self { decode, decode_rows, stream_capacities: Vec::new() })
    }

    /// [`Self::new`] for a package that launches its first fitting capacity: there a
    /// decode capacity with another recipe would run, so it is an error, not skipped.
    pub fn uniform<S: Eq + std::fmt::Debug>(variants: &[(usize, S)], decode_rows: usize) -> anyhow::Result<Self> {
        use anyhow::{bail, Context};
        let canonical = &variants.iter().find(|(capacity, _)| *capacity == 1)
            .context("expert package needs canonical m1 reduction")?.1;
        if let Some((capacity, recipe)) = variants.iter()
            .find(|(capacity, recipe)| *capacity <= decode_rows && recipe != canonical) {
            bail!("decode capacity m{capacity} computes {recipe:?}, m1 computes {canonical:?}; \
                a row would change its bits with the rows beside it");
        }
        Self::new(variants, decode_rows)
    }

    /// One compiled-recipe check for all native families and routed-expert owners.
    pub fn native(
        library: &crate::NativeLibrary,
        infos: impl IntoIterator<Item = crate::V41ExpertInfo>,
    ) -> anyhow::Result<Self> {
        use anyhow::{ensure, Context};
        let infos = infos.into_iter().collect::<Vec<_>>();
        let role = infos.first().context("empty native expert package")?.role;
        let exports = library.native_expert_exports(role)?;
        ensure!(infos.iter().all(|info| info.role == role && exports.capacities.contains(&info.capacity_rows)),
            "loaded native expert roles/capacities differ from the installed package contract");
        let decode_rows = *exports.decode.last().context("empty native decode capacities")? as usize;
        let variants = infos.into_iter().map(|info| {
            let recipe = library.native_expert_reduction(&info).with_context(|| {
                format!("native MXFP4 role {} m{} reduction export", info.role, info.capacity_rows)
            })?;
            if info.capacity_rows as usize <= decode_rows {
                ensure!(recipe.plane_fold == 1 && recipe.implementation == 1,
                    "native MXFP4 role {} m{} decode requires ordered FP32 slice planes, got {recipe:?}",
                    info.role, info.capacity_rows);
            }
            Ok((info.capacity_rows as usize, recipe))
        }).collect::<anyhow::Result<Vec<_>>>()?;
        Self::native_recipes(&variants, decode_rows)
            .context("native MXFP4 decode differs from canonical m1 slice/fold recipe")
    }

    pub fn native_recipes(variants: &[(usize, crate::V41ExpertReduction)], decode_rows: usize) -> anyhow::Result<Self> {
        let mut plan = Self::uniform(variants, decode_rows)?;
        plan.stream_capacities = variants.iter().filter_map(|(capacity, recipe)|
            recipe.is_native_stream().then_some((*capacity, *recipe))).collect();
        Ok(plan)
    }

    pub fn decode_rows(&self) -> usize {
        self.decode_rows
    }

    pub fn merges_stream_capacity(&self, capacity: usize) -> bool {
        self.stream_recipe(capacity).is_some()
    }

    pub fn stream_recipe(&self, capacity: usize) -> Option<crate::V41ExpertReduction> {
        self.stream_capacities.iter().find(|(rows, _)| *rows == capacity).map(|(_, recipe)| *recipe)
    }

    pub fn execution_index(
        &self,
        rows: usize,
        required: usize,
        capacities: impl Iterator<Item = usize>,
    ) -> anyhow::Result<usize> {
        use anyhow::{ensure, Context};
        ensure!(rows > 0, "expert live rows must be positive");
        if rows <= self.decode_rows {
            return self
                .decode
                .iter()
                .find(|&&(capacity, _)| capacity >= rows)
                .map(|&(_, index)| index)
                .context("decode exceeds fixed expert reduction plan");
        }
        capacities
            .enumerate()
            .find(|&(_, capacity)| capacity >= required)
            .map(|(index, _)| index)
            .context("no expert execution for admitted rows")
    }
}

#[cfg(test)]
mod tests {
    use super::ExpertReductionPlan;

    #[test]
    fn one_different_decode_capacity_is_an_error_and_a_wide_one_is_not() {
        let same = [(1, "a"), (16, "a"), (80, "a"), (128, "a"), (4096, "b")];
        ExpertReductionPlan::uniform(&same, 128).unwrap();
        for index in 1..4 {
            let mut other = same;
            other[index].1 = "b";
            let error = ExpertReductionPlan::uniform(&other, 128).unwrap_err().to_string();
            assert!(error.contains(&format!("m{} computes", other[index].0)), "{error}");
        }
        assert!(ExpertReductionPlan::uniform(&same[1..], 128).is_err(), "m1 is missing");
        // `new` alone skips the middle capacity, which a first-fit package would still launch.
        assert!(ExpertReductionPlan::new(&[(1, "a"), (16, "b"), (128, "a")], 128).is_ok());
    }
}
