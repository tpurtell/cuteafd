//! The routed expert packages of one deployment. A model whose layers differ only in their activation has one package for
//! each kind; a card or a Spark worker loads all of them into one arena and picks the programs by layer.
use crate::expert_geometry::ExpertGeometry;
use std::path::PathBuf;

/// One package and the layers whose experts run its programs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertPackage {
    pub geometry: ExpertGeometry,
    /// The directory of its programs.
    pub package: PathBuf,
    /// Layers of the model, in any order.
    pub layers: Vec<usize>,
    /// Whether these layers bind the ragged (`-ragged`) sibling exports inside `package` (`#1537`).
    pub ragged: bool,
    /// Whether a card binds the programs for decode only (#1659): none of its layers here runs FITQ WS A8 prefill, so
    /// those programs are neither loaded nor given a workspace. The family's plan and its start set it alike.
    pub decode_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExpertPackageError {
    #[error("no expert package was given")]
    Empty,
    #[error("expert package {package} differs from {first} in more than its activation: {geometry} and {first_geometry}")]
    Geometry { package: String, first: String, geometry: String, first_geometry: String },
    #[error("expert packages {first} and {second} both cover layer {layer}")]
    Twice { layer: usize, first: String, second: String },
    #[error("no expert package covers layer {layer}")]
    Uncovered { layer: usize },
    #[error("the process runs experts of {process}, which is none of its expert packages: {packages}")]
    Process { process: String, packages: String },
}

impl ExpertPackage {
    fn name(&self) -> String { self.package.display().to_string() }

    /// Refuses `entries` unless they differ in nothing but the activation and no layer is in two of them.
    pub fn check(entries: &[Self]) -> Result<(), ExpertPackageError> {
        let first = entries.first().ok_or(ExpertPackageError::Empty)?;
        for (n, entry) in entries.iter().enumerate() {
            if (ExpertGeometry { activation: first.geometry.activation, ..entry.geometry }) != first.geometry {
                return Err(ExpertPackageError::Geometry { package: entry.name(), first: first.name(), geometry: entry.geometry.key(),
                    first_geometry: first.geometry.key() });
            }
            for earlier in &entries[..n] {
                if let Some(&layer) = entry.layers.iter().find(|layer| earlier.layers.contains(layer)) {
                    return Err(ExpertPackageError::Twice { layer, first: earlier.name(), second: entry.name() });
                }
            }
        }
        Ok(())
    }

    /// The entry of checked `entries` whose programs run the experts of `layer`.
    pub fn of(entries: &[Self], layer: usize) -> Result<&Self, ExpertPackageError> {
        entries.iter().find(|entry| entry.layers.contains(&layer)).ok_or(ExpertPackageError::Uncovered { layer })
    }

    /// Of `entries`, those with one of `layers`, each with the ascending positions in `layers` of its layers. An entry
    /// without a layer there binds no program and allocates nothing.
    pub fn held<'e>(entries: &'e [Self], layers: &[usize]) -> Vec<(&'e Self, Vec<usize>)> {
        entries.iter().filter_map(|entry| {
            let members: Vec<usize> = (0..layers.len()).filter(|&index| entry.layers.contains(&layers[index])).collect();
            (!members.is_empty()).then_some((entry, members))
        }).collect()
    }

    /// [`Self::check`], and every one of `layers` has its entry.
    pub fn check_cover(entries: &[Self], layers: &[usize]) -> Result<(), ExpertPackageError> {
        Self::check(entries)?;
        layers.iter().try_for_each(|&layer| Self::of(entries, layer).map(drop))
    }

    /// [`Self::check`], and `process`, the one geometry of the process ([`crate::expert_geometry`]), is exactly that of one
    /// entry. So the others differ from it in their activation only, and a single package is held to the process's geometry
    /// in full, as it was before there were entries. `entries` are all of the deployment's, whichever layers the caller holds:
    /// what depends on the activation is read from a layer's entry, never from the process.
    pub fn check_process(entries: &[Self], process: ExpertGeometry) -> Result<(), ExpertPackageError> {
        Self::check(entries)?;
        if entries.iter().any(|entry| entry.geometry == process) { return Ok(()); }
        let describe = |geometry: ExpertGeometry| format!("{} {:?}", geometry.key(), geometry.activation);
        Err(ExpertPackageError::Process { process: describe(process),
            packages: entries.iter().map(|entry| format!("{} ({})", entry.name(), describe(entry.geometry))).collect::<Vec<_>>().join(", ") })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(geometry: ExpertGeometry, name: &str, layers: std::ops::Range<usize>) -> ExpertPackage {
        ExpertPackage { geometry, package: name.into(), layers: layers.collect(), ragged: false, decode_only: false }
    }

    #[test]
    fn one_package_covers_its_layers_as_before() {
        let entries = [entry(ExpertGeometry::LING33_UNCLAMPED, "plain", 4..72)];
        ExpertPackage::check_cover(&entries, &[4, 71]).unwrap();
        assert_eq!(ExpertPackage::of(&entries, 3), Err(ExpertPackageError::Uncovered { layer: 3 }));
        assert_eq!(ExpertPackage::check(&[]), Err(ExpertPackageError::Empty));
    }

    #[test]
    fn two_packages_share_the_layers_by_activation() {
        let entries = [entry(ExpertGeometry::LING33_UNCLAMPED, "plain", 4..64), entry(ExpertGeometry::LING33_CLAMP10, "clamped", 64..72)];
        ExpertPackage::check_cover(&entries, &(4..72).collect::<Vec<_>>()).unwrap();
        assert_eq!(ExpertPackage::of(&entries, 63).unwrap().package, PathBuf::from("plain"));
        assert_eq!(ExpertPackage::of(&entries, 64).unwrap().geometry, ExpertGeometry::LING33_CLAMP10);
        assert_eq!(ExpertPackage::check_cover(&entries, &[3]), Err(ExpertPackageError::Uncovered { layer: 3 }));
        // Only the packages with a layer among those held, each with the places of its layers.
        let held = |layers: &[usize]| ExpertPackage::held(&entries, layers).into_iter()
            .map(|(entry, members)| (entry.package.to_str().unwrap(), members)).collect::<Vec<_>>();
        assert_eq!(held(&[62, 63, 64]), [("plain", vec![0, 1]), ("clamped", vec![2])]);
        assert_eq!(held(&[70, 71]), [("clamped", vec![0, 1])]);
        assert_eq!(held(&[]), []);
    }

    #[test]
    fn a_layer_in_two_packages_or_another_size_is_refused_by_name() {
        let twice = [entry(ExpertGeometry::LING33_UNCLAMPED, "plain", 4..65), entry(ExpertGeometry::LING33_CLAMP10, "clamped", 64..72)];
        let error = ExpertPackage::check(&twice).unwrap_err().to_string();
        assert_eq!(error, "expert packages plain and clamped both cover layer 64");
        let wider = ExpertGeometry { intermediate: 2560, ..ExpertGeometry::LING33_CLAMP10 };
        let error = ExpertPackage::check(&[twice[0].clone(), entry(wider, "wide", 65..72)]).unwrap_err().to_string();
        assert!(error.contains("wide differs from plain in more than its activation") && error.contains("i2560"), "{error}");
    }

    #[test]
    fn the_process_geometry_is_exactly_one_entrys() {
        let plain = entry(ExpertGeometry::LING33_UNCLAMPED, "plain", 4..64);
        let both = [plain.clone(), entry(ExpertGeometry::LING33_CLAMP10, "clamped", 64..72)];
        for process in [ExpertGeometry::LING33_UNCLAMPED, ExpertGeometry::LING33_CLAMP10] {
            ExpertPackage::check_process(&both, process).unwrap();
        }
        // One package: any difference from the process is refused, the activation too.
        ExpertPackage::check_process(&both[..1], ExpertGeometry::LING33_UNCLAMPED).unwrap();
        let error = ExpertPackage::check_process(&both[..1], ExpertGeometry::LING33_CLAMP10).unwrap_err().to_string();
        assert_eq!(error, "the process runs experts of h4096e512k8i1280l72 SiluPostClamp10, which is none of its expert packages: \
            plain (h4096e512k8i1280l72 SiluFp32Once)");
        // Two packages: a third activation or another size is none of them.
        let third = ExpertGeometry { activation: crate::expert_geometry::ExpertActivation::SiluClamp10, ..ExpertGeometry::LING33_UNCLAMPED };
        for process in [third, ExpertGeometry { layers: 71, ..ExpertGeometry::LING33_UNCLAMPED }, ExpertGeometry::GLM5_FLASH] {
            assert!(matches!(ExpertPackage::check_process(&both, process), Err(ExpertPackageError::Process { .. })), "{}", process.key());
        }
        // The entries are checked first.
        assert_eq!(ExpertPackage::check_process(&[], ExpertGeometry::LING33_UNCLAMPED), Err(ExpertPackageError::Empty));
    }

    #[test]
    fn uniform_and_ragged_entries_can_share_directory_and_geometry() {
        let uniform = ExpertPackage {
            geometry: ExpertGeometry::NEMOCHONK_FLASH,
            package: "rtx-tp2".into(),
            layers: vec![40, 42, 44],
            ragged: false,
            decode_only: false,
        };
        let ragged = ExpertPackage {
            geometry: ExpertGeometry::NEMOCHONK_FLASH,
            package: "rtx-tp2".into(),
            layers: vec![5, 7, 9],
            ragged: true,
            decode_only: false,
        };
        let both = [uniform, ragged];
        ExpertPackage::check_process(&both, ExpertGeometry::NEMOCHONK_FLASH).unwrap();
        ExpertPackage::check_cover(&both, &[5, 7, 9, 40, 42, 44]).unwrap();
        assert!(ExpertPackage::of(&both, 5).unwrap().ragged);
        assert!(!ExpertPackage::of(&both, 40).unwrap().ragged);
        let held = ExpertPackage::held(&both, &[5, 9, 40]);
        assert_eq!(held.len(), 2);
        assert!(!held[0].0.ragged && held[0].1 == vec![2]);
        assert!(held[1].0.ragged && held[1].1 == vec![0, 1]);
    }
}
