//! CPU-only EXL3 semantic image, addressed after the device prefix in a push
//! rank's logical arena. It is never exposed to kernels or copied to the GPU.
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::{push_load::builder::Builder, push_load::builder::Destination, OfficialV41Catalog, V41Exl3Residency};

pub struct ValidationLayout {
    /// Each trellis job's codebook marker tensor and the four bytes it must hold.
    entries: Vec<(String, u32)>,
    base: u64,
}
impl ValidationLayout {
    pub fn exl3(
        residencies: &[V41Exl3Residency],
        base: u64,
        admitted_host_bytes: usize,
    ) -> Result<Self> {
        let entries = residencies
            .iter()
            .flat_map(|r| r.loads.iter().map(move |load| r.trellis_marker(load)))
            .filter_map(Result::transpose)
            .collect::<Result<Vec<_>>>()?;
        let bytes = entries
            .len()
            .checked_mul(4)
            .context("EXL3 validation size overflow")?;
        ensure!(
            bytes <= admitted_host_bytes && base.checked_add(bytes as u64).is_some(),
            "EXL3 validation image exceeds admission"
        );
        Ok(Self { entries, base })
    }
    pub fn bytes(&self) -> usize {
        self.entries.len() * 4
    }
    pub fn base(&self) -> u64 {
        self.base
    }
    pub fn append(
        &self,
        builder: &mut Builder,
        catalog: &OfficialV41Catalog,
        rank: u32,
    ) -> Result<()> {
        for (index, (name, _)) in self.entries.iter().enumerate() {
            let source = Builder::v41_source(catalog, name)?;
            ensure!(source.bytes == 4, "EXL3 multiplier is not a scalar");
            builder.contiguous(
                &source,
                0,
                4,
                Destination {
                    rank,
                    offset: self.base + index as u64 * 4,
                    bytes: 4,
                },
            )?;
        }
        Ok(())
    }
    pub fn validate(&self, image: &[u8]) -> Result<()> {
        ensure!(
            image.len() == self.bytes(),
            "EXL3 validation image length mismatch"
        );
        for ((name, expected), bytes) in self.entries.iter().zip(image.chunks_exact(4)) {
            ensure!(
                u32::from_le_bytes(bytes.try_into().unwrap()) == *expected,
                "unsupported EXL3 codebook marker {name}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validation_image_is_exact_and_semantic_not_a_checksum() -> Result<()> {
        let layout = ValidationLayout {
            entries: vec![("projection.mcg".into(), cuteafd_loader_io::Exl3Codebook::Mcg.multiplier())],
            base: 4096,
        };
        assert!(layout.validate(&[0; 4]).is_err());
        assert!(layout.validate(&[]).is_err());
        assert!(layout.validate(&0x83dcd12du32.to_le_bytes()).is_err());
        layout.validate(&0xcbac1fedu32.to_le_bytes())?;
        assert_eq!(layout.base(), 4096);

        let mul1_layout = ValidationLayout {
            entries: vec![("projection.mul1".into(), cuteafd_loader_io::Exl3Codebook::Mul1.multiplier())],
            base: 8192,
        };
        assert!(mul1_layout.validate(&0xcbac1fedu32.to_le_bytes()).is_err());
        mul1_layout.validate(&0x83dcd12du32.to_le_bytes())?;

        // FITQ markers hold the projection's code key.
        let fitq_layout = ValidationLayout {
            entries: vec![("projection.fitq".into(), cuteafd_loader_io::Exl3Codebook::FitqF32.marker_value(1046))],
            base: 0,
        };
        assert!(fitq_layout.validate(&4u32.to_le_bytes()).is_err());
        assert!(fitq_layout.validate(&0u32.to_le_bytes()).is_err());
        fitq_layout.validate(&1046u32.to_le_bytes())?;
        Ok(())
    }
}
