//! `ling33-golden`: what a served Ling-3.3-flash launch must prove beside answering requests. So far the part that reads
//! what a sequence has left on the cards; the cases follow with the command (#1398).
use super::{engine::Engine, layers::Buf};
use crate::shared::{golden_identity::{hex, Part}, prefix::view};
use anyhow::{ensure, Result};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_ling33::families::ling33::cache::{kda_ordinal, mla_bank};
use sha2::{Digest, Sha256};
use std::ops::Range;

/// What the engine keeps of the sequence in `slot` between steps, beside its pages: of every KDA layer the recurrent state
/// and the convolution tail on each GPU, and of every MLA layer the open block on the GPU that has the layer. In the order of
/// the layers, so that the first part that differs is where a difference began. `read` copies a buffer of a GPU once the
/// steps queued there have run.
pub fn slot_state(engine: &Engine<'_>, slot: usize, mut read: impl FnMut(usize, Buffer, &mut [u8]) -> Result<()>) -> Result<Vec<Part>> {
    let cfg = &engine.cfg;
    let (mut parts, mut bytes) = (Vec::new(), Vec::new());
    // `of_layer` holds all slots of one layer, and `own` and `first` are places in the allocation of all layers.
    let mut part = |name: String, gpu: usize, of_layer: Buffer, own: Range<usize>, first: usize| -> Result<()> {
        bytes.resize(own.len(), 0);
        read(gpu, view(of_layer, own.start - first, own.len())?, &mut bytes)?;
        parts.push(Part { name, sha256: hex(Sha256::new_with_prefix(&bytes)) });
        Ok(())
    };
    for layer in 0..cfg.layers {
        for (n, gpu) in engine.gpus.iter().enumerate() {
            let states = &gpu.states.layout;
            ensure!(slot < states.slots, "Ling-3.3 has no slot {slot}");
            if let Some(kda) = kda_ordinal(cfg, layer) {
                part(format!("layer {layer} KDA state, GPU {n}"), n, engine.buffer(n, 0, Buf::KdaState(kda))?, states.slot(kda, slot),
                    states.layer_state(kda).start)?;
                part(format!("layer {layer} convolution tail, GPU {n}"), n, engine.buffer(n, 0, Buf::KdaConv(kda))?, states.conv_slot(kda, slot),
                    states.conv_layer(kda).start)?;
            } else if let (Some(local), Some(bank)) = (states.owned_mla_layers.iter().position(|&owned| owned == layer), mla_bank(cfg, layer)) {
                part(format!("layer {layer} CSA tail, GPU {n}"), n, engine.buffer(n, 0, Buf::Tails(bank))?, states.tail(local, slot),
                    states.tail(local, 0).start)?;
            }
        }
    }
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{families::ling33::scheduler::fixture::{on_fixture, SLOTS}, shared::qwen::scheduler::Backend as _};

    /// Every layer has its parts under its own name, and a part is exactly the bytes of its slot: a changed byte at either
    /// end of one changes that part of that slot and nothing else.
    #[test]
    fn the_parts_of_a_slot_are_its_own_bytes_of_every_layer() -> Result<()> {
        on_fixture(1, |rig| {
            let (engine, library) = (rig.backend.engine(), rig.backend.library());
            let all = || (0..SLOTS).map(|slot| slot_state(engine, slot, |gpu, buffer, out| rig.backend.read(gpu, buffer, out))).collect::<Result<Vec<_>>>();
            let mut before = all()?;
            let cfg = &engine.cfg;
            let names = (0..cfg.layers).flat_map(|layer| match kda_ordinal(cfg, layer) {
                Some(_) => vec![format!("layer {layer} KDA state, GPU 0"), format!("layer {layer} convolution tail, GPU 0")],
                None => vec![format!("layer {layer} CSA tail, GPU 0")],
            }).collect::<Vec<_>>();
            let (kda, mla) = (cfg.kda_layers(), cfg.mla_layers());
            assert!(kda.len() > 1 && mla.len() > 1 && names.len() == 2 * kda.len() + mla.len());
            for parts in &before { assert_eq!(parts.iter().map(|part| part.name.clone()).collect::<Vec<_>>(), names); }

            for (buf, name) in [(Buf::KdaState(1), format!("layer {} KDA state, GPU 0", kda[1])),
                (Buf::KdaConv(1), format!("layer {} convolution tail, GPU 0", kda[1])), (Buf::Tails(1), format!("layer {} CSA tail, GPU 0", mla[1]))] {
                let of_layer = engine.buffer(0, 0, buf)?;
                let per_slot = of_layer.bytes / SLOTS;
                for (slot, at) in [(2, 2 * per_slot), (2, 3 * per_slot - 1), (SLOTS - 1, of_layer.bytes - 1), (0, 0)] {
                    let byte = view(of_layer, at, 1)?;
                    let mut old = [0];
                    rig.backend.read(0, byte, &mut old)?;
                    library.copy_h2d(byte, &[!old[0]])?;
                    let after = all()?;
                    for (n, (was, is)) in before.iter().zip(&after).enumerate() {
                        let changed = was.iter().zip(is).filter(|(was, is)| was != is).map(|(_, is)| is.name.as_str()).collect::<Vec<_>>();
                        assert_eq!(changed, if n == slot { vec![name.as_str()] } else { Vec::new() }, "byte {at} of {buf:?}, slot {n}");
                    }
                    before = after;
                }
            }
            assert!(slot_state(engine, SLOTS, |gpu, buffer, out| rig.backend.read(gpu, buffer, out)).is_err());
            Ok(())
        })
    }
}
