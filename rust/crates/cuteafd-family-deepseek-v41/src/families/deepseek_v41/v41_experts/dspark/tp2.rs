//! Routed draft expert ownership and graph integration: native halves on both cards,
//! and EXL3 experts whole on the drafter's card or split over both.
use crate::shared::experts::{
    exl3::execution::Exl3Prefill,
    layer::ExpertLayer,
    rtx::{draft::{pair, whole, Layout}, exl3::{Exl3Tp2, Exl3Tp2Weights}, RtxSelectionPolicy},
};
#[cfg(test)]
use crate::shared::experts::rtx::draft::rank;
pub(super) const LAYOUT: Layout = Layout {
    geometry: cuteafd_core::ExpertGeometry { hidden: 5120, experts: 128, topk: 3, intermediate: 2304, layers: 3, activation: cuteafd_core::ExpertActivation::SiluClamp10 },
    stages: 3, owner: 1,
};
#[cfg(test)]
mod checkpoint_tests;

pub(super) use crate::shared::experts::rtx::draft::rank::Weights;
use super::{DsparkRouter, DsparkSharedFfn, DsparkWeights};
use crate::shared::memory::Tag;
use crate::shared::memory::device::{Allocation, Device, Stream};
use anyhow::{ensure, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::OfficialV41Catalog;
use std::{ffi::c_void, path::{Path, PathBuf}, rc::Rc};

/// Draft waves share the target's canonical decode arithmetic: every width up to 128 rows
/// runs a capacity reducing like m1, so the live member count never changes the result.
const EXL3_SELECTION: RtxSelectionPolicy = RtxSelectionPolicy::CanonicalDecode;

/// EXL3 experts of all three stages, one shard per card, run by `package`.
pub(super) struct Exl3Experts<'a> {
    ranks: Vec<Exl3Tp2Weights<'a>>,
    package: PathBuf,
}
impl<'a> Exl3Experts<'a> {
    #[cfg(test)]
    pub fn none() -> Self { Self { ranks: Vec::new(), package: PathBuf::new() } }
    pub fn cards(&self) -> usize { self.ranks.len() }
    pub fn package(&self) -> &Path { &self.package }
    pub fn layers(cards: usize, rank: usize) -> [ExpertLayer; 3] {
        [0, 1, 2].map(|stage| if cards == 1 { ExpertLayer::Dspark { stage } } else { ExpertLayer::DsparkTp2 { stage, rank } })
    }
    /// One card's arena of all three stages and its largest transient load staging.
    pub fn residency(catalog: &OfficialV41Catalog, device: i32, cards: usize, rank: usize) -> Result<(usize, usize)> {
        let layers = Self::layers(cards, rank);
        let arena = crate::shared::experts::weight_layout::layout(device, "exl3",
            crate::shared::experts::exl3::regions(catalog, layers)?)?.bytes();
        let staging = layers.into_iter().try_fold(0usize, |largest, layer|
            Ok::<_, anyhow::Error>(largest.max(crate::shared::experts::exl3::planned_residency(catalog, layer)?.packing_scratch_bytes())))?;
        Ok((arena, staging))
    }
    /// `devices` in rank order; `max_rows` is the widest draft lane.
    pub fn load(devices: &[Device<'a>], catalog: &OfficialV41Catalog, package: &Path, max_rows: u32) -> Result<Self> {
        let cards = devices.len();
        let ranks = devices.iter().enumerate().map(|(rank, &device)| {
            let layers = Self::layers(cards, rank);
            let arena = device.run(|| crate::shared::experts::exl3::arena(device, catalog, layers))?;
            let regions = layers.map(|layer| crate::shared::experts::weight_layout::name(layer, 0));
            Exl3Tp2Weights::draft_regions(device, catalog, LAYOUT.geometry, package, rank, cards, &regions,
                max_rows as usize, EXL3_SELECTION, &arena)
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self { ranks, package: package.to_owned() })
    }
    /// One rank's EXL3 workspace and FP32 token sums for one stage of one lane.
    fn workspace(package: &Path, capacity: u32) -> Result<usize> {
        let geometry = LAYOUT.geometry;
        Exl3Tp2::workspace_bytes_for_selection_aligned(package, geometry.hidden as usize, capacity as usize,
            cuteafd_core::Exl3RowPolicy::for_geometry(geometry), EXL3_SELECTION,
            Exl3Tp2::input_format_for(geometry), Exl3Prefill::A16,
            crate::shared::experts::exl3::execution::Exl3WorkspaceAlign::for_rtx_geometry(geometry))
    }
}

enum Routed<'a> {
    Pair(pair::Pair<'a>),
    Whole(whole::Whole<'a>),
}

/// One stage in one lane. The containing chain owns its external capture stream.
pub(super) struct RoutedWave<'w, 'a> {
    routed: Routed<'a>,
    inputs: [Allocation<'a>;3],
    shared: Allocation<'a>,
    owner: &'w DsparkWeights<'a>,
    stage: usize,
    capacity: u32,
}
impl<'w,'a> RoutedWave<'w,'a> {
    pub fn device_bytes(library:&NativeLibrary,capacity:u32)->Result<[usize;2]> {
        let mut bytes=pair::Pair::device_bytes(library,capacity,LAYOUT)?;
        bytes[1]+=Self::root_bytes(capacity);
        Ok(bytes)
    }
    /// BF16 rows, routes and the shared expert's rows on the drafter's card.
    fn root_bytes(capacity:u32)->usize {
        capacity as usize * (10240 * 2 + 12 * 2)
            + cuteafd_core::aligned_device::aligned_64k_pad(capacity as usize * 10240)
    }
    /// `[peer, drafter]` bytes of one stage's EXL3 wave; a single card has no peer.
    pub fn exl3_device_bytes(package:&Path,capacity:u32,cards:usize)->Result<[usize;2]> {
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::DraftArenas;
        ensure!(matches!(cards,1|2),"draft EXL3 experts run on one or two cards");
        let workspace=Exl3Experts::workspace(package,capacity)? as u64;
        let arenas=DraftArenas::exl3(vec![workspace],(cards==2).then(||vec![workspace]),u64::from(capacity));
        let [peer,root]=if cards==2 {arenas.halves} else {[Vec::new(),arenas.whole]};
        Ok([usize::try_from(peer.iter().sum::<u64>())?,usize::try_from(root.iter().sum::<u64>())?])
    }
    pub fn new(owner:&'w DsparkWeights<'a>,weights:[Rc<Weights<'a>>;2],stage:usize,capacity:u32)->Result<Self> {
        ensure!(stage<3 && owner.library.cuda_get_device()?==1,"draft TP2 transformer must reside on RTX1");
        Self::over(owner,Routed::Pair(pair::Pair::new(weights,capacity,LAYOUT)?),stage,capacity)
    }
    pub fn new_exl3(owner:&'w DsparkWeights<'a>,experts:&Exl3Experts<'a>,stage:usize,capacity:u32)->Result<Self> {
        let device=owner.standalone.device;
        ensure!(stage<3 && owner.library.cuda_get_device()?==device.id
            && experts.ranks.last().is_some_and(|rank|rank.device().id==device.id),"draft EXL3 stage or drafter card differs");
        let routed=match &experts.ranks[..] {
            [whole]=>Routed::Whole(whole::Whole::new(whole,None,capacity,LAYOUT)?),
            [left,right]=>Routed::Pair(pair::Pair::new_exl3([left,right],[None,None],capacity,LAYOUT)?),
            _=>anyhow::bail!("draft EXL3 experts run on one or two cards"),
        };
        Self::over(owner,routed,stage,capacity)
    }
    fn over(owner:&'w DsparkWeights<'a>,routed:Routed<'a>,stage:usize,capacity:u32)->Result<Self> {
        let device=owner.standalone.device;
        Ok(Self {routed,
            inputs:[Allocation::aligned_64k(device,capacity as usize*10240,Tag::drafter_workspace("v41/draft-tp2"))?,Allocation::new(device,capacity as usize*12,Tag::drafter_workspace("v41/draft-tp2"))?,Allocation::new(device,capacity as usize*12,Tag::drafter_workspace("v41/draft-tp2"))?],
            shared:Allocation::new(device,capacity as usize*10240,Tag::drafter_workspace("v41/draft-tp2"))?,owner,stage,capacity})
    }
    pub fn peer_stream(&self)->Option<Rc<Stream<'a>>> {match &self.routed {Routed::Pair(pair)=>Some(pair.peer_stream()),Routed::Whole(_)=>None}}
    pub fn synchronize(&self)->Result<()> {
        let root=self.owner.standalone.drain();
        let peer=match &self.routed {Routed::Pair(pair)=>pair.drain_peer(),Routed::Whole(_)=>Ok(())};
        root.and(peer)
    }
    pub fn inputs(&self)->[CuteafdDeviceBuffer;3] {self.inputs.each_ref().map(|a|a.buffer)}
    pub fn output(&self)->CuteafdDeviceBuffer {match &self.routed {Routed::Pair(pair)=>pair.output(),Routed::Whole(whole)=>whole.output()}}
    /// Caller retains/drains external stream and destroys captured graphs first.
    pub unsafe fn enqueue(&mut self,router:&mut DsparkRouter<'_, '_>,shared:&mut DsparkSharedFfn<'_, '_>,rows:u32,stream:*mut c_void)->Result<()> {
        ensure!(rows>0 && rows<=self.capacity && router.matches_stage(self.owner,self.stage)
            && shared.matches_stage(self.owner,self.stage),"draft TP2 FFN stage or extent differs");
        let inputs=self.inputs();
        unsafe {
            router.enqueue(inputs,rows as usize,stream)?;
            shared.enqueue(inputs[0],self.shared.buffer,rows,stream)?;
            match &mut self.routed {
                Routed::Pair(pair)=>pair.enqueue(self.stage,rows,inputs,Some(self.shared.buffer),stream),
                Routed::Whole(whole)=>whole.enqueue(self.stage,rows,inputs,self.shared.buffer,stream),
            }
        }
    }
}

#[cfg(test)]
mod exl3_tests {
    use super::*;
    use crate::families::deepseek_v41::v41_experts::{exl3_draft_package, exl3_tests::{catalog, write_a8_siblings, write_package}};

    /// The terms the planner prices per stage and lane (#887): W = package workspace with its
    /// FP32 token sums; wire rows 5280 B, BF16 rows 10240 B, routes 2 x 12 B.
    #[test]
    fn exl3_draft_wave_prices_its_shards_and_exchange() -> Result<()> {
        let (catalog, root) = (catalog(), tempfile::tempdir()?);
        let packages = [1, 2].map(|cards| exl3_draft_package(root.path(), &catalog, cards).unwrap());
        let missing = format!("{:#}", RoutedWave::exl3_device_bytes(&packages[0], 80, 1).unwrap_err());
        assert!(missing.contains("exl3-v41_dspark-k34-mul1"), "{missing}");
        write_package(&packages[0], [3, 4], 128, 3, 2304)?;
        write_package(&packages[1], [3, 4], 128, 3, 1152)?;
        for capacity in [1u32, 80, 128, 448] {
            let rows = capacity as usize;
            let root_pad = cuteafd_core::aligned_device::aligned_64k_pad(rows * 10240);
            let wire_pad = cuteafd_core::aligned_device::aligned_64k_pad(rows * 5280);
            let root_rows = rows * (2 * 10240 + 2 * 12) + root_pad;
            let whole = Exl3Experts::workspace(&packages[0], capacity)?;
            assert_eq!(RoutedWave::exl3_device_bytes(&packages[0], capacity, 1)?,
                [0, whole + rows * (5280 + 10240) + wire_pad + root_rows]);
            let half = Exl3Experts::workspace(&packages[1], capacity)?;
            assert_eq!(RoutedWave::exl3_device_bytes(&packages[1], capacity, 2)?,
                [half + rows * (5280 + 24) + wire_pad, half + rows * (5280 + 20480 + 10240 + 10240) + wire_pad + root_rows]);
            // The shared price is what the shared owners allocate.
            let [peer, home] = pair::Pair::exl3_device_bytes(half, capacity, LAYOUT)?;
            assert_eq!(RoutedWave::exl3_device_bytes(&packages[1], capacity, 2)?, [peer, home + RoutedWave::root_bytes(capacity)]);
            assert_eq!(RoutedWave::exl3_device_bytes(&packages[0], capacity, 1)?[1],
                whole::Whole::device_bytes(whole, capacity, LAYOUT)? + RoutedWave::root_bytes(capacity));
        }
        Ok(())
    }

    #[test]
    fn exl3_draft_waves_wider_than_128_rows_stay_exact() -> Result<()> {
        // A drafter wave holds up to 448 rows, above the capacities where a routed prefill turns to int8 (#898):
        // the drafter's own package runs its 16-bit programs there, even if someone adds int8 ones.
        let (catalog, root) = (catalog(), tempfile::tempdir()?);
        for cards in [1usize, 2] {
            let package = exl3_draft_package(root.path(), &catalog, cards)?;
            write_package(&package, [3, 4], 128, 3, 2304 / cards as u32)?;
            let exact = RoutedWave::exl3_device_bytes(&package, 448, cards)?;
            write_a8_siblings(&package)?;
            assert_eq!(RoutedWave::exl3_device_bytes(&package, 448, cards)?, exact);
            std::fs::remove_dir_all(package.join("m256"))?;
            assert!(RoutedWave::exl3_device_bytes(&package, 448, cards).is_err(), "int8 never stands in");
        }
        Ok(())
    }
    #[test]
    fn exl3_draft_arena_holds_all_three_stages_of_one_shard() -> Result<()> {
        let catalog = catalog();
        let (whole, _) = Exl3Experts::residency(&catalog, 0, 1, 0)?;
        let halves = [0, 1].map(|rank| Exl3Experts::residency(&catalog, rank as i32, 2, rank).unwrap().0);
        for (arena, cards, rank) in [(whole, 1, 0), (halves[0], 2, 0), (halves[1], 2, 1)] {
            let stages = crate::shared::experts::exl3::regions(&catalog, Exl3Experts::layers(cards, rank))?;
            assert_eq!(stages.len(), 3);
            assert!(arena >= stages.iter().map(|(_, bytes)| bytes).sum::<usize>());
        }
        assert!(halves.iter().all(|&half| half < whole && half > whole / 3), "{whole} {halves:?}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::shared::memory::device::{Allocation,Device,Stream};
    use anyhow::{ensure,Result};
    use cuteafd_ffi::NativeLibrary;

    fn bf16(value:f32)->u16 {
        let bits=value.to_bits();
        ((bits.wrapping_add(0x7fff+((bits>>16)&1)))>>16) as u16
    }
    fn f32_bf16(value:f32)->f32 {f32::from_bits(u32::from(bf16(value))<<16)}

    #[test]
    #[ignore = "requires native draft TP2 AOT and two CUDA GPUs"]
    fn cuda_dspark_tp2_interfaces_and_ordered_reduction()->Result<()> {
        let library = unsafe {
            NativeLibrary::load_for_experts(
                std::env::var("CUTEAFD_NATIVE_LIB")?,
                cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            )?
        };
        let mut comparisons=0;
        let mut rounding_distinguished=false;
        for id in [0,1] {
            let device=Device {library:&library,id};
            for capacity in [1,16,80,256,1024,4096] {
                let kernel=device.run(||library.v41_dspark_tp2_expert_kernel(capacity))?;
                let info=kernel.info();
                ensure!((info.role,info.experts,info.logical_intermediate,info.topk,info.input_dtype)
                    ==(4,128,1152,3,7),"draft TP2 native geometry differs");
                assert!(!kernel.accumulates_tokens());
            }
            for capacity in [1,16,64,256,1024,4096] {
                let backbone=device.run(||library.v41_tp2_expert_kernel(capacity))?;
                assert_eq!(backbone.info().role,3);
            }
            let reducer=library.v41_route_reducer()?;
            let stream=Stream::new(device)?;
            for rows in [1usize,7,16] {
                for (ranks,topk) in [(1usize,3usize),(2,3),(4,6)] {
                    let count=rows*5120;let plane_count=count*topk;
                    let planes=(0..ranks).map(|_|Allocation::new(device,plane_count*4, crate::shared::memory::TEST)).collect::<Result<Vec<_>>>()?;
                    let shared=Allocation::new(device,count*2, crate::shared::memory::TEST)?;
                    let output=Allocation::new(device,count*2, crate::shared::memory::TEST)?;
                    let pointers=std::array::from_fn(|rank|planes.get(rank).map_or(std::ptr::null(),|p|p.buffer.ptr.cast::<f32>()));
                    for with_shared in [false,true] {
                        let shared_ptr=if with_shared {shared.buffer.ptr.cast::<u16>()} else {std::ptr::null_mut()};
                        let graph=device.run(||unsafe {
                            library.cuda_graph_begin_capture(stream.raw)?;
                            let queued=reducer.launch(pointers,shared_ptr,output.buffer.ptr.cast(),rows as u32,
                                ranks as u32,topk as u32,stream.raw);
                            let captured=library.cuda_graph_end_capture_for_test(stream.raw);
                            match (queued,captured) {
                                (Ok(()),Ok(graph))=>Ok(graph),
                                (Err(error),Ok(graph))=>{library.cuda_graph_exec_destroy(graph)?;Err(error)},
                                (Err(error),Err(_)) | (Ok(()),Err(error))=>Err(error),
                            }
                        })?;
                        let checked=(||->Result<()> {
                            for seed in [0usize,3,11] {
                                let values:Vec<Vec<f32>>=(0..ranks).map(|rank|(0..plane_count).map(|i|
                                    (((i*17+rank*13+seed)%43) as f32-21.0)*0.047+rank as f32*0.003).collect()).collect();
                                for (plane,values) in planes.iter().zip(&values) {
                                    let bytes:Vec<u8>=values.iter().flat_map(|v|v.to_ne_bytes()).collect();
                                    device.run(||library.copy_h2d(plane.buffer,&bytes))?;
                                }
                                let shared_values:Vec<f32>=(0..count).map(|i|f32_bf16(((i+seed)%13) as f32*0.031)).collect();
                                let bytes:Vec<u8>=shared_values.iter().flat_map(|&v|bf16(v).to_ne_bytes()).collect();
                                device.run(||library.copy_h2d(shared.buffer,&bytes))?;
                                device.run(||unsafe {library.cuda_graph_launch(graph,stream.raw)})?;
                                stream.drain()?;
                                let mut actual=vec![0;count*2];device.run(||library.copy_d2h_quiescent(&mut actual,output.buffer))?;
                                for index in 0..count {
                                    let (row,col)=(index/5120,index%5120);let mut total=0f32;let mut wrong=0f32;
                                    for route in 0..topk {
                                        let offset=(row*topk+route)*5120+col;
                                        let mut sum=values[0][offset];let mut rounded=f32_bf16(sum);
                                        for rank in 1..ranks {sum+=values[rank][offset];rounded+=f32_bf16(values[rank][offset]);}
                                        total+=f32_bf16(sum);wrong+=rounded;
                                    }
                                    if with_shared {total+=shared_values[index];wrong+=shared_values[index];}
                                    if ranks==2 && bf16(total)!=bf16(wrong) {rounding_distinguished=true;}
                                    let got=u16::from_ne_bytes([actual[index*2],actual[index*2+1]]);
                                    ensure!(got==bf16(total),"route reduction differs: gpu={id} rows={rows} ranks={ranks} shared={with_shared} seed={seed} index={index}");
                                }
                                comparisons+=1;
                            }
                            Ok(())
                        })();
                        device.run(||unsafe {library.cuda_graph_exec_destroy(graph)})?;
                        checked?;
                    }
                }
            }
        }
        ensure!(rounding_distinguished,"fixture did not distinguish premature rank rounding");
        eprintln!("draft/backbone metadata coexist; {comparisons} changed-input graph reductions exact");
        Ok(())
    }
}
