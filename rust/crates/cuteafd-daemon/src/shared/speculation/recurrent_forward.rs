//! Shared recurrent block body. Target bindings own taps/verify/commit; the
//! numerical producers and row-parallel rank reductions live here.
use super::recurrent_weights::{ProjectionWeight, Weights};
use crate::shared::{dense_trellis::{Projection, ProjectionLayout, ProjectionScratch},
    memory::{device::{Allocation, Device, Stream}, Tag}};
use anyhow::{ensure, Context, Result};
use cuteafd_core::GqaPlaneKvLayout;
use cuteafd_ffi::{draft_projection::{DraftProjections, ProjectionOutput},
    dense_trellis::TrellisDType, programs::Programs, recurrent_draft::{Op, Primitive}, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader::formats::block_dspark::recurrent::{RecurrentBlockConfig,
    runtime::RecurrentRuntimeLayout};
use std::{collections::BTreeMap, ffi::c_void, rc::Rc};

type Shape = (usize,usize);

pub(crate) struct ProgramsForRank<'a> {
    pub(super) plain: DraftProjections<'a>,
    pub(super) f32: DraftProjections<'a>,
    compressed: BTreeMap<String,Projection<'a>>,
    compressed_scratch: Option<ProjectionScratch<'a>>,
    pub(super) trellis_add: Option<cuteafd_ffi::F32Add<'a>>,
    fp8: Option<(cuteafd_ffi::native_attention::Fp8Projections<'a>, Allocation<'a>)>,
    pub mix: Primitive<'a>, pub init: Primitive<'a>, pub residual_norm: Primitive<'a>,
    pub rotary: Primitive<'a>, pub context_rotary: Primitive<'a>, pub silu: Primitive<'a>,
    pub store: ContextStore<'a>,
    pub head:Option<HeadPrograms<'a>>,
}

pub(crate) enum ContextStore<'a> {
    Export(Primitive<'a>),
    NativeI8,
}

pub(crate) struct HeadPrograms<'a> {
    pub fold:Primitive<'a>,pub gate:Primitive<'a>,pub finish:Primitive<'a>,
    pub bias_raw:Primitive<'a>,pub bias_correction:Primitive<'a>,
}
impl<'a> ProgramsForRank<'a> {
    pub fn load(programs:&'a Programs<'a>,weights:&Weights<'a>,config:&RecurrentBlockConfig,
        layout:&RecurrentRuntimeLayout,device:Device<'a>)->Result<Self> {
        let c=&config.transformer;
        let local=layout.rank;
        let q=local.heads*c.head_dim; let kv=local.kv_heads*c.head_dim;
        let mut shapes=vec![(c.hidden,q),(c.hidden,kv),(q,c.hidden),(c.hidden,local.intermediate),
            (local.intermediate,c.hidden)];
        if local.rank==local.lead { shapes.extend([(c.hidden,config.padded_vocab),(c.markov_rank,config.padded_vocab)]); }
        let rows=layout.context_rows.max(layout.sequences*c.block);
        let plain=DraftProjections::load(programs,&shapes,rows)?;
        let f32_shapes=if local.rank==local.lead { vec![(config.recurrent_input_width()?,3*c.markov_rank),
            (c.markov_rank,config.padded_vocab)] } else { vec![] };
        let f32=DraftProjections::load_with_output(programs,&f32_shapes,layout.sequences,ProjectionOutput::F32)?;
        let mut compressed=BTreeMap::new();
        let mut required:Option<ProjectionLayout>=None;
        for (name,core) in &weights.layout.core {
            let side=match core.side {cuteafd_loader::formats::dense_trellis::TrellisSide::Output=>1,
                cuteafd_loader::formats::dense_trellis::TrellisSide::Input=>2};
            let book=core.codebook.marker();
            let projection=Projection::load_geometry_bits(programs,core.shape[1],core.shape[0],side,
                core.bits,book,rows,TrellisDType::Bf16)?;
            let need=ProjectionLayout::new(&projection.program,rows)?;
            if let Some(required)=&mut required {required.merge(&need)?;} else {required=Some(need);}
            compressed.insert(name.clone(),projection);
        }
        let trellis_add = weights.layout.core.values().any(|core|
            core.side == cuteafd_loader::formats::dense_trellis::TrellisSide::Input)
            .then(|| device.library.f32_add()).transpose()?;
        let compressed_scratch=required.map(|layout|layout.allocate_packed(device,Tag::drafter_workspace("shared/recurrent-projection"))).transpose()?;
        let fp8 = if weights.layout.fp8.is_empty() { None } else {
            let shapes = weights.layout.fp8.values().map(|p| (p.shape[1], p.shape[0])).collect::<Vec<_>>();
            let fp8 = cuteafd_ffi::native_attention::Fp8Projections::load(programs, &shapes, rows, ProjectionOutput::Bf16)?;
            let bytes = shapes.iter().try_fold(0, |peak, &(k, n)| fp8.scratch_bytes(k,n).map(|size| size.max(peak)))?;
            ensure!(layout.buffers.iter().any(|(name, admitted)| name == "projection.fp8" && *admitted == bytes),
                "recurrent FP8 scratch differs from the admitted shape");
            Some((fp8, Allocation::new(device, bytes, Tag::drafter_workspace("shared/recurrent-fp8"))?))
        };
        let head=if local.rank==local.lead {Some(HeadPrograms{
            fold:Primitive::load(programs,Op::Fold { hidden: c.hidden })?,gate:Primitive::load(programs,Op::Gate)?,
            finish:Primitive::load(programs,Op::Finish)?,
            bias_raw:Primitive::load(programs,Op::Bias{width:768,bf16:false})?,
            bias_correction:Primitive::load(programs,Op::Bias{width:201024,bf16:true})?,
        })}else{None};
        Ok(Self {plain,f32,compressed,compressed_scratch,trellis_add,fp8,head,
            mix:Primitive::load(programs,Op::Mix { hidden: c.hidden, taps: config.taps.len() })?,
            init:Primitive::load(programs,Op::Mask { hidden: c.hidden })?,
            residual_norm:Primitive::load(programs,Op::ResidualNorm { hidden: c.hidden })?,
            rotary:Primitive::load(programs,Op::QkRope{query_heads:local.heads,kv_heads:local.kv_heads})?,
            context_rotary:Primitive::load(programs,Op::QkRope{query_heads:0,kv_heads:local.kv_heads})?,
            silu:Primitive::load(programs,Op::Silu{intermediate:local.intermediate})?,
            store:match layout.kv_cache {
                GqaPlaneKvLayout::I8 => ContextStore::NativeI8,
                format => ContextStore::Export(Primitive::load(programs, Op::Store {
                    kv_heads: local.kv_heads, fp8: format == GqaPlaneKvLayout::Fp8,
                })?),
            }})
    }

    pub fn project(&self,name:&str,weights:&ProjectionWeight<'_>,input:Buffer,output:Buffer,
        rows:usize,shape:Shape,stream:*mut c_void)->Result<()> {
        let (k,n)=shape;
        match weights {
            ProjectionWeight::Bf16(weight)=> {
                ensure!(input.bytes>=rows*k*2 && weight.buffer.bytes==n*k*2,"recurrent BF16 projection operands differ");
                // SAFETY: input and weight extents checked; caller retains disjoint
                // admitted destination and stream, and producer checks its extent.
                unsafe {self.plain.launch_checked(input.ptr,weight.buffer.ptr,output,rows,k,n,stream)?;}
            }
            ProjectionWeight::Fp8 { values, scales } => {
                let (fp8, scratch) = self.fp8.as_ref().context("recurrent FP8 projection not admitted")?;
                ensure!(input.bytes >= rows*k*2 && values.buffer.bytes == n*k, "recurrent FP8 operand extent");
                // SAFETY: the rank retains the packed weights and serializes reuse of its scratch on this stream.
                unsafe { fp8.launch(input.ptr, values.buffer.ptr, scales.buffer.ptr, output, scratch.buffer, rows, k, n, stream)?; }
            }
            ProjectionWeight::Trellis(weight)=> {
                let (projection, scratch) = self.trellis_parts(name)?;
                projection.local(rows,input,weight,scratch,output,stream)?;
            }
        }
        Ok(())
    }

    pub(super) fn project_row_parallel(&self, name: &str, weights: &ProjectionWeight<'_>,
        input: Buffer, output: Buffer, rows: usize, shape: Shape, stream: *mut c_void) -> Result<()> {
        match weights {
            ProjectionWeight::Trellis(w) if w.side == cuteafd_loader::formats::dense_trellis::TrellisSide::Input => {
                let (projection, scratch) = self.trellis_parts(name)?;
                projection.core_into(rows, input, w, scratch, output, stream)
            }
            _ => self.project(name, weights, input, output, rows, shape, stream),
        }
    }

    pub(super) fn trellis_parts(&self, name: &str) -> Result<(&Projection<'a>, &ProjectionScratch<'a>)> {
        let projection = self.compressed.get(name).or_else(|| self.compressed.get(&format!("mtp.{name}")))
            .context("recurrent compact projection not bound")?;
        let scratch = self.compressed_scratch.as_ref().context("recurrent compact scratch not admitted")?;
        Ok((projection, scratch))
    }

    /// Concatenated parts preserve independent compressed rotations/calibrations.
    pub(super) fn parts(&self,names:&[String],weights:&[ProjectionWeight<'_>],input:Buffer,output:Buffer,
        rows:usize,k:usize,widths:&[usize],library:&cuteafd_ffi::NativeLibrary,
        scratch:Buffer,stream:*mut c_void)->Result<()> {
        ensure!(weights.len()==widths.len() && names.len()==widths.len(),"recurrent grouped operand inventory differs");
        let pitch=widths.iter().sum::<usize>()*2;
        let mut offset=0;
        for ((name,weight),&width) in names.iter().zip(weights).zip(widths) {
            self.project(name,weight,input,scratch,rows,(k,width),stream)?;
            let destination=Buffer{ptr:output.ptr.wrapping_byte_add(offset),bytes:output.bytes-offset,..output};
            // SAFETY: projection scratch and packed destination are disjoint,
            // exact row pitches and widths cover their admitted spans.
            unsafe{library.copy_d2d_2d_async(destination,pitch,scratch,width*2,width*2,rows,stream)?;}
            offset+=width*2;
        }
        Ok(())
    }
}

/// Host-written metadata planes: reserved for ordered upload at allocation.
pub(super) const UPLOADED: [&str; 6] =
    cuteafd_loader::formats::block_dspark::recurrent::runtime::ORDERED_UPLOAD_PLANES;

pub(crate) struct Rank<'a> {
    pub weights:Weights<'a>,
    pub stream:Rc<Stream<'a>>,
    pub config:RecurrentBlockConfig,
    pub layout:RecurrentRuntimeLayout,
    pub programs:ProgramsForRank<'a>,
    pub buffers:BTreeMap<String,Allocation<'a>>,
}
impl<'a> Rank<'a> {
    pub fn buffer(&self,name:&str)->Result<Buffer> {
        self.buffers.get(name).map(|owner|owner.buffer).with_context(||format!("recurrent draft lacks {name}"))
    }
    pub fn allocate(weights:Weights<'a>,stream:Rc<Stream<'a>>,config:RecurrentBlockConfig,
        layout:RecurrentRuntimeLayout,programs:ProgramsForRank<'a>)->Result<Self> {
        let device=stream.device;
        let mut names = std::collections::BTreeSet::new();
        ensure!(layout.buffers.iter().all(|(name, _)| names.insert(name.as_str())),
            "recurrent runtime layout has duplicate buffers");
        let buffers=layout.buffers.iter().filter(|(name, _)| !matches!(name.as_str(), "projection.trellis" | "projection.fp8")).map(|(name,bytes)| {
            let tag=if name.starts_with("cache."){Tag::drafter_kv("shared/recurrent-cache")}
                else{Tag::drafter_workspace("shared/recurrent-workspace")};
            Ok((name.clone(),Allocation::new(device,*bytes,tag)?))
        }).collect::<Result<BTreeMap<_,_>>>()?;
        // #2544: every host-written metadata plane gets its ordered-upload
        // staging and fence here, before readiness; the step refuses instead.
        for name in UPLOADED.iter().filter(|name| buffers.contains_key(**name)) {
            // SAFETY: a live admitted plane on this rank's device and stream.
            device.run(|| unsafe { device.library.reserve_h2d_ordered(buffers[*name].buffer, stream.raw) })?;
        }
        Ok(Self{weights,stream,config,layout,programs,buffers})
    }
    /// Actual completion-held pinned metadata and immutable startup upload
    /// buffers; Mini admits all these before binding (no allocation here).
    pub(crate) fn mini_upload_receipts(&self) -> Result<Vec<(String, cuteafd_ffi::CuteafdHostBuffer)>> {
        let mut buffers = UPLOADED.iter().filter_map(|name|
            self.buffers.get(*name).map(|owner| ((*name).to_owned(), owner.buffer))).collect::<Vec<_>>();
        buffers.push(("derived.fuse_alpha".into(), self.weights.derived("derived.fuse_alpha")?.buffer));
        buffers.push(("rotary.frequencies".into(), self.buffer("rotary.frequencies")?));
        buffers.into_iter().map(|(name, dst)| {
            let actual = self.stream.device.library.ordered_h2d_staging_buffer(dst, self.stream.raw)?
                .with_context(|| format!("Mini recurrent upload {name} missing"))?;
            Ok((format!("rank.{name}"), actual))
        }).collect()
    }

    /// A host upload into one of this rank's reserved metadata planes.
    ///
    /// # Safety
    /// As [`cuteafd_ffi::NativeLibrary::copy_h2d_reserved`] on this rank's stream.
    pub(super) unsafe fn upload(&self,name:&str,bytes:&[u8])->Result<()> {
        ensure!(UPLOADED.contains(&name),"recurrent plane {name} is not a reserved upload destination");
        // SAFETY: forwarded; the destination was reserved on this stream at allocation.
        unsafe{self.stream.device.library.copy_h2d_reserved(self.buffer(name)?,bytes,self.stream.raw)}
    }
    pub fn norm_first(&self,rows:usize)->Result<()> {
        // SAFETY: rank-local fixed-hidden BF16 planes and gamma are retained
        // through every launch; norm uses the existing single-round native path.
        unsafe{self.stream.device.library.cuda_ds4_rmsnorm_bf16_rne_async(self.buffer("step.residual")?,
            self.weights.tensors.layers[0].input_norm.buffer,self.buffer("step.normalized")?,i32::try_from(rows)?,
            i32::try_from(self.config.transformer.hidden)?,self.config.transformer.rms_norm_eps as f32,self.stream.raw)}
    }
    pub(super) fn row_partial(&self, weight: &ProjectionWeight<'_>) -> Result<Buffer> {
        let name = if matches!(weight, ProjectionWeight::Trellis(w)
            if w.side == cuteafd_loader::formats::dense_trellis::TrellisSide::Input) {
            "step.partial_f32"
        } else { "step.partial" };
        self.buffer(name)
    }

    pub fn attention_partial(&self,index:usize,sequences:usize,max_keys:usize)->Result<()> {
        let c=&self.config.transformer; let rank=self.layout.rank;
        let layer=&self.weights.tensors.layers[index];
        let rows=sequences*c.block; let q=rank.heads*c.head_dim; let kv=rank.kv_heads*c.head_dim;
        let a=format!("layers.{index}.self_attn");
        let names=["q_proj","k_proj","v_proj"].map(|p|format!("{a}.{p}.weight"));
        self.programs.parts(&names,&layer.qkv,self.buffer("step.normalized")?,self.buffer("step.qkv")?,
            rows,c.hidden,&[q,kv,kv],self.stream.device.library,self.buffer("projection.bf16")?,self.stream.raw)?;
        let eps=c.rms_norm_eps as f32;
        // SAFETY: typed primitive checks dense spans and disjoint outputs; all
        // rank-local planes survive the retained stream and external TP meet.
        unsafe{self.programs.rotary.launch(&[self.buffer("step.qkv")?,layer.q_norm.buffer,layer.k_norm.buffer,
            self.buffer("step.positions")?,self.buffer("rotary.frequencies")?,self.buffer("step.query")?,
            self.buffer("step.key")?,self.buffer("step.value")?],rows,eps,0,self.stream.raw)?;}
        self.attend(index,sequences,max_keys)?;
        self.programs.project_row_parallel(&format!("{a}.o_proj.weight"),&layer.output[0],self.buffer("step.attention")?,
            self.row_partial(&layer.output[0])?,rows,(q,c.hidden),self.stream.raw)
    }
    fn attend(&self,index:usize,sequences:usize,max_keys:usize)->Result<()> {
        let c=&self.config.transformer;let rank=self.layout.rank;let lib=self.stream.device.library;
        let tables=self.buffer("step.tables")?;
        let lengths=Buffer{ptr:tables.ptr.wrapping_byte_add(sequences*4),bytes:sequences*4,..tables};
        let ends=Buffer{ptr:tables.ptr.wrapping_byte_add(sequences*8),bytes:sequences*4,..tables};
        let key=self.buffer(&format!("cache.layer.{index}.k"))?;
        let value=self.buffer(&format!("cache.layer.{index}.v"))?;
        ensure!(matches!(self.config.context[index],cuteafd_loader::formats::block_dspark::recurrent::ContextPolicy::Full)
            || max_keys<=self.config.transformer.window+self.config.transformer.block,
            "local recurrent attention requires clamped committed lengths");
        // SAFETY: caller sets slot/length/end metadata for exact committed
        // context and retains every visible page/ring record through attention.
        // Recurrent local masks are block-anchored: committed context is already
        // clamped above, and every query sees the entire block (not a row window).
        unsafe{match self.config.context[index] {
            cuteafd_loader::formats::block_dspark::recurrent::ContextPolicy::BlockAnchoredWindow(window)=>
                lib.block_dspark_attention(self.buffer("step.query")?.ptr,self.buffer("step.key")?.ptr,
                    self.buffer("step.value")?.ptr,key.ptr,value.ptr,tables.ptr,lengths.ptr,ends.ptr,
                    self.buffer("step.attention")?.ptr,self.buffer("step.attention_workspace")?.ptr,
                    sequences,c.block,rank.heads,rank.kv_heads,window,max_keys.min(window+c.block),0,false,
                    c.head_dim,1./(c.head_dim as f32).sqrt(),self.layout.kv_cache,self.stream.raw),
            cuteafd_loader::formats::block_dspark::recurrent::ContextPolicy::Full=>
                lib.block_dspark_attention_paged(self.buffer("step.query")?.ptr,self.buffer("step.key")?.ptr,
                    self.buffer("step.value")?.ptr,key.ptr,value.ptr,tables.ptr,lengths.ptr,ends.ptr,
                    self.buffer("cache.tables")?.ptr,self.buffer("step.attention")?.ptr,
                    self.buffer("step.attention_workspace")?.ptr,sequences,c.block,rank.heads,rank.kv_heads,
                    self.layout.cache.pages*64,max_keys,0,false,c.head_dim,
                    self.layout.cache.page_table_bytes as usize/self.layout.slots/4,
                    1./(c.head_dim as f32).sqrt(),self.layout.kv_cache,self.stream.raw),
        }}
    }
    pub fn ffn_partial(&self,index:usize,sequences:usize,reduced:Buffer)->Result<()> {
        let c=&self.config.transformer;let rows=sequences*c.block;let layer=&self.weights.tensors.layers[index];
        let eps=c.rms_norm_eps as f32;
        // SAFETY: residual is read from previous stage and new disjoint residual
        // plus normalized output are retained through all subsequent projections.
        unsafe{self.programs.residual_norm.launch(&[self.buffer("step.residual")?,reduced,layer.post_norm.buffer,
            self.buffer("step.residual_next")?,self.buffer("step.normalized")?],rows,eps,0,self.stream.raw)?;
            self.stream.device.library.copy_d2d_async(self.buffer("step.residual")?,self.buffer("step.residual_next")?,
                rows*c.hidden*2,self.stream.raw)?;}
        let names=["gate_proj","up_proj"].map(|p|format!("layers.{index}.mlp.{p}.weight"));
        let i=self.layout.rank.intermediate;
        self.programs.parts(&names,&layer.gate_up,self.buffer("step.normalized")?,self.buffer("step.gate_up")?,
            rows,c.hidden,&[i,i],self.stream.device.library,self.buffer("projection.bf16")?,self.stream.raw)?;
        // SAFETY: packed gate/up and activation planes are admitted and disjoint.
        unsafe{self.programs.silu.launch(&[self.buffer("step.gate_up")?,self.buffer("step.activated")?],rows,eps,0,self.stream.raw)?;}
        self.programs.project_row_parallel(&format!("layers.{index}.mlp.down_proj.weight"),&layer.down[0],self.buffer("step.activated")?,
            self.row_partial(&layer.down[0])?,rows,(i,c.hidden),self.stream.raw)
    }
    pub fn finish_layer(&self,index:usize,sequences:usize,reduced:Buffer)->Result<()> {
        let rows=sequences*self.config.transformer.block;
        let gamma=self.weights.tensors.layers.get(index+1).map_or(self.weights.tensors.norm.buffer,|layer|layer.input_norm.buffer);
        // SAFETY: typed primitive and retained rank planes satisfy same disjoint
        // residual contract as ffn_partial, using next layer or final norm gamma.
        unsafe{self.programs.residual_norm.launch(&[self.buffer("step.residual")?,reduced,gamma,
            self.buffer("step.residual_next")?,self.buffer("step.normalized")?],rows,
            self.config.transformer.rms_norm_eps as f32,0,self.stream.raw)?;
            self.stream.device.library.copy_d2d_async(self.buffer("step.residual")?,self.buffer("step.residual_next")?,
                rows*self.config.transformer.hidden*2,self.stream.raw)}
    }
}

impl Drop for Rank<'_> {
    fn drop(&mut self) {
        self.stream.drain_or_abort("recurrent rank retirement before weights/workspaces");
    }
}

#[cfg(test)]
mod reservation_tests {
    /// #2544: every recurrent-drafter host upload goes through the rank's
    /// reserved planes; none can create ordered staging inside a draft step.
    #[test]
    fn every_drafter_upload_targets_a_plane_reserved_at_allocation() {
        let sources = [include_str!("recurrent.rs"), include_str!("recurrent_step.rs"),
            include_str!("recurrent_context.rs"), include_str!("recurrent_forward.rs")];
        for source in sources {
            let body = source.split("#[cfg(test)]").next().unwrap();
            assert!(!body.contains("copy_h2d_ordered("), "recurrent drafter bypasses its reserved uploads");
            for (at, _) in body.match_indices(".upload(\"") {
                let name = body[at + 9..].split('"').next().unwrap();
                assert!(super::UPLOADED.contains(&name), "unreserved recurrent upload {name}");
            }
        }
        let allocate = include_str!("recurrent_forward.rs").split("pub fn allocate(").nth(1).unwrap()
            .split("pub(super) unsafe fn upload(").next().unwrap();
        assert!(allocate.contains("reserve_h2d_ordered(buffers[*name].buffer, stream.raw)"));
        let upload = include_str!("recurrent_forward.rs").split("pub(super) unsafe fn upload(").nth(1).unwrap()
            .split("\n    }\n").next().unwrap();
        assert!(upload.contains("copy_h2d_reserved("));
    }
}
