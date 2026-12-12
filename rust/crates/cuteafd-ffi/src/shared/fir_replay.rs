//! Short-convolution producer with exact F32 input persistence for shared
//! accepted-prefix history commits; the existing non-replay programs are intact.
use crate::{programs::{Program,Programs,Scalar},CuteafdDeviceBuffer as Buffer};
use anyhow::{ensure,Context,Result};
use std::ffi::c_void;

pub struct Convolution<'a>{program:Program<'a>,live:Option<Program<'a>>,width:usize,heads:usize,dynamic:bool,max_rows:usize}
const POINTERS:[&str;8]=["x","weight","dynamic","history","first","slots","out","replay"];
impl<'a> Convolution<'a>{
    pub fn load(programs:&'a Programs<'a>,width:usize,dynamic:bool)->Result<Self>{
        Self::load_rows(programs,width,dynamic,64)
    }
    pub fn load_rows(programs:&'a Programs<'a>,width:usize,dynamic:bool,max_rows:usize)->Result<Self>{
        ensure!(matches!((width,dynamic),(4608,false)|(2304,false)|(1024,false)|(1024,true)|(512,false)|(512,true))
            && matches!(max_rows,64|128),"Inkling replay convolution geometry");
        let heads=if dynamic{width/128}else{1};
        let suffix=if max_rows==64{""}else{"_m128"};
        let name=format!("inkling2_conv_{}_h{width}_f32_replay{suffix}",if dynamic{"dynamic"}else{"static"});
        let program=programs.program(&name,&POINTERS)?;
        let spec=program.spec();let g=&spec.geometry;
        ensure!(spec.capacity_rows as usize==max_rows && spec.scalar_kinds==b"illl" && spec.scratch.is_empty()
            && g["width"]==width && g["taps"]==4 && g["heads"]==heads && g["dynamic"]==dynamic
            && g["max_rows"]==max_rows && g["history"]=="newest_first","FIR replay convolution manifest differs");
        Ok(Self{program,live:None,width,heads,dynamic,max_rows})
    }
    /// The zero-waste `*_live` twin a bucketed verify graph launches.
    pub fn live_name(&self)->String{crate::live_program_name(&self.program.spec().name)}
    pub fn has_live(&self)->bool{self.live.is_some()}
    /// Load and validate the `{exact}_live` twin: the exact ABI plus a trailing `live_rows_ptr`.
    pub fn bind_live(&mut self,programs:&'a Programs<'a>)->Result<()>{
        if self.live.is_some(){return Ok(());}
        let name=self.live_name();
        let spec=programs.spec_optional(&name)?.with_context(||format!("bucketed decode requires missing FIR replay {name}"))?;
        crate::validate_live_twin(self.program.spec(),spec,&[])?;
        let mut pointers=POINTERS.to_vec();pointers.push(crate::LIVE_ROWS_POINTER);
        self.live=Some(programs.program(&name,&pointers)?);Ok(())
    }
    /// # Safety
    /// Segment starts and slots were validated against the live request bank;
    /// history/replay pointers already select this layer/field. Mutable spans
    /// are disjoint and all inputs/owners survive the retained stream.
    pub unsafe fn launch(&self,buffers:[Buffer;8],rows:usize,slots:usize,
        history_slot_stride:usize,history_lag_stride:usize,replay_row_stride:usize,
        stream:*mut c_void)->Result<()> {
        // SAFETY: forwarded caller contract; no live header.
        unsafe{self.launch_with(&self.program,buffers,rows,slots,history_slot_stride,history_lag_stride,
            replay_row_stride,None,stream)}
    }
    /// Zero-waste [`Self::launch`] in a bucketed verify graph: `rows` is the bucket and
    /// `*live_rows_ptr` bounds the rows convolved, persisted and committed (the last live
    /// row ends the last sequence). Requires [`Self::bind_live`]; never falls back.
    ///
    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` is a live aligned device `u32` kept through every replay.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(&self,buffers:[Buffer;8],rows:usize,slots:usize,
        history_slot_stride:usize,history_lag_stride:usize,replay_row_stride:usize,
        live_rows_ptr:*const u32,stream:*mut c_void)->Result<()> {
        let program=self.live.as_ref().with_context(||format!("bucketed decode requires unbound FIR replay {}",self.live_name()))?;
        ensure!(!live_rows_ptr.is_null() && (live_rows_ptr as usize).is_multiple_of(4),"FIR replay live_rows_ptr null or unaligned");
        // SAFETY: forwarded caller contract plus the live header lifetime.
        unsafe{self.launch_with(program,buffers,rows,slots,history_slot_stride,history_lag_stride,
            replay_row_stride,Some(live_rows_ptr),stream)}
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_with(&self,program:&Program<'a>,buffers:[Buffer;8],rows:usize,slots:usize,
        history_slot_stride:usize,history_lag_stride:usize,replay_row_stride:usize,
        live:Option<*const u32>,stream:*mut c_void)->Result<()> {
        ensure!((1..=self.max_rows).contains(&rows) && slots>0 && history_lag_stride>=self.width
            && history_slot_stride>=3*history_lag_stride && replay_row_stride>=self.width,
            "FIR replay convolution capacity/pitches differ");
        let history=((slots-1).checked_mul(history_slot_stride)
            .and_then(|n|n.checked_add(2*history_lag_stride+self.width))
            .and_then(|n|n.checked_mul(4))).context("FIR history view overflow")?;
        let replay=(rows-1).checked_mul(replay_row_stride).and_then(|n|n.checked_add(self.width))
            .and_then(|n|n.checked_mul(4)).context("FIR replay view overflow")?;
        let extents=[rows*self.width*4,self.width*4*2,
            if self.dynamic{rows*self.heads*4*4}else{1},history,rows*4,rows*8,rows*self.width*4,replay];
        let device=buffers[0].device_id;
        for (&buffer,&bytes) in buffers.iter().zip(&extents){
            ensure!(buffer.device_id==device && !buffer.ptr.is_null() && buffer.bytes>=bytes
                && (buffer.ptr as usize).checked_add(bytes).is_some(),"FIR replay operand extent/device");
        }
        for output in [3usize,6,7]{
            for input in 0..buffers.len(){
                if input==output || (input==2 && !self.dynamic){continue;}
                let a=buffers[output].ptr as usize;let b=buffers[input].ptr as usize;
                ensure!(a+extents[output]<=b || b+extents[input]<=a,"FIR replay mutable operand aliases another span");
            }
        }
        let scalars=[Scalar::I32(i32::try_from(rows)?),Scalar::I64(i64::try_from(history_slot_stride)?),
            Scalar::I64(i64::try_from(history_lag_stride)?),Scalar::I64(i64::try_from(replay_row_stride)?)];
        // SAFETY: extents and disjoint writable spans checked; caller validates
        // request-local metadata and retains the owning stream/storage.
        let mut pointers=buffers.map(|b|b.ptr).to_vec();
        if let Some(live)=live{pointers.push(live.cast_mut().cast());}
        unsafe{program.launch(&pointers,&scalars,stream)}
    }
}
