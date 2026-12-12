//! Wide prefill companion for contiguous strided FIR banks, no replay sink.
use crate::{programs::{Program,Programs,Scalar},CuteafdDeviceBuffer as Buffer};
use anyhow::{ensure,Context,Result};
use std::ffi::c_void;
pub struct Convolution<'a>{program:Program<'a>,live:Option<Program<'a>>,width:usize,heads:usize,dynamic:bool}
const POINTERS:[&str;7]=["x","weight","dynamic","history","first","slots","out"];
impl<'a> Convolution<'a>{
 pub fn load(programs:&'a Programs<'a>,width:usize,dynamic:bool)->Result<Self>{
  ensure!(matches!((width,dynamic),(4608,false)|(2304,false)|(1024,false)|(1024,true)|(512,false)|(512,true)),"Inkling strided convolution geometry");
  let heads=if dynamic{width/128}else{1};let name=format!("inkling2_conv_{}_h{width}_f32_strided",if dynamic{"dynamic"}else{"static"});
  let program=programs.program(&name,&POINTERS)?;
  let spec=program.spec();let g=&spec.geometry;
  ensure!(spec.capacity_rows==4096 && spec.scalar_kinds==b"ill" && spec.scratch.is_empty()
   && g["width"]==width && g["taps"]==4 && g["heads"]==heads && g["dynamic"]==dynamic
   && g["history"]=="newest_first","strided FIR manifest differs");
  Ok(Self{program,live:None,width,heads,dynamic})
 }
 /// The zero-waste `*_live` twin a bucketed decode graph launches.
 pub fn live_name(&self)->String{crate::live_program_name(&self.program.spec().name)}
 pub fn has_live(&self)->bool{self.live.is_some()}
 /// Load and validate the `{exact}_live` twin: the exact ABI plus a trailing `live_rows_ptr`.
 pub fn bind_live(&mut self,programs:&'a Programs<'a>)->Result<()>{
  if self.live.is_some(){return Ok(());}
  let name=self.live_name();
  let spec=programs.spec_optional(&name)?.with_context(||format!("bucketed decode requires missing strided FIR {name}"))?;
  crate::validate_live_twin(self.program.spec(),spec,&[])?;
  let mut pointers=POINTERS.to_vec();pointers.push(crate::LIVE_ROWS_POINTER);
  self.live=Some(programs.program(&name,&pointers)?);Ok(())
 }
 /// # Safety
 /// Host checked segment starts and slots before upload. All operands survive
 /// stream completion; history pointer is pre-offset to the layer/field.
 pub unsafe fn launch(&self,b:[Buffer;7],rows:usize,slots:usize,slot_stride:usize,lag_stride:usize,stream:*mut c_void)->Result<()> {
  // SAFETY: forwarded caller contract; no live header.
  unsafe{self.launch_with(&self.program,b,rows,slots,slot_stride,lag_stride,None,stream)}
 }
 /// Zero-waste [`Self::launch`] in a bucketed decode graph: `rows` is the bucket and
 /// `*live_rows_ptr` bounds the rows convolved; the history commit ends the last
 /// sequence at its last live row. Requires [`Self::bind_live`]; never falls back.
 ///
 /// # Safety
 /// As [`Self::launch`], plus `live_rows_ptr` is a live aligned device `u32` kept through every replay.
 #[allow(clippy::too_many_arguments)]
 pub unsafe fn launch_live(&self,b:[Buffer;7],rows:usize,slots:usize,slot_stride:usize,lag_stride:usize,
  live_rows_ptr:*const u32,stream:*mut c_void)->Result<()> {
  let program=self.live.as_ref().with_context(||format!("bucketed decode requires unbound strided FIR {}",self.live_name()))?;
  ensure!(!live_rows_ptr.is_null() && (live_rows_ptr as usize).is_multiple_of(4),"strided FIR live_rows_ptr null or unaligned");
  // SAFETY: forwarded caller contract plus the live header lifetime.
  unsafe{self.launch_with(program,b,rows,slots,slot_stride,lag_stride,Some(live_rows_ptr),stream)}
 }
 #[allow(clippy::too_many_arguments)]
 unsafe fn launch_with(&self,program:&Program<'a>,b:[Buffer;7],rows:usize,slots:usize,slot_stride:usize,lag_stride:usize,
  live:Option<*const u32>,stream:*mut c_void)->Result<()> {
  ensure!((1..=4096).contains(&rows) && slots>0 && lag_stride>=self.width && slot_stride>=3*lag_stride,"strided FIR capacity/pitches");
  let history=(slots-1).checked_mul(slot_stride).and_then(|n|n.checked_add(2*lag_stride+self.width))
   .and_then(|n|n.checked_mul(4)).context("strided FIR history extent overflow")?;
  let bytes=[rows*self.width*4,self.width*8,if self.dynamic{rows*self.heads*16}else{1},history,rows*4,rows*8,rows*self.width*4];
  for (buffer,bytes) in b.iter().zip(bytes){ensure!(!buffer.ptr.is_null() && buffer.device_id==b[0].device_id
   && buffer.bytes>=bytes && (buffer.ptr as usize).checked_add(bytes).is_some(),"strided FIR operand extent");}
  for output in [3usize,6]{for input in 0..b.len(){if output==input || (input==2 && !self.dynamic){continue;}
   let a=b[output].ptr as usize;let c=b[input].ptr as usize;ensure!(a+bytes[output]<=c || c+bytes[input]<=a,"strided FIR output aliases operand");}}
  let scalars=[Scalar::I32(i32::try_from(rows)?),Scalar::I64(i64::try_from(slot_stride)?),Scalar::I64(i64::try_from(lag_stride)?)];
  // SAFETY: typed extents/disjoint mutable regions checked, caller retains
  // validated metadata and all buffers on this ordered stream.
  let mut pointers=b.map(|buffer|buffer.ptr).to_vec();
  if let Some(live)=live{pointers.push(live.cast_mut().cast());}
  unsafe{program.launch(&pointers,&scalars,stream)}
 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// #650: the exact launch dispatches the exact program; the bucketed launch refuses
    /// until its twin is bound (never falling back), then dispatches the `*_live` twin.
    #[test]
    fn live_launch_binds_the_twin_and_never_falls_back() -> Result<()> {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let entry = |name: &str, live: bool| {
            let mut pointers = POINTERS.iter().map(|p| json!({"name": p})).collect::<Vec<_>>();
            let mut geometry = json!({"width": 1024, "taps": 4, "heads": 1, "dynamic": false, "history": "newest_first"});
            if live { pointers.push(json!({"name": crate::LIVE_ROWS_POINTER})); geometry["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 4096, "scratch_bytes_at_capacity": {}, "geometry": geometry,
                "pointers": pointers, "scalars": [{"name": "rows", "type": "int32"},
                    {"name": "slot_stride", "type": "int64"}, {"name": "lag_stride", "type": "int64"}]})
        };
        let exact = "inkling2_conv_static_h1024_f32_strided";
        let entries = [entry(exact, false), entry(&crate::live_program_name(exact), true)];
        fixture.register_programs(&library, &entries)?;
        let path = fixture.directory().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&json!({"programs": entries}))?)?;
        let programs = library.programs()?.with_manifest(&path)?;
        let mut fir = Convolution::load(&programs, 1024, false)?;
        assert!(!fir.has_live() && fir.live_name() == "inkling2_conv_static_h1024_f32_strided_live");
        let (rows, width) = (4usize, 1024usize);
        let mut buffers = Vec::new();
        for bytes in [rows*width*4, width*8, 16, (2*width + width)*4, rows*4, rows*8, rows*width*4, 16] {
            buffers.push(library.alloc_device_buffer(bytes, crate::memory_ledger::Tag::workspace("fixture/fir"))?);
        }
        let views = buffers.iter().map(|b| Buffer { flags: 0, ..*b }).collect::<Vec<_>>();
        let ready = 0x6669_7231u32;
        library.copy_h2d(buffers[0], &ready.to_le_bytes())?;
        fixture.register_reply(&library, 0, ready, b'F')?;
        fixture.register_reply(&library, 1, ready, b'f')?;
        let operands: [Buffer; 7] = views[..7].try_into()?;
        let live = views[7].ptr.cast_const().cast::<u32>();
        let stream = library.cuda_stream_create()?;
        // SAFETY: fixture host-backed buffers outlive the synchronous CPU stub.
        unsafe {
            fir.launch(operands, rows, 1, 3*width, width, stream)?;
            let error = fir.launch_live(operands, rows, 1, 3*width, width, live, stream).unwrap_err();
            assert!(error.to_string().contains("unbound strided FIR"), "{error}");
            fir.bind_live(&programs)?;
            assert!(fir.launch_live(operands, rows, 1, 3*width, width, std::ptr::null(), stream).is_err());
            fir.launch_live(operands, rows, 1, 3*width, width, live, stream)?;
            fir.launch(operands, rows, 1, 3*width, width, stream)?;
            library.cuda_stream_destroy(stream)?;
        }
        let events = fixture.events()?;
        assert_eq!(events.chars().filter(|c| "Ff".contains(*c)).collect::<String>(), "FfF", "{events}");
        for buffer in &mut buffers { library.free_device_buffer(buffer)?; }
        Ok(())
    }
}
