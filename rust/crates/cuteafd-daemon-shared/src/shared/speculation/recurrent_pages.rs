//! Same page-attachment lifecycle exposed by the shared vanilla block drafter.
use super::recurrent::Drafter;
use anyhow::{ensure,Result};
use cuteafd_engine::prefix::{DraftPageAttachment,DraftPageId};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::formats::block_dspark::recurrent::ContextPolicy;

impl Drafter<'_>{
    pub fn golden_owners(&self) -> Vec<crate::shared::golden_kv::Owner> {
        std::iter::once(&self.lead).chain(self.split.iter().map(|split| &**split.peer)).flat_map(|body| {
            let rank = body.layout.rank;
            let split = if rank.ranks == 1 { "whole" } else { "heads" };
            let record = cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::Recurrent,
                cuteafd_core::KvRecords::gqa_planes(body.layout.kv_cache, rank.kv_heads, body.config.transformer.head_dim));
            body.config.context.iter().enumerate().map(move |(layer, policy)| {
                let bank = if matches!(policy, ContextPolicy::Full) { "paged" } else { "window" };
                crate::shared::golden_kv::owner(rank.rank, bank, layer, split, record)
            })
        }).collect()
    }

    /// The K and V planes (pages and window marks) and last features a prefix snapshot retains.
    pub fn draft_records(&self)->cuteafd_core::DraftRecords {
        cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::Recurrent,
            cuteafd_core::KvRecords::gqa_planes(self.lead.layout.kv_cache,self.lead.config.transformer.kv_heads,
                self.lead.config.transformer.head_dim))
    }
    pub fn page_bytes(&self)->usize {
        self.lead.layout.cache.page_bytes()+self.split.as_ref().map_or(0,|split|split.peer.layout.cache.page_bytes())
    }
    pub fn quarantine_pages(&self,slot:usize) {self.context.state.borrow_mut().quarantine(slot);}
    pub fn reservation(&self,slot:usize)->Option<cuteafd_engine::reserve::DraftDemand> {
        let state=self.context.state.borrow();
        state.pool.reservation(state.binding(slot).ok()?,self.lead.config.transformer.block).ok()
    }
    pub fn reservable(&self)->usize {self.context.state.borrow().pool.reservable()}
    pub fn lifetime_rows(&self)->usize {
        self.context.state.borrow().pool.lifetime_rows(self.lead.config.transformer.block)
    }
    pub fn admission(&self,origin:usize)->cuteafd_engine::reserve::DraftDemand {
        cuteafd_engine::reserve::DraftDemand {origin,
            headroom:self.lead.config.transformer.block.div_ceil(cuteafd_engine::prefix::DRAFT_PAGE_ROWS)+1,held:0}
    }
    fn copies(&self,copies:Vec<cuteafd_engine::prefix::TailCopy>)->Result<()> {
        for copy in copies {
            self.lead.full_tail_copy(copy)?;
            if let Some(split)=&self.split{split.peer.stream.device.run(||split.peer.full_tail_copy(copy))?;}
        }
        Ok(())
    }
    pub fn admit_pages(&self,slot:usize,end:usize)->Result<()>{
        let mut state=self.context.state.borrow_mut();let binding=state.binding(slot)?;
        Ok(state.pool.admit(binding,end,self.lead.config.transformer.block)?)
    }
    pub fn capture_pages(&self,slot:usize,frontier:usize)->Result<DraftPageAttachment>{
        let (attachment,copies)={
            let mut state=self.context.state.borrow_mut();let binding=state.binding(slot)?;
            ensure!(state.pool.frontier(binding)?.1==frontier,"draft capture frontier differs from target");
            let (snapshot,copies)=state.pool.capture(binding)?;
            (state.pool.attachment(snapshot)?,copies)
        };
        if let Err(error)=self.copies(copies){
            self.lead.stream.drain_or_abort("recurrent failed prefix capture");
            if let Some(split)=&self.split{split.peer.stream.drain_or_abort("recurrent failed peer prefix capture");}
            self.context.state.borrow_mut().pool.release_snapshot(attachment.snapshot)?;
            return Err(error);
        }
        Ok(attachment)
    }
    pub fn pages_valid(&self,attachment:&DraftPageAttachment)->bool{
        self.context.state.borrow().pool.check_attachment(attachment).is_ok()
    }
    pub fn pages_revocable(&self,attachment:&DraftPageAttachment)->bool{
        let state=self.context.state.borrow();state.pool.check_attachment(attachment).is_ok()
            && state.pool.snapshot_revocable(attachment.snapshot)
    }
    pub fn retain_pages(&self,attachment:&DraftPageAttachment)->Result<()>{
        let mut state=self.context.state.borrow_mut();state.pool.check_attachment(attachment)?;
        Ok(state.pool.retain_snapshot(attachment.snapshot)?)
    }
    pub fn release_pages(&self,attachment:&DraftPageAttachment)->Result<()>{
        self.lead.stream.drain()?;
        if let Some(split)=&self.split{split.peer.stream.drain()?;}
        let mut state=self.context.state.borrow_mut();state.pool.check_attachment(attachment)?;
        Ok(state.pool.release_snapshot(attachment.snapshot)?)
    }
    pub fn restore_pages(&self,slot:usize,attachment:&DraftPageAttachment,frontier:usize)->Result<()>{
        let copies={
            let mut state=self.context.state.borrow_mut();state.pool.check_attachment(attachment)?;
            ensure!(attachment.frontier==frontier,"draft restore differs from target frontier");
            if let Ok(binding)=state.binding(slot){state.pool.release(binding)?;}
            let (binding,copies)=state.pool.restore(slot,attachment.snapshot,frontier)?;
            state.install(slot,binding)?;copies
        };
        self.copies(copies)
    }
    pub fn promote_pages(&self,saved:&DraftPageAttachment)->Result<DraftPageAttachment>{
        Ok(self.context.state.borrow_mut().pool.promote(saved)?)
    }
    pub fn page_segments(&self,page:DraftPageId)->Result<Vec<Buffer>>{
        ensure!((page.index as usize)<self.lead.layout.cache.pages,"draft page outside admitted pool");
        let mut output=Vec::new();
        let mut rank=|rank:&super::recurrent_forward::Rank<'_>|->Result<()>{
            let bytes=64*rank.layout.cache.record_bytes/2;
            for (layer,policy) in rank.config.context.iter().enumerate(){
                if !matches!(policy,ContextPolicy::Full){continue;}
                for plane in ["k","v"]{
                    let b=rank.buffer(&format!("cache.layer.{layer}.{plane}"))?;
                    output.push(Buffer{ptr:b.ptr.wrapping_byte_add(page.index as usize*bytes),bytes,..b});
                }
            }Ok(())
        };
        rank(&self.lead)?;if let Some(split)=&self.split{rank(&split.peer)?;}Ok(output)
    }
}
