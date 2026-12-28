//! Layout of one sealed, bank-major KV vault inside existing Spark KV grants.
//! Dense slots are allocated per GPU, independently of logical page parity.

use super::{stripe_location_with_size, RemoteArenaContractError as Error, REMOTE_ARENA_THP_BYTES};
use crate::{
    BmsPageLayout, KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS, KV_INT_RECORD_ALIGN,
};

/// One native bank page. BMS token records are followed by their block headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvBankPage {
    pub page_bytes: u64,
    pub records_per_page: u64,
    pub record_bytes: u64,
    pub format_version: u32,
    pub bms: Option<BmsPageLayout>,
}

impl KvBankPage {
    fn validate(self) -> Result<(), Error> {
        if self.records_per_page == 0 || self.record_bytes == 0 {
            return Err(Error::InvalidBankPage("empty page or record"));
        }
        let records = self
            .records_per_page
            .checked_mul(self.record_bytes)
            .ok_or(Error::Overflow)?;
        let expected = if let Some(bms) = self.bms {
            if self.format_version != KV_BMS_PAGE_VERSION
                || self.records_per_page != bms.rows as u64
                || self.record_bytes != bms.record as u64
                || bms.rows % KV_BMS_SEAL_ROWS != 0
                || bms.record % KV_INT_RECORD_ALIGN != 0
                || bms.header == 0
                || bms.header % KV_INT_RECORD_ALIGN != 0
            {
                return Err(Error::InvalidBankPage("inconsistent BMS contract"));
            }
            // Check every term before calling the native stride calculation.
            let headers = bms
                .headers()
                .checked_mul(bms.header)
                .ok_or(Error::Overflow)?;
            let stride = usize::try_from(records)
                .ok()
                .and_then(|n| n.checked_add(headers))
                .ok_or(Error::Overflow)?;
            debug_assert_eq!(stride, bms.stride());
            stride as u64
        } else {
            records
        };
        if self.page_bytes != expected {
            return Err(Error::InvalidBankPage("native page stride mismatch"));
        }
        Ok(())
    }
}

/// A slot co-locates a group of whole bank pages. Different groups, formats or
/// device owners use separate vaults. No padding between pages within a rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvVaultLayout {
    slots: u64,
    group_banks: u32,
    page: KvBankPage,
    ranks: usize,
    slot_bytes: u64,
    per_rank_bytes: u64,
}

impl KvVaultLayout {
    pub fn new(
        slots: u64,
        group_banks: u32,
        page: KvBankPage,
        ranks: usize,
    ) -> Result<Self, Error> {
        if ranks == 0 {
            return Err(Error::InvalidRankCount { ranks });
        }
        if slots == 0 || group_banks == 0 {
            return Err(Error::InvalidBankPage("empty vault or bank group"));
        }
        page.validate()?;
        let slot_bytes = page
            .page_bytes
            .checked_mul(u64::from(group_banks))
            .ok_or(Error::Overflow)?;
        slots.checked_mul(slot_bytes).ok_or(Error::Overflow)?;
        let per_rank_bytes = slots
            .div_ceil(ranks as u64)
            .checked_mul(slot_bytes)
            .and_then(|n| n.checked_next_multiple_of(REMOTE_ARENA_THP_BYTES as u64))
            .ok_or(Error::Overflow)?;
        per_rank_bytes
            .checked_mul(ranks as u64)
            .ok_or(Error::Overflow)?;
        Ok(Self {
            slots,
            group_banks,
            page,
            ranks,
            slot_bytes,
            per_rank_bytes,
        })
    }

    pub fn slots(self) -> u64 {
        self.slots
    }
    pub fn ranks(self) -> usize {
        self.ranks
    }
    pub fn group_banks(self) -> u32 {
        self.group_banks
    }
    pub fn page(self) -> KvBankPage {
        self.page
    }

    /// Equal-sized grants cover the busiest rank, rounded once per vault to whole THPs.
    pub fn per_rank_reservation_bytes(self) -> u64 {
        self.per_rank_bytes
    }

    /// Transport-only mapping. The returned offset is relative to this rank's reserved tail.
    pub fn bank_location(self, slot: u64, bank: u32) -> Result<(usize, u64), Error> {
        if slot >= self.slots || bank >= self.group_banks {
            return Err(Error::InvalidBankPage("slot or bank outside vault"));
        }
        let flat = slot
            .checked_mul(self.slot_bytes)
            .and_then(|base| base.checked_add(u64::from(bank).checked_mul(self.page.page_bytes)?))
            .ok_or(Error::Overflow)?;
        let (rank, local, _) = stripe_location_with_size(flat, self.ranks, self.slot_bytes)?;
        Ok((rank, local))
    }

    pub fn record_offset(self, row: u64) -> Result<u64, Error> {
        if row >= self.page.records_per_page {
            return Err(Error::InvalidBankPage("row outside page"));
        }
        row.checked_mul(self.page.record_bytes)
            .ok_or(Error::Overflow)
    }

    pub fn header_offset(self, block: u64) -> Result<u64, Error> {
        let bms = self
            .page
            .bms
            .ok_or(Error::InvalidBankPage("plain page has no headers"))?;
        if block >= self.page.records_per_page / KV_BMS_BLOCK_ROWS as u64 {
            return Err(Error::InvalidBankPage("BMS block outside page"));
        }
        Ok(bms.header_offset(block as usize) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(width: u64) -> KvBankPage {
        KvBankPage {
            page_bytes: 64 * width,
            records_per_page: 64,
            record_bytes: width,
            format_version: 1,
            bms: None,
        }
    }

    #[test]
    fn dense_slots_and_sibling_banks_fill_ranks_without_page_padding() -> Result<(), Error> {
        let thp = REMOTE_ARENA_THP_BYTES as u64;
        for ranks in [1, 3, 4, 6] {
            for banks in [1, 4] {
                let page = plain(656);
                let stride = page.page_bytes * u64::from(banks);
                let n = ranks as u64;
                let slots = (thp / stride) * n + 1;
                let layout = KvVaultLayout::new(slots, banks, page, ranks)?;
                assert_eq!(layout.per_rank_reservation_bytes(), 2 * thp);
                for slot in 0..slots {
                    for bank in 0..banks {
                        assert_eq!(
                            layout.bank_location(slot, bank)?,
                            (
                                (slot % n) as usize,
                                slot / n * stride + u64::from(bank) * page.page_bytes
                            )
                        );
                    }
                }
            }
        }
        assert_eq!(
            KvVaultLayout::new(3 * 64, 1, plain(512), 3)?.per_rank_reservation_bytes(),
            thp
        );
        Ok(())
    }

    #[test]
    fn native_bms_headers_and_large_offsets() -> Result<(), Error> {
        let bms = BmsPageLayout::new(64, 416, 272);
        let page = KvBankPage {
            page_bytes: 27712,
            records_per_page: 64,
            record_bytes: 416,
            format_version: KV_BMS_PAGE_VERSION,
            bms: Some(bms),
        };
        let slot = 1u64 << 33;
        let layout = KvVaultLayout::new(slot + 1, 4, page, 6)?;
        assert_eq!(
            layout.bank_location(slot, 3)?,
            (2, (slot / 6 * 4 + 3) * page.page_bytes)
        );
        assert_eq!(layout.header_offset(3)?, page.page_bytes - 272);
        assert_eq!(layout.record_offset(63)?, 63 * 416);
        assert!(layout.header_offset(4).is_err());
        assert!(layout.record_offset(64).is_err());
        assert!(layout.bank_location(slot, 4).is_err());
        assert!(layout.bank_location(slot + 1, 0).is_err());
        assert!(KvVaultLayout::new(
            1,
            1,
            KvBankPage {
                page_bytes: 64 * 416,
                ..page
            },
            1
        )
        .is_err());
        assert!(KvVaultLayout::new(
            1,
            1,
            KvBankPage {
                format_version: 0,
                ..page
            },
            1
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn invalid_dimensions_and_overflow_are_rejected() {
        for (slots, banks, ranks) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
            assert!(KvVaultLayout::new(slots, banks, plain(656), ranks).is_err());
        }
        assert!(KvVaultLayout::new(1, 1, plain(0), 1).is_err());
        assert_eq!(
            KvVaultLayout::new(u64::MAX, 1, plain(528), 6),
            Err(Error::Overflow)
        );
        let single = KvBankPage {
            page_bytes: 1,
            records_per_page: 1,
            record_bytes: 1,
            ..plain(1)
        };
        assert_eq!(
            KvVaultLayout::new(u64::MAX, 1, single, 1),
            Err(Error::Overflow)
        );
        assert_eq!(
            KvVaultLayout::new(u64::MAX, 1, single, 2),
            Err(Error::Overflow)
        );
    }
}
