//! PLE n-gram hashing (`Qwen4ExpTextNGramEmbedding`): each token's bigram and
//! trigram contexts hash into `heads_per_ngram` table rows per n-gram order.
//!
//! Context tokens never cross an EOS: at shift `s`, a position reads the token
//! `s` back unless an EOS lies strictly between them, in which case it reads
//! EOS (the reference's `_shift_right_ignore_eos` over the sequence history,
//! which starts as `ngram_size - 1` EOS tokens). Hash of order `n`:
//! `(t_0 m_0 ^ t_1 m_1 ^ ... ^ t_{n-1} m_{n-1}) mod size_h + offset_h` (i64,
//! the products stay below 2^63 by construction of the multipliers).
use anyhow::{ensure, Context, Result};
use std::os::unix::fs::FileExt;
use crate::plan::checkpoint::Checkpoint;
use super::Qwen4Config;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHasher {
    pub multipliers: Vec<i64>,
    pub sizes: Vec<i64>,
    pub offsets: Vec<i64>,
    pub heads_per_ngram: usize,
    pub eos: u32,
}

/// The last `ngram_size - 1` tokens of a sequence (EOS before its start).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHistory(pub Vec<u32>);

const MASK64: u128 = (1u128 << 64) - 1;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const PRIME_1: u64 = 10007;

fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut d = 3;
    while d * d <= value {
        if value % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

impl NgramHasher {
    /// The published integer buffers define table addresses. Read just those buffers
    /// from this layer, before mapping or allocating the embedding table.
    pub fn from_checkpoint(checkpoint: &Checkpoint, cfg: &Qwen4Config, layer: usize) -> Result<Self> {
        let index = cfg.ple_layers.iter().position(|&candidate| candidate == layer).context("not a PLE layer")?;
        let prefix = format!("model.language_model.layers.{layer}.ple.ple_embedding.");
        let read = |suffix: &str, count: usize| -> Result<Vec<i64>> {
            let name = format!("{prefix}{suffix}");
            let at = checkpoint.tensors.binary_search_by(|tensor| tensor.meta.name.cmp(&name))
                .map_err(|_| anyhow::anyhow!("missing PLE buffer {name}"))?;
            let tensor = &checkpoint.tensors[at];
            let bytes = count.checked_mul(8).context("PLE hash buffer size overflow")?;
            ensure!(tensor.meta.dtype == cuteafd_core::DType::I64 && tensor.meta.shape == [count]
                && tensor.meta.byte_length == bytes as u64, "{name} requires I64 [{count}]");
            let mut data = vec![0; bytes];
            std::fs::File::open(checkpoint.snapshot.join(&tensor.shard))?.read_exact_at(&mut data, tensor.meta.byte_offset)?;
            Ok(data.chunks_exact(8).map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap())).collect())
        };
        let hasher = Self {
            multipliers: read("layer_multipliers", cfg.ngram_size)?,
            sizes: read("ngram_heads_vocab_sizes", cfg.ple_rows())?,
            offsets: read("ngram_heads_offsets", cfg.ple_rows())?,
            heads_per_ngram: cfg.heads_per_ngram, eos: cfg.eos,
        };
        let max_token = i64::try_from(cfg.vocab_size.checked_sub(1).context("empty PLE vocabulary")?)?;
        ensure!(hasher.multipliers.iter().all(|&m| m > 0 && m.checked_mul(max_token).is_some()),
            "PLE multiplier exceeds the token product range");
        let mut end = 0_i64;
        for (&size, &offset) in hasher.sizes.iter().zip(&hasher.offsets) {
            ensure!(size > 0 && offset == end, "invalid PLE head size {size} or offset {offset}, expected {end}");
            end = end.checked_add(size).context("PLE table row index overflow")?;
        }
        let text = checkpoint.config.get("text_config").unwrap_or(&checkpoint.config);
        let base = text.get("ngram_vocab_size_base").map(|v| v.as_u64().context("invalid PLE vocabulary base"))
            .transpose()?.unwrap_or(20_000_000);
        let seed = text.get("seed").map(|v| v.as_u64().context("invalid PLE seed")).transpose()?.unwrap_or(1234);
        // A valid configured base cannot exceed the first published prime.
        let matches = base > 0 && hasher.sizes.first().is_some_and(|&first| base <= first as u64)
            && Self::from_config(cfg.vocab_size, base, cfg.ngram_size, cfg.heads_per_ngram, index, seed, cfg.eos) == hasher;
        if !matches {
            ensure!(cfg.architecture != super::config::Qwen4Architecture::Moe,
                "Qwen4 MoE PLE hash buffers disagree with the configured base and seed");
            tracing::warn!("PLE hash tables differ from the config-derived ones; using the checkpoint's");
        }
        Ok(hasher)
    }

    /// The reference's construction from the config (`seed` 1234 by default):
    /// per-layer odd multipliers from splitmix64, head sizes the successive
    /// primes above `vocab_base - 1`.
    pub fn from_config(vocab: usize, vocab_base: u64, ngram_size: usize, heads_per_ngram: usize, ple_index: usize,
        seed: u64, eos: u32) -> Self {
        let max_long = (1u64 << 63) - 1;
        let half = (max_long / (vocab.max(1) as u64) / 2).max(1);
        let base = (u128::from(seed) + u128::from(PRIME_1) * ple_index as u128) & MASK64;
        let multipliers = (0..ngram_size).map(|i| {
            let value = ((base + u128::from(SPLITMIX_GAMMA) * (i as u128 + 1)) & MASK64) as u64;
            (2 * (splitmix64(value) % half) + 1) as i64
        }).collect();
        let heads = (ngram_size - 1) * heads_per_ngram;
        let (mut sizes, mut offsets, mut total, mut prime) = (Vec::new(), Vec::new(), 0i64, vocab_base - 1);
        // Head `h` of PLE layer `ple_index` takes the (ple_index * heads + h + 1)-th prime after base - 1.
        for _ in 0..ple_index * heads {
            prime += 1;
            while !is_prime(prime) {
                prime += 1;
            }
        }
        for _ in 0..heads {
            prime += 1;
            while !is_prime(prime) {
                prime += 1;
            }
            sizes.push(prime as i64);
            offsets.push(total);
            total += prime as i64;
        }
        Self { multipliers, sizes, offsets, heads_per_ngram, eos }
    }

    pub fn heads(&self) -> usize {
        self.sizes.len()
    }

    pub fn ngram_size(&self) -> usize {
        self.multipliers.len()
    }

    /// Total table rows the ids address.
    pub fn rows(&self) -> i64 {
        self.sizes.iter().sum()
    }

    pub fn start(&self) -> NgramHistory {
        NgramHistory(vec![self.eos; self.ngram_size() - 1])
    }

    /// Appends `tokens` to `history`, writing `heads()` table rows per token into `out`.
    pub fn hash(&self, history: &mut NgramHistory, tokens: &[u32], out: &mut Vec<i64>) -> Result<()> {
        let context = self.ngram_size() - 1;
        ensure!(history.0.len() == context, "n-gram history must hold {context} tokens");
        let mut h: Vec<u32> = history.0.clone();
        h.extend_from_slice(tokens);
        for q in context..h.len() {
            // shifted[s]: the token s back, or EOS when an EOS lies strictly between.
            let mut shifted = vec![h[q]; self.ngram_size()];
            let mut blocked = false;
            for s in 1..self.ngram_size() {
                shifted[s] = if blocked { self.eos } else { h[q - s] };
                blocked |= h[q - s] == self.eos;
            }
            for n in 2..=self.ngram_size() {
                let mut mixed = i64::from(shifted[0]) * self.multipliers[0];
                for p in 1..n {
                    mixed ^= i64::from(shifted[p]) * self.multipliers[p];
                }
                let first = (n - 2) * self.heads_per_ngram;
                for head in first..first + self.heads_per_ngram {
                    out.push(mixed.rem_euclid(self.sizes[head]) + self.offsets[head]);
                }
            }
        }
        history.0 = h[h.len() - context..].to_vec();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eos_blocks_context() -> Result<()> {
        let hasher = NgramHasher { multipliers: vec![3, 5, 7], sizes: vec![1_000_003; 4], offsets: vec![0, 1, 2, 3],
            heads_per_ngram: 2, eos: 9 };
        let mut history = hasher.start();
        let mut ids = Vec::new();
        hasher.hash(&mut history, &[1, 9, 2, 4], &mut ids)?;
        // Token 2 follows an EOS: its bigram and trigram contexts are all EOS.
        let bigram = |a: i64, b: i64| (a * 3 ^ b * 5).rem_euclid(1_000_003);
        let trigram = |a: i64, b: i64, c: i64| (a * 3 ^ b * 5 ^ c * 7).rem_euclid(1_000_003);
        assert_eq!(ids[2 * 4], bigram(2, 9));
        assert_eq!(ids[2 * 4 + 2], trigram(2, 9, 9) + 2);
        assert_eq!(ids[3 * 4 + 2], trigram(4, 2, 9) + 2);
        assert_eq!(history.0, vec![2, 4]);
        // Streaming in pieces equals one pass.
        let (mut a, mut b) = (hasher.start(), Vec::new());
        hasher.hash(&mut a, &[1, 9], &mut b)?;
        hasher.hash(&mut a, &[2, 4], &mut b)?;
        assert_eq!(b, ids);
        Ok(())
    }

    #[test]
    #[ignore = "reads the pinned Qwen4 MoE checkpoint PLE buffers"]
    fn official_qwen_moe_ple_rows() -> Result<()> {
        use sha2::{Digest, Sha256};
        let dir = std::env::var_os("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT").context("official snapshot path")?;
        let dir = std::path::Path::new(&dir);
        let mut ckpt = Checkpoint::open_for_role(dir, "ple-hash", |name| {
            name.starts_with("model.language_model.layers.1.ple.ple_embedding.")
                && !name.contains(".ngram_embedding.")
        })?;
        let cfg = Qwen4Config::from_moe_hf(&ckpt.config)?;
        let hasher = NgramHasher::from_checkpoint(&ckpt, &cfg, 1)?;
        assert_eq!(hasher.rows(), 160_003_086);
        // Real prompt ids from spec-lossless-set-v1, split by the official EOS.
        // The expected little-endian I64 digest was captured at the vendor embedding lookup.
        let tokens = [248045, 8678, 198, 24342, 286, 4879, 248044, 369, 716, 310, 974];
        let mut rows = Vec::new();
        hasher.hash(&mut hasher.start(), &tokens, &mut rows)?;
        assert_eq!(rows.len(), 176);
        let mut hash = Sha256::new();
        for row in &rows { hash.update(row.to_le_bytes()); }
        assert_eq!(format!("{:x}", hash.finalize()), "b6705204caa4da5473b391cd8ad33883942d4d334a06c94a7c83df51e8db1d20");
        for cut in 1..tokens.len() {
            let mut state = hasher.start();
            let mut split = Vec::new();
            hasher.hash(&mut state, &tokens[..cut], &mut split)?;
            hasher.hash(&mut state, &tokens[cut..], &mut split)?;
            assert_eq!(split, rows);
        }
        ckpt.config["text_config"]["ngram_vocab_size_base"] = 20_000_000.into();
        assert!(NgramHasher::from_checkpoint(&ckpt, &cfg, 1).unwrap_err().to_string().contains("base and seed"));
        let offsets = ckpt.tensors.iter_mut().find(|t| t.meta.name.ends_with("ngram_heads_offsets")).unwrap();
        offsets.meta.dtype = cuteafd_core::DType::I32;
        assert!(NgramHasher::from_checkpoint(&ckpt, &cfg, 1).unwrap_err().to_string().contains("I64 [16]"));
        Ok(())
    }

    #[test]
    fn qwen38_construction() {
        // Values stored in Qwen3.8-Flash-Next (layer 1 PLE: layer_multipliers, head sizes).
        let hasher = NgramHasher::from_config(248_320, 20_000_000, 3, 8, 0, 1234, 248_044);
        assert_eq!(hasher.heads(), 16);
        assert!(hasher.multipliers.iter().all(|m| m % 2 == 1));
        assert!(hasher.sizes.windows(2).all(|w| w[0] < w[1]));
        assert!(hasher.sizes[0] >= 20_000_000);
    }
}
