use super::*;
use sha2::{Digest, Sha256};

/// SHA-256 over all 768 packed sign tables (`layer in 0..128`, `role in [K, V]`,
/// `dim in [128, 256, 512]`, concatenated in little-endian `u32` word order), verified directly
/// against live PyTorch + `b12x.attention._shared.rht128.rht128_sign_words`.
const ALL_768_TABLES_SHA256: &str =
    "caa051350a6832d9927a5dc1d5b2772e51c8786ac34bd24102a7f5ae939ca497";

/// SHA-256 over `dim = 1024` sign tables (`layer in [0, 1, 127]`, `role in [K, V]`) exercising
/// draws past the MT19937 `N = 624` state-twist boundary, verified against live PyTorch.
const DIM_1024_TWIST_SHA256: &str =
    "f032e3c74352f2cceac01137fca98148ed99f008282894fe52561b580c927052";

#[test]
fn constants_and_seeds_match_upstream_b12x_rht128() {
    assert_eq!(RHT_BLOCK, 128);
    assert_eq!(RHT_LAYOUT_VERSION, 1);
    assert_eq!(RHT_SCALE_BITS, 0x3DB5_04F3);
    assert_eq!(f32::from_bits(RHT_SCALE_BITS), (1.0f32 / 128.0f32.sqrt()));
    assert_eq!(RHT_SEED_BASE, 40_100);
    assert_eq!(RHT_SEED_LAYER_STRIDE, 17);
    assert_eq!(Rht128Role::K.seed_offset(), 0);
    assert_eq!(Rht128Role::V.seed_offset(), 1);
    assert_eq!(Rht128Role::K.label(), "k");
    assert_eq!(Rht128Role::V.label(), "v");
    assert_eq!(RHT128_SIGN_TABLES_OWNER, "rht128-sign-tables");
    assert_eq!(RHT128_UPSTREAM_OPERAND_ALIGN, 4);
    assert_eq!(RHT128_SLICE_ALIGN, 256);

    assert_eq!(rht128_seed(0, Rht128Role::K), Ok(40_100));
    assert_eq!(rht128_seed(0, Rht128Role::V), Ok(40_101));
    assert_eq!(rht128_seed(1, Rht128Role::K), Ok(40_117));
    assert_eq!(rht128_seed(1, Rht128Role::V), Ok(40_118));
    assert_eq!(rht128_seed(7, Rht128Role::K), Ok(40_219));
    assert_eq!(rht128_seed(39, Rht128Role::V), Ok(40_764));
    assert_eq!(rht128_seed(63, Rht128Role::K), Ok(41_171));
    assert_eq!(rht128_seed(127, Rht128Role::V), Ok(42_260));
    assert_eq!(
        rht128_seed(usize::MAX, Rht128Role::K),
        Err(Rht128Error::SeedOverflow {
            layer: usize::MAX,
            role: Rht128Role::K,
        })
    );
}

#[test]
fn golden_sign_words_match_live_pytorch_across_layers_dims_and_roles() {
    // Exact vectors captured from live `torch.Generator("cpu")` +
    // `b12x.attention._shared.rht128.rht128_sign_words(rht128_signs(dim, rht128_seed(layer, role)))`.
    let vectors: &[(usize, Rht128Role, usize, &[u32])] = &[
        (0, Rht128Role::K, 128, &[0x089de167, 0x653266da, 0xe5e84eee, 0xee2468c5]),
        (0, Rht128Role::K, 256, &[
            0x089de167, 0x653266da, 0xe5e84eee, 0xee2468c5,
            0x1c3ec6b4, 0xd323bb48, 0xf98db903, 0xcfaacf41,
        ]),
        (0, Rht128Role::K, 512, &[
            0x089de167, 0x653266da, 0xe5e84eee, 0xee2468c5,
            0x1c3ec6b4, 0xd323bb48, 0xf98db903, 0xcfaacf41,
            0xb7c0050f, 0xb42b8386, 0x59294d78, 0x0ea35166,
            0xb241e563, 0x21408be1, 0x0f02771a, 0x0e1582c7,
        ]),
        (0, Rht128Role::V, 128, &[0x922769ef, 0xe1f64f82, 0xd07709ed, 0x8729f646]),
        (0, Rht128Role::V, 256, &[
            0x922769ef, 0xe1f64f82, 0xd07709ed, 0x8729f646,
            0x6a5eca13, 0x9e18e850, 0x13f5a4b6, 0xe07ad9c5,
        ]),
        (0, Rht128Role::V, 512, &[
            0x922769ef, 0xe1f64f82, 0xd07709ed, 0x8729f646,
            0x6a5eca13, 0x9e18e850, 0x13f5a4b6, 0xe07ad9c5,
            0xf951350c, 0x71456830, 0xfd302f7f, 0x11fd9736,
            0x05e17b97, 0x2a8d9109, 0xcdec1223, 0xd61647c6,
        ]),
        (1, Rht128Role::K, 128, &[0x50c59b90, 0x5545e0f6, 0x2c33a84d, 0x5054fd18]),
        (1, Rht128Role::K, 256, &[
            0x50c59b90, 0x5545e0f6, 0x2c33a84d, 0x5054fd18,
            0x694bed75, 0x8a697245, 0x6424e242, 0x8ecc5d29,
        ]),
        (1, Rht128Role::K, 512, &[
            0x50c59b90, 0x5545e0f6, 0x2c33a84d, 0x5054fd18,
            0x694bed75, 0x8a697245, 0x6424e242, 0x8ecc5d29,
            0xe0d55394, 0x46d837ce, 0x64c27f4c, 0x2a1a029e,
            0x3046c609, 0x75d6cca1, 0x0cf339d2, 0xaf7e0838,
        ]),
        (1, Rht128Role::V, 128, &[0x525cf366, 0x231affa5, 0x6c12d5e1, 0x66b88980]),
        (1, Rht128Role::V, 256, &[
            0x525cf366, 0x231affa5, 0x6c12d5e1, 0x66b88980,
            0xb2732afc, 0x7f700a66, 0x58ba29ba, 0x2d0ba45e,
        ]),
        (1, Rht128Role::V, 512, &[
            0x525cf366, 0x231affa5, 0x6c12d5e1, 0x66b88980,
            0xb2732afc, 0x7f700a66, 0x58ba29ba, 0x2d0ba45e,
            0x85caa849, 0x03c853da, 0x62d92e83, 0x3e8a2117,
            0xe8e328ce, 0x6b2fab77, 0x5c79351c, 0xe2d89254,
        ]),
        (7, Rht128Role::K, 128, &[0x02274db2, 0xfaca8621, 0xd6212429, 0x749cae09]),
        (7, Rht128Role::K, 256, &[
            0x02274db2, 0xfaca8621, 0xd6212429, 0x749cae09,
            0xede6b725, 0x639469ba, 0xb5e20639, 0x55005417,
        ]),
        (7, Rht128Role::K, 512, &[
            0x02274db2, 0xfaca8621, 0xd6212429, 0x749cae09,
            0xede6b725, 0x639469ba, 0xb5e20639, 0x55005417,
            0x2bc1778f, 0xd3fbd8b7, 0xc52c3e0a, 0x8619528e,
            0x190afe48, 0x100c1aad, 0x4563e7b4, 0xb3e62bb6,
        ]),
        (7, Rht128Role::V, 128, &[0x46fd1e3d, 0x81fbb274, 0x7aefe52f, 0x590f1ea5]),
        (7, Rht128Role::V, 256, &[
            0x46fd1e3d, 0x81fbb274, 0x7aefe52f, 0x590f1ea5,
            0xeb09f8e0, 0xd6d145ca, 0x7b56abc3, 0x4da5489f,
        ]),
        (7, Rht128Role::V, 512, &[
            0x46fd1e3d, 0x81fbb274, 0x7aefe52f, 0x590f1ea5,
            0xeb09f8e0, 0xd6d145ca, 0x7b56abc3, 0x4da5489f,
            0x106d5ce2, 0x2fd78c30, 0x5ac21d8d, 0x56081c72,
            0xfe3fefe6, 0x345fa5aa, 0x18d05edf, 0xc916117c,
        ]),
        (39, Rht128Role::K, 128, &[0x9961be12, 0x26363d81, 0x1aecae16, 0x9d744998]),
        (39, Rht128Role::K, 256, &[
            0x9961be12, 0x26363d81, 0x1aecae16, 0x9d744998,
            0x37e815f9, 0x1af68384, 0xb2e20617, 0x3b059304,
        ]),
        (39, Rht128Role::K, 512, &[
            0x9961be12, 0x26363d81, 0x1aecae16, 0x9d744998,
            0x37e815f9, 0x1af68384, 0xb2e20617, 0x3b059304,
            0x15677c0a, 0x45b3becb, 0x7ba0e2b5, 0x5ff5a853,
            0xcd0d4828, 0x1b725a30, 0x96d35fb5, 0x3de35e3a,
        ]),
        (39, Rht128Role::V, 128, &[0x511299e2, 0x5e45105f, 0x81a3afa5, 0xe7b4635b]),
        (39, Rht128Role::V, 256, &[
            0x511299e2, 0x5e45105f, 0x81a3afa5, 0xe7b4635b,
            0xb461ad0a, 0xb2f90e15, 0xe8b3a734, 0x19586fbf,
        ]),
        (39, Rht128Role::V, 512, &[
            0x511299e2, 0x5e45105f, 0x81a3afa5, 0xe7b4635b,
            0xb461ad0a, 0xb2f90e15, 0xe8b3a734, 0x19586fbf,
            0xdc60fec4, 0xcfc32521, 0x7d56c7e8, 0xfe855835,
            0x0c736d01, 0x850a0496, 0xc73cbba7, 0xb4495ac0,
        ]),
        (63, Rht128Role::K, 128, &[0x021bf963, 0x087b556f, 0x26afd3fa, 0x7995df88]),
        (63, Rht128Role::K, 256, &[
            0x021bf963, 0x087b556f, 0x26afd3fa, 0x7995df88,
            0x811802a4, 0x283eb776, 0xb5acf2df, 0x1e46f38f,
        ]),
        (63, Rht128Role::K, 512, &[
            0x021bf963, 0x087b556f, 0x26afd3fa, 0x7995df88,
            0x811802a4, 0x283eb776, 0xb5acf2df, 0x1e46f38f,
            0x7f8befe5, 0xf080b5f4, 0xa3d774fb, 0xf5b474d4,
            0x6107759f, 0x4c01954f, 0xb6e9eed5, 0x2b713c64,
        ]),
        (63, Rht128Role::V, 128, &[0x9359ade1, 0xe3563cf4, 0x7411943e, 0x047be707]),
        (63, Rht128Role::V, 256, &[
            0x9359ade1, 0xe3563cf4, 0x7411943e, 0x047be707,
            0x96921502, 0xc8b2ab3c, 0x54bd5203, 0xe0029f18,
        ]),
        (63, Rht128Role::V, 512, &[
            0x9359ade1, 0xe3563cf4, 0x7411943e, 0x047be707,
            0x96921502, 0xc8b2ab3c, 0x54bd5203, 0xe0029f18,
            0x0f9aa635, 0x0b1b2278, 0x91adbb7e, 0x2b05ab48,
            0x24f43529, 0xac425c14, 0x5de04c29, 0x2383f89c,
        ]),
        (127, Rht128Role::K, 128, &[0x4f137186, 0x529edb3d, 0xf3bc54de, 0x42c4276c]),
        (127, Rht128Role::K, 256, &[
            0x4f137186, 0x529edb3d, 0xf3bc54de, 0x42c4276c,
            0x958850ed, 0x1db48c2f, 0xbcba39ab, 0x2f3b434c,
        ]),
        (127, Rht128Role::K, 512, &[
            0x4f137186, 0x529edb3d, 0xf3bc54de, 0x42c4276c,
            0x958850ed, 0x1db48c2f, 0xbcba39ab, 0x2f3b434c,
            0x38ce3838, 0xb0688ef7, 0xcdaf4043, 0xb765376b,
            0x4a245fca, 0xfdae0e4a, 0xe2e8ebe0, 0xb1ba8df3,
        ]),
        (127, Rht128Role::V, 128, &[0x4d9ed23d, 0xd54111a0, 0x4c92a3c1, 0xc5213b01]),
        (127, Rht128Role::V, 256, &[
            0x4d9ed23d, 0xd54111a0, 0x4c92a3c1, 0xc5213b01,
            0x1fb7d4bf, 0x3c9c1494, 0x5cfae6fa, 0x281f21b4,
        ]),
        (127, Rht128Role::V, 512, &[
            0x4d9ed23d, 0xd54111a0, 0x4c92a3c1, 0xc5213b01,
            0x1fb7d4bf, 0x3c9c1494, 0x5cfae6fa, 0x281f21b4,
            0x76a2f7e4, 0x29860ee1, 0xe74e84fd, 0xc8f78f31,
            0xcab0f905, 0x2c8b4f7e, 0xe4cab597, 0xbdf2de2a,
        ]),
    ];

    for &(layer, role, dim, expected) in vectors {
        let actual = rht128_sign_words(layer, role, dim).unwrap();
        assert_eq!(actual.as_slice(), expected, "layer={layer} role={role} dim={dim}");
    }
}

#[test]
fn full_768_table_matrix_and_twist_boundary_match_pytorch_sha256() {
    let mut hasher = Sha256::new();
    let mut count = 0usize;
    for layer in 0..128 {
        for role in Rht128Role::ALL {
            for dim in [128, 256, 512] {
                let words = rht128_sign_words(layer, role, dim).unwrap();
                assert_eq!(words.len(), dim / 32);
                for word in words {
                    hasher.update(word.to_le_bytes());
                }
                count += 1;
            }
        }
    }
    assert_eq!(count, 768);
    let actual_hex: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(actual_hex, ALL_768_TABLES_SHA256);

    let mut twist_hasher = Sha256::new();
    for layer in [0, 1, 127] {
        for role in Rht128Role::ALL {
            let words = rht128_sign_words(layer, role, 1024).unwrap();
            assert_eq!(words.len(), 32);
            for word in words {
                twist_hasher.update(word.to_le_bytes());
            }
        }
    }
    let twist_hex: String = twist_hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(twist_hex, DIM_1024_TWIST_SHA256);
}

#[test]
fn invalid_dims_and_seed_truncation_behave_per_contract() {
    for bad_dim in [0, 1, 32, 64, 96, 127, 129, 192, 255, 257] {
        assert_eq!(
            rht128_sign_words(0, Rht128Role::K, bad_dim),
            Err(Rht128Error::InvalidHeadDim {
                layer: Some(0),
                role: Some(Rht128Role::K),
                dim: bad_dim,
            })
        );
        assert_eq!(
            rht128_sign_table_bytes(bad_dim),
            Err(Rht128Error::InvalidHeadDim {
                layer: None,
                role: None,
                dim: bad_dim,
            })
        );
    }
    assert_eq!(rht128_sign_table_bytes(128), Ok(16));
    assert_eq!(rht128_sign_table_bytes(256), Ok(32));
    assert_eq!(rht128_sign_table_bytes(512), Ok(64));

    // PyTorch ATen MT19937 truncates 64-bit manual_seed to low 32 bits.
    let base = rht128_sign_words_for_seed(40_100, 128).unwrap();
    let shifted = rht128_sign_words_for_seed((1u64 << 32) + 40_100, 128).unwrap();
    assert_eq!(base, shifted);
}

#[test]
fn empty_and_unrotated_plans_allocate_zero_bytes() {
    let empty = Rht128TablePlan::new(&[]).unwrap();
    assert_eq!(empty.total_bytes(), 0);
    assert!(empty.is_empty());
    assert_eq!(empty.layer_count(), 0);
    assert_eq!(empty.rotated_layer_count(), 0);
    assert_eq!(empty.owner(), ReserveComponent { name: RHT128_SIGN_TABLES_OWNER.into(), bytes: 0 });
    assert!(empty.materialize_host_bytes().is_empty());
    assert_eq!(empty.layer_offsets(0), Err(Rht128Error::UnknownLayer { layer_index: 0 }));

    let unrotated = Rht128TablePlan::from_bms_layers(&[
        (0, None, 128, 128),
        (1, Some(GqaBmsKvLayout::I4m), 128, 128),
        (2, Some(GqaBmsKvLayout::I8I4m), 64, 64), // non-128 dims allowed when unrotated!
    ])
    .unwrap();
    assert_eq!(unrotated.total_bytes(), 0);
    assert!(unrotated.is_empty());
    assert_eq!(unrotated.layer_count(), 3);
    assert_eq!(unrotated.rotated_layer_count(), 0);
    assert!(unrotated.materialize_host_bytes().is_empty());
    for layer in 0..3 {
        let offsets = unrotated.layer_offsets(layer).unwrap();
        assert!(!offsets.is_rotated());
        assert_eq!(offsets.k_offset, None);
        assert_eq!(offsets.v_offset, None);
        assert_eq!(offsets.k_bytes, 0);
        assert_eq!(offsets.v_bytes, 0);
        assert_eq!(
            offsets.require_offset(Rht128Role::K),
            Err(Rht128Error::UnrotatedRole {
                layer_index: layer,
                role: Rht128Role::K,
            })
        );
    }
}

#[test]
fn bms_layout_plan_packs_aligned_slices_handles_v_only_and_is_order_independent() {
    // Mixed model:
    // - layer 0: unrotated SWA (None)
    // - layer 1: i4mr (K=256 + V=256 -> 2 slices, 32B each -> 256 + 256 = 512B)
    // - layer 3: i8:i4mr (MiMo-like K=192 unrotated, V=128 rotated -> 1 slice, 16B -> 256B)
    // - layer 7: i4m (unrotated BMS)
    let ordered = Rht128TablePlan::from_bms_layers(&[
        (0, None, 128, 128),
        (1, Some(GqaBmsKvLayout::I4mr), 256, 256),
        (3, Some(GqaBmsKvLayout::I8I4mr), 192, 128),
        (7, Some(GqaBmsKvLayout::I4m), 256, 256),
    ])
    .unwrap();

    // Reverse input order must produce an identical canonical plan & host SHA-256.
    let reversed = Rht128TablePlan::from_bms_layers(&[
        (7, Some(GqaBmsKvLayout::I4m), 256, 256),
        (3, Some(GqaBmsKvLayout::I8I4mr), 192, 128),
        (1, Some(GqaBmsKvLayout::I4mr), 256, 256),
        (0, None, 128, 128),
    ])
    .unwrap();
    assert_eq!(ordered, reversed);
    assert_eq!(ordered.host_bytes_sha256(), reversed.host_bytes_sha256());
    assert_eq!(ordered.host_bytes_sha256_hex(), reversed.host_bytes_sha256_hex());

    assert_eq!(ordered.total_bytes(), 3 * RHT128_SLICE_ALIGN);
    assert_eq!(ordered.layer_count(), 4);
    assert_eq!(ordered.rotated_layer_count(), 2);
    assert_eq!(
        ordered.owner(),
        ReserveComponent {
            name: RHT128_SIGN_TABLES_OWNER.into(),
            bytes: (3 * RHT128_SLICE_ALIGN) as u64,
        }
    );

    let l0 = ordered.layer_offsets(0).unwrap();
    assert_eq!((l0.k_offset, l0.v_offset, l0.k_bytes, l0.v_bytes), (None, None, 0, 0));

    let l1 = ordered.layer_offsets(1).unwrap();
    assert_eq!(l1.k_offset, Some(0));
    assert_eq!(l1.v_offset, Some(RHT128_SLICE_ALIGN));
    assert_eq!((l1.k_bytes, l1.v_bytes), (32, 32));
    assert_eq!(l1.k_offset.unwrap() % RHT128_SLICE_ALIGN, 0);
    assert_eq!(l1.v_offset.unwrap() % RHT128_SLICE_ALIGN, 0);

    let l3 = ordered.layer_offsets(3).unwrap();
    assert_eq!(l3.k_offset, None);
    assert_eq!(l3.k_bytes, 0);
    assert_eq!(l3.v_offset, Some(2 * RHT128_SLICE_ALIGN));
    assert_eq!(l3.v_bytes, 16);
    assert_eq!(
        l3.require_offset(Rht128Role::K),
        Err(Rht128Error::UnrotatedRole {
            layer_index: 3,
            role: Rht128Role::K,
        })
    );
    assert_eq!(l3.require_offset(Rht128Role::V), Ok(2 * RHT128_SLICE_ALIGN));

    let bytes = ordered.materialize_host_bytes();
    assert_eq!(bytes.len(), ordered.total_bytes());

    let read_words = |offset: usize, len: usize| -> Vec<u32> {
        bytes[offset..offset + len]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };

    assert_eq!(
        read_words(l1.k_offset.unwrap(), l1.k_bytes),
        rht128_sign_words(1, Rht128Role::K, 256).unwrap()
    );
    assert_eq!(
        read_words(l1.v_offset.unwrap(), l1.v_bytes),
        rht128_sign_words(1, Rht128Role::V, 256).unwrap()
    );
    assert_eq!(
        read_words(l3.v_offset.unwrap(), l3.v_bytes),
        rht128_sign_words(3, Rht128Role::V, 128).unwrap()
    );

    // Every padding byte between slices and at tail must be strictly zero.
    assert!(bytes[l1.k_offset.unwrap() + l1.k_bytes..l1.v_offset.unwrap()].iter().all(|&b| b == 0));
    assert!(bytes[l1.v_offset.unwrap() + l1.v_bytes..l3.v_offset.unwrap()].iter().all(|&b| b == 0));
    assert!(bytes[l3.v_offset.unwrap() + l3.v_bytes..].iter().all(|&b| b == 0));
}

#[test]
fn plan_rejects_duplicates_and_non_128_rotated_dims() {
    let dup = Rht128TablePlan::new(&[
        Rht128LayerSpec::rotated_kv(5, 128, 128),
        Rht128LayerSpec::unrotated(5),
    ]);
    assert_eq!(dup, Err(Rht128Error::DuplicateLayer { layer_index: 5 }));

    // MiMo i4mr has K=192 -> must fail closed on K role.
    let bad_k = Rht128TablePlan::from_bms_layers(&[(2, Some(GqaBmsKvLayout::I4mr), 192, 128)]);
    assert_eq!(
        bad_k,
        Err(Rht128Error::InvalidHeadDim {
            layer: Some(2),
            role: Some(Rht128Role::K),
            dim: 192,
        })
    );

    // Muse i8:i4mr has V=64 -> must fail closed on V role.
    let bad_v = Rht128TablePlan::from_bms_layers(&[(4, Some(GqaBmsKvLayout::I8I4mr), 64, 64)]);
    assert_eq!(
        bad_v,
        Err(Rht128Error::InvalidHeadDim {
            layer: Some(4),
            role: Some(Rht128Role::V),
            dim: 64,
        })
    );

    // Large head_dim > 2048 spans multiple 256B alignment units cleanly (dim=4096 -> 512B).
    let wide = Rht128TablePlan::new(&[Rht128LayerSpec::rotated_kv(0, 4096, 2560)]).unwrap();
    let w0 = wide.layer_offsets(0).unwrap();
    assert_eq!((w0.k_offset, w0.k_bytes), (Some(0), 512));
    assert_eq!((w0.v_offset, w0.v_bytes), (Some(512), 320));
    assert_eq!(wide.total_bytes(), 512 + 512);
}
