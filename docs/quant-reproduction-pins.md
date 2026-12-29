# #451 reproduction pins for published quants

Date: 2026-12-10. Item #451 (delete the legacy quant pipelines under `quantization/`: the 12 family dirs ergo,
ernie55_flash, glm5, glm5_flash, hy4, hy4_flash, inkling2, kimi_k3, kimi_k31, mistral_large4, muse_spark, step5,
plus the top-level V4.1 K3.25 / FP4PLE / strided-Engram / HQA / MC-assembly tools). Companion to the inventory at
`peerswarm.state/work/data/2026/12/10/legacy-quant-451/INVENTORY.md`. The Ergo source-pass remainder is item #588.

**These pins are history, not live code paths.** After deletion, an old quant can be rebuilt only from its pinned
commit. To reproduce one:

1. Pick the stage to rebuild (encode, K8 core encode, MC pack, MTP repair, layout repack or publish). Each stage ran
   from its own cuteafd commit, and those commits carry different GPTQModel pins.
2. `git fetch origin 'refs/tags/repro/*:refs/tags/repro/*'` (for the commits that are only on side branches), then
   `git checkout <stage commit>` and `git submodule update --init third_party/gptqmodel third_party/sparkinfer`.
3. Check the checkout against that stage's row in **Stage checkout pins** below: `git ls-tree HEAD
   third_party/gptqmodel` and the `revision` in `third_party/gptqmodel.lock.json` must both equal the listed
   checkout pin. For an encode stage this is also the fork pin the snapshot recorded (the table's fork column); for
   pack, repair, repack and publish stages it is whatever that commit carried, and it is not expected to equal the
   encode pin.
4. Get the source checkpoint and the calibration panel at the listed revisions, run the recorded pipeline (the family
   dir's `run.py`/`run-maxq.sh` at that commit, or the named tool), and compare against the snapshot's receipts.

How the cuteafd commits were found:

- The snapshots carry code identity only as **file sha256 values** (`identity.code`, `quantization-provenance*.json:code`,
  `numerical_files`). They have no commit field, except where noted (Ergo `producer-lineage.json` transitions,
  K3.25-MC `source_commit`, ERNIE `reference_revision`).
- Each encode commit below is the **earliest commit whose tree reproduces every recorded cuteafd-side file hash and
  also carries the recorded GPTQModel submodule pin**. That is a code-identity match, not proof that the job ran from that
  exact commit. "until X" gives the next dev commit, in date order, where the match breaks.
- Stages are listed separately: K4/K6 is the expert + K6 core encode; K8 is the later core-only K8 encode; pack is
  the MC assembly, where `tool_sha256` is the sha256 of `quantization/mc_package.py` at that commit (now
  `quantization/mcq/mc_package.py`).
- Files under `third_party/gptqmodel/...` were matched by the fork pin, not by file. `third_party/sparkinfer/...`
  files were matched by the recorded `sparkinfer_commit`.
- Commits marked **(not on dev)** are not in dev history. Each has an annotated `repro/` tag on origin (see Pinned
  commits): the six legacy ones (3b68cb88, 6e496fa4, 6a0a642b, 3052a3ff, d36e13d5, 29e4cae4), and the three MCQ ones,
  row 6's encode 0a6b9d3c, row 22's publish 657c5ee5 and row 41's bb5dbec9 (#451 does not affect those three). 6e496fa4 had no ref at all
  before its tag.

Panels: v1 = `wrldsuksgo2mars/agentic-quant-panel-v1@875ff1d3786bf4346ee7ff52ea5e3f1f698f5902`,
v2 = `...-v2@54683731eb01c7c2fa5b801a0888e029a0e1b1c7`, v3 = `...-v3@e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99`
(cache: v1 has refs/main; v2 only refs/keep/quant-panel-v2; v3 has no ref, only the snapshot).
Fork = `https://github.com/tpurtell/GPTQModel.git`. Every fork commit cited here is reachable from fork `origin/main`
in the local clone.

Receipt shorthand (files in the HF snapshot): PP = package-provenance.json, PL = producer-lineage.json,
MC = cuteafd-mc.json, PV = package-validation.json, QP = quantization-provenance.json, QP8 = quantization-provenance.k8.json,
QC = quantize_config.json `meta.provenance` / `meta.quantization_provenance`, MTP = original-mtp-repair.json,
ERR = quantization-errors/ or per-module-errors.csv, RM = README.md (+ README.parent.md). Run data paths are under
`/home/tj/Developer/cuteafd/peerswarm.state/work/data/` (wd/).

## Retired at HEAD

HEAD keeps one encoder, MCQ (`quantization/mcq/`), and only what it, verification and publication use. Past quants are
reproduced from their pinned commits in the table below, never from code kept at HEAD. Removed so far:

- #451: the 12 per-family dirs under `quantization/` and the top-level V4.1 K3.25 / FP4PLE / strided-Engram / HQA /
  MC-assembly tools. The Ergo source pass moved to `quantization/mcq/adapters/ergo.py` (#588).
- #985: the Python DeepSeek V4 EXL3 quantizer (`python/cuteafd_runtime/exl3_quantizer.py`, `exl3_experts.py`, the
  `python/tools/qualify/deepseek_v4` calibration and validation tools, the DS4 HF publication tools; rows 19 and 40),
  its generation A/B validator and `exl3_artifact_contract`, the `cuteafd_runtime` package, and
  `quantization/repack_layout.py` (row 1's repack). The MC helpers that used to sit at the top of `quantization/`
  (`mc_package`, `file_layout`, `panel_corpus`, `reply_ref`, `mc_postpublish`, `hub_lfs`, `hub_requirements`) now live
  in `quantization/mcq/`; a pinned commit still has them at their old paths.

## Pinned commits

Annotated tags on origin (`git fetch origin 'refs/tags/repro/*:refs/tags/repro/*'`), created for #451 on the
producing commits that were on no dev ref: the first six on 2026-12-10, each with the table rows it backs as its
message; the two MCQ ones (rows 6 and 22) on 2026-12-11; row 41's on 2026-12-19, when its package was retired (#1007).

| Tag | Commit | Backs rows |
|---|---|---|
| `repro/ergo-exl3-k4-mc-3b68cb88` | 3b68cb88fba376c6db060db221773370b14ee43d | 1 (Ergo-EXL3-K4-MC, final producer) |
| `repro/glm53-flash-k325-mc-pack-6e496fa4` | 6e496fa4fe751f46f99e6df377c8038d8486dc9f | 4 (GLM-5.3-Flash-EXL3-K3.25-MC pack) |
| `repro/glm53-step5-k8-core-6a0a642b` | 6a0a642beec7716b31e12c191a77f34e06f379ab | 3, 17 (GLM-5.3 and Step-5 MC K8 core) |
| `repro/glm53-flash-k8-core-3052a3ff` | 3052a3ff8acc50c75746f437b3bc9af9bdabb42c | 4, 5 (both GLM-5.3-Flash MC K8 core) |
| `repro/kimi-k31-muse-k8-core-d36e13d5` | d36e13d5e7f48ed8b1b486cb01599466681d2363 | 11, 16 (Kimi K3.1 and Muse MC K8 core) |
| `repro/kimi-k31-k2-k6-29e4cae4` | 29e4cae469b622df62bae8ee5cf861133b867895 | 11, 31 (Kimi K3.1 K2/K6 encode) |
| `repro/glm53-flash-k4-mc-fitq-encode-0a6b9d3c` | 0a6b9d3ccfd1f521e62eec347ad862504bcbb123 | 6 (GLM-5.3-Flash-EXL3-K4-MC-FITQ MCQ encode) |
| `repro/ling32-flash-k4-publish-657c5ee5` | 657c5ee59575ddf05e1b4409a65d60b785461c79 | 22 (Ling-3.2-flash-EXL3-K4 MCQ publish) |
| `repro/glm53-flash-fitqp-k325-mc-bb5dbec9` | bb5dbec97a0944254fae0178ad47053c0ea47ee8 | 41 (GLM-5.3-Flash-FITQp-K3.25-MC MCQ encode, verify and publish) |

Every other cuteafd commit in the table is in dev history.

## Stage checkout pins

Read from git objects for every cuteafd commit the table cites: the `third_party/gptqmodel` gitlink and the
`revision` in `third_party/gptqmodel.lock.json` at that commit (equal at every commit listed), and the
`third_party/sparkinfer` gitlink. "Recorded" is the fork pin the snapshot's receipts name for that stage; "n/a" means
the stage records none (assembly, repack and publish receipts do not name a fork pin).

| Row | Stage | cuteafd commit | Reach | GPTQModel gitlink = lock | SparkInfer | Recorded fork pin |
|---|---|---|---|---|---|---|
| 1 | Ergo encode, production | 93f6148acba53a6ddf7c145ba7703e3410d84a30 | dev | 41ef32ac0fe9206dc5e6cca729815931846fe3cc | fc7e7a80 | 41ef32ac |
| 1 | Ergo encode, #305 continuation | 6652fdcee2a14f90b9e1b60c45225ac9bbed0d54 | dev | 36fc91841f9d7564520e9a01dfc13e412edc9389 | c5b5646a | 36fc9184 |
| 1 | Ergo encode, final head-only (producer) | 3b68cb88fba376c6db060db221773370b14ee43d | not on dev; tag repro/ergo-exl3-k4-mc-3b68cb88 | 36fc91841f9d7564520e9a01dfc13e412edc9389 | c5b5646a | 36fc9184 |
| 1 | Ergo #392 layout repack | d1d45720f224299c4b84fa3897f91dddf1fb889c | dev | f671640ce30515831722911869e08363103ca3b2 | a9edf3fd | n/a |
| 2 | ERNIE encode | 9451ee5008439e3929dcf2bd7c9365f4530c3108 | dev | 11a7bd422f40dcaa0222b5b75cc28f3e76b80c35 | e294edcd | 11a7bd42 |
| 3 | GLM-5.3 K4/K6 encode | 42a77405c67631eb21fb2e92d9ade5b9d53397b2 | dev | a196a448fb3f76774c31e02b42523997f05385e3 | a58681f5 | a196a448 |
| 3 | GLM-5.3 K8 core encode | 6a0a642beec7716b31e12c191a77f34e06f379ab | not on dev; tag repro/glm53-step5-k8-core-6a0a642b | 1f920091232cc670ac67c233391d1a771f29f996 | 7a629a4b | 1f920091 (sparkinfer 7a629a4b) |
| 3 | GLM-5.3 MC pack | b32f2b1aa616df3eecb6b12691cbae6348d40638 | dev | 1f920091232cc670ac67c233391d1a771f29f996 | 16c3b58d | n/a |
| 4 | GLM Flash K3.25-MC pack (recorded source_commit) | 6e496fa4fe751f46f99e6df377c8038d8486dc9f | not on dev; tag repro/glm53-flash-k325-mc-pack-6e496fa4 | 1f920091232cc670ac67c233391d1a771f29f996 | 7a629a4b | n/a |
| 4 | GLM Flash K3.25-MC pack, byte-identical tool on dev | 5a4a6e0e4b98b3d7277ab34ead3fbd0689bb2c6c | dev | 1f920091232cc670ac67c233391d1a771f29f996 | 040c2eba | n/a |
| 4 | GLM Flash K4/K6 encode | a39e55fa39ddbac0e4246554f91e989def41c524 | dev | 2108e19583947cd8ce055ef3c48ff1919d9e54e0 | 26a1e507 | 2108e195 |
| 4 | GLM Flash K8 core encode | 3052a3ff8acc50c75746f437b3bc9af9bdabb42c | not on dev; tag repro/glm53-flash-k8-core-3052a3ff | 1f920091232cc670ac67c233391d1a771f29f996 | 7a629a4b | 1f920091 (sparkinfer 7a629a4b) |
| 5 | GLM Flash MC pack | 61d27dfacad4a88c1f4f43068dfcb38960b4e1a5 | dev | 1f920091232cc670ac67c233391d1a771f29f996 | 16c3b58d | n/a |
| 6 | FITQ MCQ encode | 0a6b9d3ccfd1f521e62eec347ad862504bcbb123 | not on dev; tag repro/glm53-flash-k4-mc-fitq-encode-0a6b9d3c | bd81416b5e44d495edf6a5227a938388f2d7f4ab | 32c99937 | bd81416b |
| 6 | FITQ MCQ publish | 463806ca62b585ecb41e23f1797c7c98497aa4fd | dev | 402938d74e1c91eb6fb69b914b5e56c9c0e37f22 | 3885f4c4 | n/a |
| 7 | GLM Flash MUL1 encode | fa06f33b9fcef29bb52b5362115ce49e404d49eb | dev | f7d0ca40783d7ae801f1dc58fe88c9227584643d | e1d168c7 | f7d0ca40 |
| 8 | Hy4 encode | 881e6e4bcf0b946849b54100f9893f8e336c82a3 | dev | 11a7bd422f40dcaa0222b5b75cc28f3e76b80c35 | 496229e9 | 11a7bd42 |
| 9 | Hy4-flash encode | abcde02a94687babc2a427c226758f33606cf45a | dev | 11a7bd422f40dcaa0222b5b75cc28f3e76b80c35 | 42eaceff | 11a7bd42 |
| 10 | Inkling closest dev (not the producer) | 2d3cb926bc9a028bbb9bfd693797f4eb695e60c9 | dev | 5d93c9de5c2caf151cbe26cbb65b5f4fbee5dc98 | 040c2eba | 5d93c9de (the Inkling encode; this commit is not the producer) |
| 11 | Kimi K3.1 K2/K6 encode | 29e4cae469b622df62bae8ee5cf861133b867895 | not on dev; tag repro/kimi-k31-k2-k6-29e4cae4 | 486cfc476ad42046d5382a11ffb8f856d82f4664 | 45f60843 | 486cfc47 |
| 11 | Kimi K3.1 K8 core encode | d36e13d5e7f48ed8b1b486cb01599466681d2363 | not on dev; tag repro/kimi-k31-muse-k8-core-d36e13d5 | 1f920091232cc670ac67c233391d1a771f29f996 | 7a629a4b | 1f920091 (sparkinfer 7a629a4b) |
| 11 | Kimi K3.1 MC pack | 752371b25e592c8b6e5b796265171a3c39e58532 | dev | 1f920091232cc670ac67c233391d1a771f29f996 | 16c3b58d | n/a |
| 13 | Kimi K3 K2 encode | af7528e1b7a75e94af5d7b69e35e0e60837515a6 | dev | cacbdfa219e094958786276bac41ea73614ffbc3 | 92941806 | cacbdfa2 |
| 14 | Kimi K3 Core-K6 encode | b154728997d815f384b24cc4d5a97428be5ae18e | dev | d97ee86801d9315e77ae91de47da061d6e5e6ccf | e88f2d09 | d97ee868 |
| 15 | Mistral encode | e7bb052f97e3d1c5dcfba73355d31428300e4b5c | dev | 2108e19583947cd8ce055ef3c48ff1919d9e54e0 | 71893854 | 2108e195 |
| 15 | Mistral pack | 9e9f10851dbb8bc89df84e8f66417ab27eb1141b | dev | 1f920091232cc670ac67c233391d1a771f29f996 | 16c3b58d | n/a |
| 16 | Muse K4/K6 encode | 4ac29e1e2c7d8f1c4db051981700d310d7a6dd75 | dev | 05689b25ffc8b27401a4291ab2b8a71c43a83151 | 71893854 | 05689b25 |
| 16 | Muse K8 core encode | d36e13d5e7f48ed8b1b486cb01599466681d2363 | not on dev; tag repro/kimi-k31-muse-k8-core-d36e13d5 | 1f920091232cc670ac67c233391d1a771f29f996 | 7a629a4b | 1f920091 (sparkinfer 7a629a4b) |
| 16 | Muse MC pack | 61d27dfacad4a88c1f4f43068dfcb38960b4e1a5 | dev | 1f920091232cc670ac67c233391d1a771f29f996 | 16c3b58d | n/a |
| 17 | Step-5 K4/K6 encode | f43eec6136c0e4484d1d89e11ce6704c0ef84039 | dev | 25dd11c391ce6bf3ceadf8722e8274c3cde7079a | 7d13eb37 | 25dd11c3 |
| 17 | Step-5 K8 core encode | 6a0a642beec7716b31e12c191a77f34e06f379ab | not on dev; tag repro/glm53-step5-k8-core-6a0a642b | 1f920091232cc670ac67c233391d1a771f29f996 | 7a629a4b | 1f920091 (sparkinfer 7a629a4b) |
| 17 | Step-5 MC pack | b32f2b1aa616df3eecb6b12691cbae6348d40638 | dev | 1f920091232cc670ac67c233391d1a771f29f996 | 16c3b58d | n/a |
| 18 | strided_engram tool added (not the producer) | c804d6a465640fe516d23412183f0d631e22c080 | dev | a196a448fb3f76774c31e02b42523997f05385e3 | 25a7cb03 | n/a |
| 22 | Ling MCQ encode | 6ba11ba0cb5349719f8247f37aa6d44b2d9de250 | dev | 402938d74e1c91eb6fb69b914b5e56c9c0e37f22 | 3885f4c4 | 402938d7 |
| 22 | Ling MCQ publish | 657c5ee59575ddf05e1b4409a65d60b785461c79 | not on dev; tag repro/ling32-flash-k4-publish-657c5ee5 | 402938d74e1c91eb6fb69b914b5e56c9c0e37f22 | 5be0bd96 | n/a |
| 32-37 | hqa.py added (not the producer) | d325a18b50369546ceb10cdff844fe0b9938223c | dev | 05689b25ffc8b27401a4291ab2b8a71c43a83151 | 0882c9cc | n/a |
| 41 | FITQp MCQ encode and verify | bb5dbec97a0944254fae0178ad47053c0ea47ee8 | not on dev; tag repro/glm53-flash-fitqp-k325-mc-bb5dbec9 | 72183fd1a60d2cc6764f39a8f929e9bda4da6db5 | 72e78e58 | 72183fd1 |
| 41 | FITQp MCQ publish and post-publish | bb5dbec97a0944254fae0178ad47053c0ea47ee8 | not on dev; tag repro/glm53-flash-fitqp-k325-mc-bb5dbec9 | 72183fd1a60d2cc6764f39a8f929e9bda4da6db5 | 72e78e58 | n/a |

Stages that cite no commit (MTP repairs of rows 3/5/17, row 12's repack, rows 23-25 and 38-40) have no checkout pin;
rows 26-31 inherit the encode rows they are inferred from.

## Table

| # | HF repo@revision (served main) | Pipeline | cuteafd commit | GPTQModel fork pin recorded by the encode (pack/repack/publish pins: see Stage checkout pins) | Calibration panel | Source checkpoint | Receipts |
|---|---|---|---|---|---|---|---|
| 1 | wrldsuksgo2mars/Ergo-EXL3-K4-MC@d3406adb334406347a1360670d5501c3f89fb84d (weights and metadata of 2f920e7ecf3759b894cce2a074237237c92552d8 plus the reply-ref sidecar; see note) | quantization/ergo (+ repack_layout, #392; repack_layout retired by #985, run it from the repack commit) | 3b68cb88fba376c6db060db221773370b14ee43d (final head-only identity, **not on dev**: branch work/codex/ergo192-head-serial-11913). Lineage: 93f6148acba53a6ddf7c145ba7703e3410d84a30 → 6652fdcee2a14f90b9e1b60c45225ac9bbed0d54 → 3b68cb88. Repack: d1d45720f224299c4b84fa3897f91dddf1fb889c | 36fc91841f9d7564520e9a01dfc13e412edc9389 (identities 965344ba/24e3e7b2); first identity 97244b1f used 41ef32ac0fe9206dc5e6cca729815931846fe3cc | v3 | Amazon-FMR/Ergo-bf16@f47e685ec4b5095a0880e05cc514a4026859f9ed | PP, PL, MC, PV, QC, layout-repack.json, ERR, RM; wd/2026/12/02/ergo192, 12/05/ergo192-*, 12/06/ergo192-{enospc-6132,finish-prep-6652fdce,head-oom-6351}, 12/07/quant-layout-392-publish |
| 2 | wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC@09ff8d43b2f40f687082bb4b6e5eb316bc7ee423 | quantization/ernie55_flash | 9451ee5008439e3929dcf2bd7c9365f4530c3108 (dev; until ed30087383e9) | 11a7bd422f40dcaa0222b5b75cc28f3e76b80c35 | v2 | baidu/ERNIE-5.5-Flash-Preview-BF16@33a9925b17506c5ff57accac2b31a6520c951c4e | PP (identity.producer.inputs), PV, MC, QC, ERR, RM; no run dir found in wd |
| 3 | wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC@2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e | quantization/glm5 (core_k6 interleaved K4+K6), K8 core-only, mc_package, mc_repair_original | K4/K6: 42a77405c67631eb21fb2e92d9ade5b9d53397b2 (dev; until a31bf084cd4f). K8: 6a0a642beec7716b31e12c191a77f34e06f379ab (**not on dev**: fix/mc-seed-counting-only). Pack: b32f2b1aa616df3eecb6b12691cbae6348d40638 (dev). MTP repair: not recorded | K4/K6 a196a448fb3f76774c31e02b42523997f05385e3; K8 1f920091232cc670ac67c233391d1a771f29f996 (sparkinfer 7a629a4b0bd5b45deb0976aee7248cfc1b7c0bf4) | v1 | zai-org/GLM-5.3-BF16@9d2398f478cab2de883137db3a36ad2c96205e24 | QP, QP8, PP, PV, MC, MTP, QC, ERR, RM |
| 4 | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC@175fb98fab962a07f9ec77d51c0f7505eb0091b6 | quantization/glmf_k325_mc.py (pack), glm5_flash (K4/K6, K8) | Pack: 6e496fa4fe751f46f99e6df377c8038d8486dc9f (recorded `source_commit`; **not on dev**, tag repro/glm53-flash-k325-mc-pack-6e496fa4; same glmf_k325_mc.py blob as dev 5a4a6e0e4b98b3d7277ab34ead3fbd0689bb2c6c). K4/K6: a39e55fa39ddbac0e4246554f91e989def41c524 (dev; until 9688141ad5b0). K8: 3052a3ff8acc50c75746f437b3bc9af9bdabb42c (**not on dev**: quant/mc-assembly) | K4/K6 2108e19583947cd8ce055ef3c48ff1919d9e54e0; K8 1f920091232cc670ac67c233391d1a771f29f996 (sparkinfer 7a629a4b) | v1 | zai-org/GLM-5.3-Flash-BF16@f9fed3bbc82291073373d67452e9f25317ef7577 | PP, PV, QP, QP8, MC, MTP, ERR, RM |
| 5 | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC@558931fe149f59b49d19b2376a692bd7a12fb8b7 (not in cache; deleted on the Hub 2026-12-29, #1618) | quantization/glm5_flash, mc_package, mc_repair_original | K4/K6: a39e55fa39ddbac0e4246554f91e989def41c524 (dev). K8: 3052a3ff8acc50c75746f437b3bc9af9bdabb42c (**not on dev**). Pack: 61d27dfacad4a88c1f4f43068dfcb38960b4e1a5 (dev). MTP repair: not recorded | K4/K6 2108e19583947cd8ce055ef3c48ff1919d9e54e0; K8 1f920091232cc670ac67c233391d1a771f29f996 (sparkinfer 7a629a4b) | v1 | zai-org/GLM-5.3-Flash-BF16@f9fed3bbc82291073373d67452e9f25317ef7577 | QP, QP8, PP, PV, MC, MTP, QC, ERR, RM |
| 6 | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-FITQ@5b6ffe7e5b847ef64915e95f48fefdecd6d46a6b | **MCQ (quantization/mcq), not affected by #451**; retired 2026-12-19 (#1007: FITQ 1.0 codes, not 2.0) | Encode: 0a6b9d3ccfd1f521e62eec347ad862504bcbb123 (**not on dev**: tag repro/glm53-flash-k4-mc-fitq-encode-0a6b9d3c). Publish: 463806ca62b585ecb41e23f1797c7c98497aa4fd (dev) | bd81416b5e44d495edf6a5227a938388f2d7f4ab | v3 | zai-org/GLM-5.3-Flash-BF16@a5b45eb41df6402735dedc900be14a42e8d5e538 | MC, QC, ERR, RM; item #445. The run receipts (wd/2026/12/08/fitq-quant-445, 12/09/fitq-quant-445) were deleted with the FITQ 1.0 records on 2026-12-19 (#874) |
| 7 | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1@1bca67feffab2747e0e489e571185bc06336ee26 | quantization/glm5_flash/mul1_mc | fa06f33b9fcef29bb52b5362115ce49e404d49eb (dev; until 8da42c8913b6) | f7d0ca40783d7ae801f1dc58fe88c9227584643d | v2 | zai-org/GLM-5.3-Flash-BF16@a5b45eb41df6402735dedc900be14a42e8d5e538 | PP, PV, MC, QC, ERR, RM |
| 8 | wrldsuksgo2mars/Hy4-EXL3-K4-MC@67346c4bdee2d8694606b4b4db9a96442e8667b7 | quantization/hy4 (+ hy4_flash shared) | 881e6e4bcf0b946849b54100f9893f8e336c82a3 (dev; until 16c17dc2214b) | 11a7bd422f40dcaa0222b5b75cc28f3e76b80c35 | v2 | tencent/Hy4@c10c0de5b6f850703fb0a90e65d1c32b558b9167 | PP, PV, MC, QC, ERR, RM; maxq run root `quantization-runs/hy4-k4-mc/production` (per INVENTORY.md) |
| 9 | wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC@cc72179113573d751ed3245e3e58d3640694378d (not in cache; retired 2026-12-26, #1347; removed from local cache, #1621) | quantization/hy4_flash | abcde02a94687babc2a427c226758f33606cf45a (dev; until f75b89e9ae56) | 11a7bd422f40dcaa0222b5b75cc28f3e76b80c35 | v2 | tencent/Hy4-flash@d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959 | PP, PV, MC, QC, ERR, RM |
| 10 | wrldsuksgo2mars/Inkling-2-Small-EXL3-K4-MC@6caa0ba08eb564ddc88b98df06ac73e853cc559e | quantization/inkling2 | not recorded (no commit matches all 10 hashed files; closest dev 2d3cb926bc9a028bbb9bfd693797f4eb695e60c9 differs only in kimi_k3/prepare_corpus.py) | 5d93c9de5c2caf151cbe26cbb65b5f4fbee5dc98 | "standard own-text panel" (card); dataset repo@rev not recorded; PP `corpus_manifest` 99103504e37bcda104fd4414490a257106c00c601777fb0c6c7629ceb1efe169 | thinkingmachines/Inkling-2-Small-MXFP8@3febc62259ee92ea36e2fb6e8303371c4eb3922c | PP (numerical_files, source_files, parent_package), PV, MC, QC, RM |
| 11 | wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC@1455b31b0acc53f36df916864fb541d9f536b3f8 | quantization/kimi_k31 (+ kimi_k3), K8 core-only, mc_package | K2/K6: 29e4cae469b622df62bae8ee5cf861133b867895 (**not on dev**: quant/mc-checkpoints, quant/mc-core-launch, ...). K8: d36e13d5e7f48ed8b1b486cb01599466681d2363 (**not on dev**: quant/mc-checkpoints, quant/mc-glm5-k8, ...). Pack: 752371b25e592c8b6e5b796265171a3c39e58532 (dev) | K2/K6 486cfc476ad42046d5382a11ffb8f856d82f4664; K8 1f920091232cc670ac67c233391d1a771f29f996 (sparkinfer 7a629a4b) | v1 (card tag; revision not in card) | moonshotai/Kimi-K3.1-Pro@6d0a0202956796543364d666ab19c6ad1a494ee1 | QP, QP8, PP, PV, MC, QC, ERR, RM |
| 12 | wrldsuksgo2mars/Kimi-K3.1-Pro-MC-EXLR8-K1P5-PMUL1X-F16@958dfca181066f3e63873bba2b96c2e8b70cb2c2 (not in cache) | Repack scripts in wd/2026/12/06/kimi90-repack-audit (publish-kimi90.py etc.); no quantization/ family dir; no encode | not recorded | n/a (no encode: routed experts from kindlingai/Kimi-K3.1-Pro-exlr8-k1p5@84b2e312cd722750104c1730ec89d468ef56760b, core from row 11) | n/a (inherits row 11 core) | moonshotai/Kimi-K3.1-Pro@6d0a0202956796543364d666ab19c6ad1a494ee1 | PP (old_mc, routed, metadata_compatibility_correction), PV, MC, QC, RM; wd/2026/12/06/kimi90-repack-audit; item #90 |
| 13 | wrldsuksgo2mars/Kimi-K3-EXL3-K2@acba35b61a672561652b16a96fca1be85c1bd875 | quantization/kimi_k3/uniform_k2 | af7528e1b7a75e94af5d7b69e35e0e60837515a6 (dev; until 06f205a571a3) | cacbdfa219e094958786276bac41ea73614ffbc3 | v1 (card tag; revision not in card); corpus_sha256 88444e609e555dbd493b0dcc5f0e6dafd8a659c61b50226c500a600ccd3dbaac | Kimi-K3 @f831ab66814297da540d832a5235f8e904f29d06 (repo id not recorded in QP) | QP, QC, quantization-errors/, RM |
| 14 | wrldsuksgo2mars/Kimi-K3-EXL3-K2-Core-K6@1a28050d2954426a43a3db705e53ca120e5f2b47 (not in cache; only the small files are kept) | quantization/kimi_k3/core_k6 | b154728997d815f384b24cc4d5a97428be5ae18e (dev; until 700f020e7e34); base K2 af7528e1 | d97ee86801d9315e77ae91de47da061d6e5e6ccf (base K2 cacbdfa219e094958786276bac41ea73614ffbc3) | v1@875ff1d3 (card) | base wrldsuksgo2mars/Kimi-K3-EXL3-K2@acba35b61a672561652b16a96fca1be85c1bd875; upstream @f831ab66 | QP, base-k2-quantization-provenance.json, QC, quantization-errors/, RM |
| 15 | wrldsuksgo2mars/Mistral-Large-4-EXL3-K4@9c354cee78cd6feddb057549b8edde6e3b319822 (not in cache; retired 2026-12-26, #1370) | quantization/mistral_large4, mc_package | e7bb052f97e3d1c5dcfba73355d31428300e4b5c (dev; until 9eac1f6d133b). Pack: 9e9f10851dbb8bc89df84e8f66417ab27eb1141b (dev) | 2108e19583947cd8ce055ef3c48ff1919d9e54e0 | v1 (card tag) | mistralai/Mistral-Large-4-1T-A52B@f12dabdc0c1e99e7f7924461a6f308859b05af4d | QP, PP, PV, QC, quantization-errors/, RM |
| 16 | wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-MC@cc5dc2537083177e3f02ea0b2d9dfc179d40425c | quantization/muse_spark, K8 core-only, mc_package | K4/K6: 4ac29e1e2c7d8f1c4db051981700d310d7a6dd75 (dev; until 882c36ce49b5). K8: d36e13d5e7f48ed8b1b486cb01599466681d2363 (**not on dev**). Pack: 61d27dfacad4a88c1f4f43068dfcb38960b4e1a5 (dev) | K4/K6 05689b25ffc8b27401a4291ab2b8a71c43a83151; K8 1f920091232cc670ac67c233391d1a771f29f996 (sparkinfer 7a629a4b) | v1 (card tag) | meta-models/Muse-Spark-Open-816B-A42B@0fb02478b02565b2ce7fc57e6051c91172774ac9 | QP, QP8, PP, PV, MC, QC, ERR, RM; loader fixture rust/crates/cuteafd-loader/tests/fixtures/muse-89998fb1.json |
| 17 | wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC@aedda90d25bd02bb6520bcaf88e06e6c9bc932c4 | quantization/step5, K8 core-only, mc_package, mc_repair_original | K4/K6: f43eec6136c0e4484d1d89e11ce6704c0ef84039 (dev; until 23e6a91b4c19). K8: 6a0a642beec7716b31e12c191a77f34e06f379ab (**not on dev**). Pack: b32f2b1aa616df3eecb6b12691cbae6348d40638 (dev). MTP repair: not recorded | K4/K6 25dd11c391ce6bf3ceadf8722e8274c3cde7079a; K8 1f920091232cc670ac67c233391d1a771f29f996 (sparkinfer 7a629a4b); transformers 62d7ebd7de4938e072b7aaeb881593b79dc56835 | v1 (card) | stepfun-ai/Step-5-Preview-BF16@7734b7ffac118d70d8398bfa3eb0fab007eb45b1 | QP, QP8, PP, PV, MC, MTP, QC, ERR, RM |
| 18 | wrldsuksgo2mars/DeepSeek-V4.1-Flash-1017-StridedPLE@51b3391435c83db9c38e87e114abf7bcfe7fc9c3 (not in cache; deleted on the Hub 2026-12-29, #1618) | quantization/strided_engram.py (byte-preserving repack, no quantization) | not recorded (tool added c804d6a465640fe516d23412183f0d631e22c080; pinned in f6e3dc54375f0e74cc36673b48ff0ea6bbbba7a3, both 2026-10-30) | n/a | n/a | deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170 | RM, config.json `engram_storage` |
| 19 | wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1@7a63f24905223aff19212d65226be708950823ac | Python DS4 EXL3 quantizer (python/cuteafd_runtime/exl3_quantizer.py + python/tools/qualify/deepseek_v4 calibration tools), retired by #985; reproduce from 3e82c0d39782d5b623b2b3b029f4bb910b44a4bf; **not a #451 dir** | not recorded | not recorded | not recorded (card: frozen 1,426-prompt corpus) | deepseek-ai/DeepSeek-V4-Pro-0813 (revision not recorded) | RM, QC (format only) |
| 20 | wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1@73a050c27b8c488c65acd6d1c74e45ff02be5fab | External: qflashrt (schema qflashrt.exl3-release.v1); **not affected** | not recorded (run identity d8413370b3e143a6925d73f5ff441eee9d832506ba1ff66f360b0362219f7bae) | 339cccf0c4b62440b572440a7d06608ed9e4a165 (card) | not recorded (card links qflashrt docs/quantization-run.md) | Qwen/Qwen3.8-Flash-Next@de4b8e4d43b917e7706784d8bb445c9af86a3540 | release-manifest.json, QC (ds4rt_error_ledger), RM |
| 21 | wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1@888306bd3996d6317758c07df50622829259ad17 (not in cache; retired 2026-12-27, #1484) | External: qflashrt hybrid (qflashrt.exl3-hybrid-release.v1); **not affected** | not recorded | inherits row 20 | inherits row 20 | EXL3 from row 20 @73a050c2; PLE from nvidia/Qwen3.8-Flash-Next-NVFP4@2061e0b0c5d92bdf7c8fbd4241bbc2af239d7e2d | hybrid-provenance.json, release-manifest.json, QC, RM |
| 22 | wrldsuksgo2mars/Ling-3.2-flash-EXL3-K4@42ac67f206ce5d42d7228a98d195261589b87b2c (deleted on Hub 2026-12-29; engine support removed #1620) | **MCQ (adapter ling3, plain MUL1 K4), not affected by #451** | Encode: 6ba11ba0cb5349719f8247f37aa6d44b2d9de250 (dev). Publish: 657c5ee59575ddf05e1b4409a65d60b785461c79 (merge #332 publisher; **not on dev** as this sha: tag repro/ling32-flash-k4-publish-657c5ee5) | 402938d74e1c91eb6fb69b914b5e56c9c0e37f22 | v3 | inclusionAI/Ling-3.2-flash@e3042e5f03c61d012b1574a0956bb03b16f464fc | QC (cuteafd-mcq-v1), ERR, RM; wd/2026/12/09/ling3-mcq-adapter-500/kit; kakapo run root work/scratch/ling3-500/full; item #501 |
| 23 | wrldsuksgo2mars/GLM-5.3-EXL3-K4-v1@47af23347db743b4666d952e2eb48f2b01c3fede (not in cache; last pinned rev in dev) | Predates cuteafd (glmrt era); retired 2026-11-13 | not recorded | not recorded | not recorded | zai-org/GLM-5.3 (not recorded) | not in cache; first cited in cuteafd d58218a950d77aca72688c40cbe07affaab1b309 |
| 24 | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-v1@0490d2f708b12145f6516555ab066aaeb401cd21 (not in cache) | Predates cuteafd (glmrt era) | not recorded | not recorded | not recorded | not recorded | not in cache; first cited in 8f72ed712f0eb4c1e706e792affe6b934ab5f695 |
| 25 | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8@d31ebc921f1f098b4a56d37aaccb3cdef4096184 (not in cache) | glm5_flash era (pipeline not recorded); its experts were reused by row 4 (`expert_revision`) | not recorded | not recorded | not recorded | zai-org/GLM-5.3-Flash-BF16 (rev not recorded) | not in cache; first cited in 895663b52eaa77f2cacd25177854749399b111fa |
| 26 | wrldsuksgo2mars/GLM-5.3-EXL3-K4-Core-K6@5a4e83a09a11f3145332ed632d28a9894ea88225 (not in cache) | quantization/glm5 core_k6 | inferred 42a77405c67631eb21fb2e92d9ade5b9d53397b2 (= row 3 K4/K6 stage) | inferred a196a448fb3f76774c31e02b42523997f05385e3 | v1 | zai-org/GLM-5.3-BF16@9d2398f478cab2de883137db3a36ad2c96205e24 | not in cache; row 3 PP `parent_revision` |
| 27 | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6@5d3fffe1df9c4a109bbbdafb60dc19df9fac019d (not in cache) | quantization/glm5_flash core_k6 | inferred a39e55fa39ddbac0e4246554f91e989def41c524 (= row 5 K4/K6) | inferred 2108e19583947cd8ce055ef3c48ff1919d9e54e0 | v1 | zai-org/GLM-5.3-Flash-BF16@f9fed3bbc82291073373d67452e9f25317ef7577 | not in cache; row 5 PP `parent_revision` |
| 28 | wrldsuksgo2mars/Mistral-Large-4-EXL3-K4-Core-K6@03c80aebaa483d55760703ae5bc0c9734c9d67d6 (not in cache) | quantization/mistral_large4 | inferred e7bb052f97e3d1c5dcfba73355d31428300e4b5c (= row 15) | inferred 2108e19583947cd8ce055ef3c48ff1919d9e54e0 | v1 | mistralai/Mistral-Large-4-1T-A52B@f12dabdc0c1e99e7f7924461a6f308859b05af4d | not in cache; row 15 PP `parent_revision` |
| 29 | wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-Core-K6@89998fb177acd9a862ac8bd4fb79bfd50e940c97 (not in cache) | quantization/muse_spark | inferred 4ac29e1e2c7d8f1c4db051981700d310d7a6dd75 (= row 16 K4/K6) | inferred 05689b25ffc8b27401a4291ab2b8a71c43a83151 | v1 | meta-models/Muse-Spark-Open-816B-A42B@0fb02478b02565b2ce7fc57e6051c91172774ac9 | not in cache; row 16 PP `parent_revision`; loader fixture muse-89998fb1.json (code hashes) |
| 30 | wrldsuksgo2mars/Step-5-Preview-EXL3-K4-Core-K6@83d47a384eabc07ea6fcfaac4779b0e5f013ce89 (not in cache) | quantization/step5 | inferred f43eec6136c0e4484d1d89e11ce6704c0ef84039 (= row 17 K4/K6) | inferred 25dd11c391ce6bf3ceadf8722e8274c3cde7079a | v1 | stepfun-ai/Step-5-Preview-BF16@7734b7ffac118d70d8398bfa3eb0fab007eb45b1 | not in cache; row 17 PP `parent_revision` |
| 31 | wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-Core-K6 (revision not recorded; possibly 5c9ce425432e07a32ce468e0bbf7ad6a2269148f) | quantization/kimi_k31/k2_core_k6 | inferred 29e4cae469b622df62bae8ee5cf861133b867895 (= row 11 K2/K6; not on dev) | inferred 486cfc476ad42046d5382a11ffb8f856d82f4664 | v1 | moonshotai/Kimi-K3.1-Pro@6d0a0202956796543364d666ab19c6ad1a494ee1 | not in cache; row 11 PP `parent_revision` = 5c9ce425 |
| 32 | wrldsuksgo2mars/GLM-5.3-EXL3-K4-Core-K6-HQA@354226e187c9f6c318a633aeee3a1bb327ae11f7 (not in cache) | quantization/hqa.py repack of row 26 | not recorded (hqa.py added d325a18b50369546ceb10cdff844fe0b9938223c, 2026-11-06) | n/a (inherits row 26) | inherits row 26 | row 26 | not in cache |
| 33 | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6-HQA@e0ecc3d55d117e656a03d5790521cad0c4fcb624 (not in cache) | quantization/hqa.py repack of row 27 | not recorded (tool d325a18b) | n/a (inherits row 27) | inherits row 27 | row 27 | not in cache |
| 34 | wrldsuksgo2mars/Kimi-K3-EXL3-K2-Core-K6-HQA@46b802d31c737bc64b4251ad158b9b3ffc4e04f6 (not in cache) | quantization/hqa.py repack of row 14 | not recorded (tool d325a18b) | n/a (inherits row 14) | inherits row 14 | row 14 | not in cache |
| 35 | wrldsuksgo2mars/Mistral-Large-4-EXL3-K4-Core-K6-HQA@080757045cd2b9c0a65505c61a16aa90d118e35e (not in cache) | quantization/hqa.py repack of row 28 | not recorded (tool d325a18b) | n/a (inherits row 28) | inherits row 28 | row 28 | not in cache |
| 36 | wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-Core-K6-HQA@12065621f67bb2a8baa67af90877cc99e8bf81fc (not in cache) | quantization/hqa.py repack of row 29 | not recorded (tool d325a18b) | n/a (inherits row 29) | inherits row 29 | row 29 | not in cache |
| 37 | wrldsuksgo2mars/Step-5-Preview-EXL3-K4-Core-K6-HQA@61f9275e7f604cb11a5ae9a64a07ff1c600174b7 (not in cache) | quantization/hqa.py repack of row 30 | not recorded (tool d325a18b) | n/a (inherits row 30) | inherits row 30 | row 30 | not in cache |
| 38 | wrldsuksgo2mars/DeepSeek-V4.1-EXL3-K3.25-v1@cfd4ca1d1934a8e81dd2d7515598d4ce288e8b88 (orig 076c0dcf88436e1d6f69ca50f3557c307439f2ef; not in cache) | Top-level V4.1 K3.25 tools (launch_quantization.py, coordinator, exl3_worker, ...; quantization/V41_K325.md) | not recorded (predates cuteafd: imported with ds41rt 3067d06 at 4cd2389d0e2b93e6adb656631324bcad163876f1) | not recorded | not recorded | deepseek-ai/DeepSeek-V4.1 (rev not recorded) | not in cache; V41_K325.md names run root `peerswarm.state/caches/quantization/deepseek-v41-exl3-k325-v1` (absent on raptor) |
| 39 | wrldsuksgo2mars/DeepSeek-V4.1-EXL3-K3.25-FP4PLE-v1@04cada4d3f38584f069e0a7debc53720832d738e (not in cache) | quantization/fp4ple.py (FP4PLE_PLAN.md) on base row 38 | not recorded (predates cuteafd; same import 4cd2389d) | not recorded | inherits row 38 | base wrldsuksgo2mars/DeepSeek-V4.1-EXL3-K3.25-v1@cfd4ca1d1934a8e81dd2d7515598d4ce288e8b88 | not in cache; FP4PLE_PLAN.md |
| 40 | wrldsuksgo2mars/DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1@68eaca43e99bfbfd697a5559c7796b983deb38f8 (not in cache; rev from python/tools/qualify/deepseek_v4/validate_ds4_staged_snapshot.py:17) | Python DS4 EXL3 quantizer (python/cuteafd_runtime/exl3_quantizer.py + python/tools/qualify/deepseek_v4 calibration tools), retired by #985; reproduce from 3e82c0d39782d5b623b2b3b029f4bb910b44a4bf; **not a #451 dir** | not recorded | not recorded | not recorded | deepseek-ai/DeepSeek-V4-Flash-0731 (rev not recorded) | not in cache |
| 41 | wrldsuksgo2mars/GLM-5.3-Flash-FITQp-K3.25-MC@0856f5a143c16bead0c8a9f048ce151c609de9dc | **MCQ (quantization/mcq), not affected by #451**; one encode with routed experts at 3 and 4 bits, 3.25 bits in every routed layer; retired 2026-12-19 (#1007: q3k3 experts, not FITQ 2.0) | Encode, verify and publish: bb5dbec97a0944254fae0178ad47053c0ea47ee8 (recorded `tool.commit`, `tool.dirty` false; **not on dev**: tag repro/glm53-flash-fitqp-k325-mc-bb5dbec9, also on origin branch work/claude/mcq-two-blends) | 72183fd1a60d2cc6764f39a8f929e9bda4da6db5 | v3 | zai-org/GLM-5.3-Flash-BF16@a5b45eb41df6402735dedc900be14a42e8d5e538 | MC, QC (run record sha256 9f22ba35248deffd), ERR, RM; staged as GLM-5.3-Flash-FITQp-K3-4M3P25-MC before naming. The maxq run root (work/scratch/glmf325) and its release record (work/data/mcq-releases/GLM-5.3-Flash-FITQp-K3-4M3P25-MC) were deleted on 2026-12-19 (#874) |

## Per-row notes

- **1 Ergo.**
  - The served main d3406adb334406347a1360670d5501c3f89fb84d (2026-12-11, item #573) is 2f920e7e plus two files: the new reply-ref-00001-of-00001.safetensors (sha256 844b46e3dcfefb99f8fa943a82debb0c70936e69b7b4a850d30d26ff2f6e43cd) and cuteafd-mc.json with the added top-level `reply_ref` entry. `reply_ref.py attach` made them from the family store's sidecar for Amazon-FMR/Ergo-bf16@f47e685e (producer c87e062f27c48cb4adf2a4fb13616fe10c6e3b93, panel v3 e3ac6ee6, 1,986,224 tokens). Every other file keeps its 2f920e7e identity. Receipts: wd/2026/12/11/ergo-exl3-reply-ref-573/receipts.
  - 2f920e7e is a metadata revision after the #392 repack (34925ed0b7a8b2ee10aa3fc616c9bf8073647bd9, made by `repack_layout.py` at dev d1d45720). Its layout-repack.json is byte-identical to wd/2026/12/07/quant-layout-392-publish/layout-repack.json. The first publication was 6e3bb570c8b09c54077ebc34bf1661b2cd6f3608 (item #192). Who produced the 2f920e7e metadata commit is not recorded; dev pinned it in c1adb181c116. The repack commit d1d45720 carries fork f671640c, not the encode's 36fc9184; the repack copies tensor bytes and records no fork pin.
  - The PL transitions hold the cuteafd heads 93f6148a → 6652fdce → 3b68cb88, matching item #192: production at 93f6148a with fork 41ef32ac, the #305 continuation at 6652fdce with fork 36fc9184, and the head-only serial fix at 3b68cb88. All 47 hashed files of the active identity match at 3b68cb88. On dev, the closest tree still differs in ergo/lineage.py and ergo/production_core.py.
  - Ergo's reply-reference source pass moved to `quantization/mcq/adapters/ergo.py` (#588); the legacy `ergo.source_pass` closure is deleted (last on dev at bb40f9b2e9).
- **2 ERNIE.** `producer.inputs.reference_revision` 082cd5158471e3028b88e391e9d1a2fa9364b812 is a cuteafd commit (Python reference, archive/codex/* branches only), not the producer. No ERNIE quant run dir was found under wd; the quant predates 2026-11-29.
- **3/5/17 MTP repair.** The MTP receipt binds the parent revisions (c39486376dee84e5faa4904e014e07d7b6e76405, 91a8dbc9c12e790c65aa1a38c6aede6a3e23a77d, 4483a4bd874e8c360aec486ea72bd31d1ad7a247) and the source. It records no tool hash or commit. The tool, `quantization/mc_repair_original.py`, first landed in 17fe65ec51ae41345480411ffbeb3dbd0b5051e2 (2026-11-16).
- **3/4/5/11/16/17 K8 stage.**
  - The K8 encodes record `sparkinfer_commit` 7a629a4b. Dev commits with identical cuteafd files and fork carry a different sparkinfer pin (040c2eba / 16c3b58d). So the exact K8 trees exist only on side branches (fix/mc-seed-counting-only, quant/mc-assembly, quant/mc-checkpoints, quant/mc-glm5-k8); the `repro/` tags on 6a0a642b, 3052a3ff and d36e13d5 keep them reachable whatever happens to those branches.
  - Muse K8 also hashes third_party/sparkinfer/tests/_reference/native_trellis.py. That file is covered by the sparkinfer pin.
- **4 GLM Flash K3.25-MC.**
  - `source_commit` 6e496fa4 is recorded in PP/PV. It was on no branch; it is now reachable through the tag `repro/glm53-flash-k325-mc-pack-6e496fa4`. Dev 5a4a6e0e (2026-11-14, same commit message) holds a byte-identical `glmf_k325_mc.py` with the same GPTQModel pin (its SparkInfer pin differs: 040c2eba vs 7a629a4b).
  - Experts come from GLM-5.3-Flash-EXL3-K3.25-Core-FP8@d31ebc92 (`expert_revision`). Parent is GLM-5.3-Flash-EXL3-K4-MC@91a8dbc9.
  - The local snapshot of main 175fb98f is complete since 2026-12-11 (quantize_config*.json and the tokenizer files were fetched into the partial cache). Dev example configs and release-smoke entries pin 175fb98f since item #635. The older revision 83da6981e57e110fd1ba166e0a989c411e4289b6 was pruned from SparkNest; the published K3.25 MC cards up to 2026-12-05 were measured on it.
- **4/5 GLM Flash source.**
  - The K4/K6 identity binds source revision f9fed3bb. MTP `source_alias_proof` shows it is the same bytes as cache revision a5b45eb41df6402735dedc900be14a42e8d5e538, which rows 6/7 use.
  - A blob-only scan first returned 3592a03d48ec for K4/K6. That commit carries fork a196a448, not the recorded 2108e195. a39e55fa is the first dev commit that has both the hashes and the 2108e195 pin.
- **8 Hy4.** A blob scan alone missed `hy4_flash/run.py`, because its blob arrived through a merge. A full-tree check at 881e6e4b matches all 32 files plus the fork.
- **10 Inkling.**
  - The fork pin is recorded (PP `identity.fork`, QC). The cuteafd commit cannot be pinned: no commit on any ref matches all 10 `numerical_files`. Dev 2d3cb926 (fork 5d93c9de) differs only in `quantization/kimi_k3/prepare_corpus.py`. The run was probably from a dirty or unpushed tree.
  - Calibration is "the standard own-text panel" per the card; no dataset repo@rev is recorded. PP `corpus_manifest` is 99103504e37bcda104fd4414490a257106c00c601777fb0c6c7629ceb1efe169.
- **11/31 Kimi K3.1.** The MC parent 5c9ce425 does not appear anywhere in dev or in the cards. `mc_publish.py:58` defaults the K3.1 parent name to Kimi-K3.1-Pro-EXL3-K2-Core-K6, so row 31's revision is unverified. The card's cuteafd `d303a55dc` is a serving-gate check, not the producer.
- **12 EXLR8.** A repack with no encode. The earlier public revision 9368e3642a7f2d5517cccc4db29bf58d41919697 was superseded by the metadata correction 958dfca1 (item #90). It does not use the legacy family dirs.
- **13/14 Kimi K3.** QP has no `source_repo`; the source is recorded only as revision f831ab66. The K2 card names the v1 panel without a revision. Row 14's card pins 875ff1d3, and the cache has only that v1 revision.
- **15 Mistral.** `k8_receipt_sha256` is null (no K8 view). QP is the parent Core-K6's (`parent_revision` 03c80aeb). The encode ran at fork 2108e195; the pack commit 9e9f1085 carries fork 1f920091 (gitlink and lock), which the pack stage does not record.
- **19/40 DeepSeek K2-calibrated, 20/21 Qwen3.8.** Produced outside the cuteafd `quantization/` tree, so #451 does not affect them. 19/40 came from the Python DS4 EXL3 quantizer, retired by #985: reproduce from 3e82c0d39782d5b623b2b3b029f4bb910b44a4bf. 20/21 came from qflashrt. They are listed for completeness.
- **23-25, 38, 39.** Produced before or at the 2026-09-28 cuteafd import, with no provenance files in cuteafd. Revisions are the ones pinned in dev configs and docs.
- **26-31.** No snapshot in cache. Pins are inferred: each Core-K6 is the `parent_revision` of the cached MC package, whose QP describes the K4/K6 encode it inherited. Not independently verified.
- **32-37 HQA.** Repackaged by quantization/hqa.py (added at d325a18b; no longer in the dev tree). Producing commits are not recorded.
- **Referenced only in code or tests, no publication evidence found:** DeepSeek-V4.1-Flash-EXL3-K3.25-v1 (rust cuteafd-bench fidelity_dataset.rs:1893), DeepSeek-V4-Pro-EXL3-K2-Core-K6 (scripts/tests/launcher_sandbox.py:351), DeepSeek-V4-Flash-0731-NVFP4-v1 (fidelity_cli.rs:1599). Revision, commit and fork are not recorded for any of them.
- **Panel datasets** (cache): v1 875ff1d3 (refs/main), v2 54683731 (refs/keep/quant-panel-v2 only), v3 e3ac6ee6 (snapshot only, no ref).
