# Mars-TRN Artifact Manifest (integrity checksums)

Integrity checksums (MD5 + SHA-256) for all binary artifacts (model checkpoints, SPICE kernels,
DTMs) produced/used by the program. Code artifacts are version-controlled under git; these are the
large binaries that are not. Verify with `md5sum -c` / `sha256sum -c`. Generated on the DGX
(`/mnt/mars-trn`); the production FM is `fm_mars_dinov2_descent_step1500_RC.pt` (sha256 fd6fe4fa…),
the released weights are `mars_fm_vitl_descent_v1.pt` (sha256 b42dc513…).

```
# MARS-TRN ARTIFACT CHECKSUMS (generated 2026-10-24T23:44:15Z)

## checkpoints (md5  sha256  bytes  file)
f45d7d04893ffa666f7364397d43a7fe  957de497e0f63dde0eed9d6f5263f04e1538413884ff702d489c59b5f934e703  2809297  checkpoints/fine_crater_head_ctx.pt
45b5230881a386bebc9c58187a5d6481  ccc71c40eb7a9773ff778d6f728d32cf9326b0d37fbd6f7c480266dbaa9635f3  2809427  checkpoints/fine_crater_head_hirise.pt
094170b5e429d339cbac6b83885cff97  3de62abb86944207923f928241522d906ed4cd3c46f13e7fb762411ed1b0268f  4914672165  checkpoints/fm_clay_vitl_dino.pt
458b426baba70bd84c98c1779cfb8d34  cd129e544591901de0794b4ebb81e6066ac86fe194dca7dce9312c92bf7cd0ba  5000924487  checkpoints/fm_clay_vitl_dinov2_descent.pt
3c8718f969f9f1aa0cf5876b9e975d9b  090a13292ff7bea5d13b3130dc07b98f99c2792a3d526fe197fde6904c3a7e77  4950590907  checkpoints/fm_clay_vitl_dinov2_descent_s1000.pt
336f4b777543f22e5e52d83e5a7d5767  a6844873a7f0734a3e6f689caad3c9e9fd215d1b01a77b4a8a43ffaea1e34edf  5000924487  checkpoints/fm_clay_vitl_dinov2_descent_s1500.pt
837eadd2bcf99713de30148a059cb3b4  a1f3f284b2190b9fbc1f45ecb835c964c4bf0396b05259f3e5dbc65e3ef3934d  5000924487  checkpoints/fm_clay_vitl_dinov2_descent_s2000.pt
2d6910199dafa14cf88635382d0c6029  cb91ba067d7d9c5d6f8ceb74ac77c682a526bfc62bcef8c0214437f3920a9c9e  5000924487  checkpoints/fm_clay_vitl_dinov2_descent_s2500.pt
23b21416009aff23f5bab666fd711c5b  456270cb51fb2d5daa2095f7cfa7381e589d7e43f422c80db5fd1abdf60b493f  5000924487  checkpoints/fm_clay_vitl_dinov2_descent_s3000.pt
e49ef95dbe2dc5fbeef4928352e38f09  17db5fc3bc553e2b03730dd4f56797c016c47f459224a20dcc66d2bbe9ba98b0  5000924487  checkpoints/fm_clay_vitl_dinov2_descent_s3500.pt
458b426baba70bd84c98c1779cfb8d34  cd129e544591901de0794b4ebb81e6066ac86fe194dca7dce9312c92bf7cd0ba  5000924487  checkpoints/fm_clay_vitl_dinov2_descent_s4000.pt
c198a70ffd5e54b5c03c4a74de4f3d20  96dd8adaef16378da538a52ee8d50f67fd23e57650f5b6bf563f68457cc2db5b  4950590907  checkpoints/fm_clay_vitl_dinov2_descent_s500.pt
b4ae8f3d57e688171b4635965427db45  af4070c5eafd6f56261b5b64be8a5a7716aac8bad3222309c852ffee75954cf7  5000919084  checkpoints/fm_clay_vitl_dinov2_ibot.pt
a9a723740bdfb87ca47211703cb79402  d819648cc0769069bff86e6c06e54a20699cca7759c31271d14b674cec585c89  4950585522  checkpoints/fm_clay_vitl_dinov2_ibot_s1000.pt
b4ae8f3d57e688171b4635965427db45  af4070c5eafd6f56261b5b64be8a5a7716aac8bad3222309c852ffee75954cf7  5000919084  checkpoints/fm_clay_vitl_dinov2_ibot_s1500.pt
d6f30c5178676ace7f54b33354082692  8d96056bd3a62a09d05adeed1655998ce0fd2b37651265ebb6f4b7a820a49d64  4952530571  checkpoints/fm_clay_vitl_dinov2.pt
a41ae399d255718333a12cdc87dfa54f  cd086e934de2545e5589170fc0663667349baac94ede8b92ebb9063c9987548e  3873216411  checkpoints/fm_clay_vitl_mae.pt
2ea03d41cfe079a519f071974365b820  5beb84a48355024f430a657d44c7e7f1de71286dd528b6730e071f51a868f410  89417800  checkpoints/fm_mae_vit_s.pt
d6f30c5178676ace7f54b33354082692  8d96056bd3a62a09d05adeed1655998ce0fd2b37651265ebb6f4b7a820a49d64  4952530571  checkpoints/fm_mars_dinov2core_step1500_beatsCLAY.pt
9caff201abe4d72a35bd5b05c06d9b6b  fd6fe4fa0559ebfb45c7c8990f75b36ff08071f5b2dd7b2ac0c264a607e43e7f  5000924487  checkpoints/fm_mars_dinov2_descent_step1500_RC.pt
b4ae8f3d57e688171b4635965427db45  af4070c5eafd6f56261b5b64be8a5a7716aac8bad3222309c852ffee75954cf7  5000919084  checkpoints/fm_mars_dinov2_ibot_step1500_geoboost.pt
821f90814e26ef48e24a82e46fc0f99a  345dbf3329d995716f6af5f27ed9604847aaf3646ab8ee08403cdaaa2a019685  4914668325  checkpoints/fm_mars_dino_vitl_step8k_r100.pt
7646bf85bd996a278542503c1cd75cf4  d4444cd82b1169a83efb631e4ea3ee6acd69b9a74e60573dd382482d8686a047  5000910079  checkpoints/fm_mars_hirise_tier.pt
c46760afd7a55a16b07597b67b8d316b  66f5b6a6da4a751e5ae810dfe124396126aa5327c9aabdc586ef730e9f2de831  4950576547  checkpoints/fm_mars_hirise_tier_s1000.pt
7646bf85bd996a278542503c1cd75cf4  d4444cd82b1169a83efb631e4ea3ee6acd69b9a74e60573dd382482d8686a047  5000910079  checkpoints/fm_mars_hirise_tier_s1500.pt
52392d87a0cdc5b3fe0a6ead37336f69  af29a7fb37203419a41b79f93c622a6563c7110b80778b5d555e13a4b00bf49a  4950576547  checkpoints/fm_mars_hirise_tier_s500.pt
ce99350a49621f3044773e0817dace46  e57f5438766541c93a88815cbd72d915b2e404eb4096754949501b376a7e56c1  1242669963  checkpoints/fm_vitb_mae.pt
97e0ab92af5288e65b6d5c29e3167268  b42dc5137e45d22625cb0e76be813edeb3d918581fe3417c475b13c4e0ab82a0  1217591009  checkpoints/mars_fm_vitl_descent_v1.pt

## spice kernels
25a2fff30b0dedb4d76c06727b1895b1  5257  spice/naif0012.tls
be15c8e98e8e10d013ca2be3ca7a219d  79886  spice/m2020_168_sclkscet_refit_v16.tsc
da153641f7346bd5b6a1226778e0d51b  126143  spice/pck00010.tpc
85aca63b8c4632f26c05252785ff4100  142335  spice/m2020_v04.tf
f657130f0dbd087d071e995d15999b0d  21807104  spice/de438s.bsp
36c6b5e595ff9c0c809d3590611bb4cf  10821632  spice/m2020_edl_v01.bsp
b602a24b43e05bd3111244e8ceb89c40  54272  spice/m2020_struct_v01.bsp

## DTMs
```

## DTMs (corpus/raw/trn_dtm) — REMOVED from the OWC by a co-tenant cleanup (~2026-10-24, to free
## space for the 245GB cdf-bench project). Re-downloadable from the public UCLA/GALE Mars DEM Archive
## (PDS DOI 10.17189/ervc-mr85); new copies will have their own checksums.
3492c2d46211fec19a4495587c10c0b6  44c3819caa33922b06f7a8228534d1e32ab4087aca85144136d825c371c747d8  1839545409  trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif [RESTORED from USGS 2026-10-25, byte-identical]
154e22506915db74203aecec1fea89fd  7358523457  trn_dtm/JEZ_hirise_soc_006_orthoMosaic_25cm.tif [25cm HiRISE ortho, same Eqc CRS as DTM; albedo texture for renderer v1.3]
LVS frames restored: 86

## scripts + results (md5)
66af58b604375f760986ae5737545b90  scripts/montecarlo_edl.py            [Monte-Carlo EDL dispersion campaign]
e87d2ba66fd46c2879bc787268eb54fb  scripts/render_dtm_hirise_albedo.py  [renderer v1.4: 25cm HiRISE-ortho albedo + torch sun cast-shadows]
35375f858f1699fb838a4f9d022e6898  scripts/render_hazard_scene.py       [3D hazard scene: procedural rocks + shadows -> HDA (97.7% recall)]
a0bd711d7b2cef07b86827b3bd94b095  scripts/demo_navigation.py           [demo: ESKF correcting itself -> navigation_demo.mp4]
f53e9e844afa7e2901d7817a45eeb2f8  scripts/demo_descent_flythrough.py   [demo: render vs real LVS flythrough -> descent_flythrough.mp4]
151b2baa5b4b5e3907b1743a59149f57  scripts/demo_montecarlo_ellipse.py   [demo: 1000-trial landing ellipse -> montecarlo_ellipse.png]
5ea32f53cb754ea4227ea0657d9f2a34  scripts/demo_embedding_match.py      [demo: FM embedding match = how the fix is computed -> embedding_match.mp4]
bb457a431a62af17bb5d7992e8adc125  results/montecarlo_edl_1000.txt      [1000-trial campaign result, 98.8% success]
