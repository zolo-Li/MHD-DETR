# Third-party sources and attribution

This package reorganizes the user's supplied modified RT-DETR implementation. It is not a claim that the detector framework or all network blocks were newly invented for this study.

- **Ultralytics**: the provided runtime reports version 8.0.201. Applicable source headers identify AGPL-3.0. The adapted runtime is in `third_party/ultralytics/`; its original license notices are preserved. A copy of the AGPL-3.0 license is provided in `LICENSE-AGPL-3.0.txt`. Upstream: https://github.com/ultralytics/ultralytics.
- **RT-DETR**: the detection-transformer architecture, decoder and loss are based on the RT-DETR implementation supplied in the archive. Original RT-DETR paper: https://arxiv.org/abs/2304.08069.
- **RMT / Manhattan Self-Attention**: `mhd_detr/nn/mdanet.py` is the provided RMT backbone implementation, used as the basis for the study's MDANet. Preserve credit to the original RMT authors.
- **HiLo**: `mhd_detr/nn/hilo_aifi.py` includes the provided implementation of HiLo attention and its encoder integration. The original code links to https://arxiv.org/abs/2205.13213 (Pan et al.).
- **DRFD**: `mhd_detr/nn/drfd.py` contains the supplied Cut and DRFD classes extracted from the modified backend. Verify the original upstream repository and license in the manuscript/source provenance before publication.
- The original model YAMLs acknowledge Bilibili 魔鬼面具; these comments have been kept where present.
- The supplied BoT-SORT configuration and tracker implementation are carried over as runtime dependencies, not represented as newly developed tracking algorithms.

The old module import paths in `third_party/ultralytics/nn/backbone/rmt.py` and `nn/extra_modules/` re-export the relocated components so trusted legacy checkpoint objects can resolve their classes.

The archive supplied no top-level project license or definitive full third-party provenance list. The AGPL-3.0 copy covers the explicitly AGPL-marked code; this notice does not grant redistribution rights for any third-party code, data, or weights not already licensed. The authors should verify all applicable upstream notices, grant a compatible license for their own contributions where appropriate, and confirm permission to redistribute the video, weights and datasets before making a public repository.
