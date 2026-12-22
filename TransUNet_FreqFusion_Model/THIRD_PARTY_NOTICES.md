# Third-party source notices

This package contains adapted TransUNet network code and a fixed training recipe.
The root LICENSE reproduces the supplied/upstream TransUNet Apache-2.0 text;
component attribution and additional license texts are listed below. This file
records existing upstream terms and does not assign a new license to unrelated
user-authored materials.

| Component | Source | License text |
| --- | --- | --- |
| TransUNet network/configuration code | https://github.com/Beckschen/TransUNet | `licenses/TransUNet-Apache-2.0.txt` (Apache-2.0) |
| Augmentation and Dice recipe reference | https://github.com/RiverNA/Lightweight-Cross-Attention-based-HookNet | `licenses/LightHookNet-MIT.txt` (MIT; Copyright (c) 2025 RiverNA) |
| FreqFusion and local-similarity sampler | https://github.com/Linwei-Chen/FreqFusion | `licenses/FreqFusion-Apache-2.0.txt` (Apache-2.0; Copyright 2024 Linwei Chen) |

Final DIADS scoring uses the original Silvia Zottin SAM/ICDAR 2024 evaluator
as an external tool. The custom final scorer is not bundled. The official source
and integration instructions are documented in README.md. Internal validation
and page-reconstruction code remains part of this package.

Installed Python dependencies retain their respective package licenses. The
optional MMCV backend is not vendored or installed by these launchers; the
supplied PyTorch CARAFE fallback remains available. Data and pretrained weights
are obtained separately from their owners. No dataset or trained checkpoint is
included in this code archive.

UPSTREAM.json records source blob IDs, recipe provenance and the packaged
FreqFusion hash where relevant. Source headers identify adapted files.
