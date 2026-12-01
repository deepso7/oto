# Third-party notices

Oto ships only first-party models (Oto-1 and Oto-1 Lite) running on Oto's own pure-Rust DSP
kernel (`crates/oto-dsp/src/oto1`, zero external runtime dependencies). Where a software
component is offered under a choice of licenses, Oto uses it under the MIT license; the
Apache License 2.0 text is in `LICENSE-APACHE` next to this file. Training corpora carry
their own licenses as listed below.

A machine-readable list of the models, with pinned versions, SHA-256 hashes and whether each
may ship in a release, is in `MODELS.toml` at the root of the source repository.

## Oto-1 & Oto-1 Lite (Clean & Isolate model weights)

- Source: first-party. Trained by the Oto project and run on Oto's own pure-Rust kernel
  (`crates/oto-dsp/src/oto1`):
  - Oto-1 Clean (`crates/oto-dsp/models/oto1_clean.otow`, SHA-256
    `077646ecfccffb9a72112924edf53169447d16ffaa3a84ac2e57ce137383a5ce`)
  - Oto-1 Isolate (`crates/oto-dsp/models/oto1_isolate.otow`, SHA-256
    `d13173ea0455cc7439f986995fe7dcf804faa88ce460afc545ad0d87243e2bfb`)
  - Oto-1 Lite Clean (`crates/oto-dsp/models/oto1_lite_clean.otow`, SHA-256
    `6fc273b85e00e44d291dcf5a7ad8e4c6b10413e2583edc8e7f8f6a1666cbb48c`)
  - Oto-1 Lite Isolate (`crates/oto-dsp/models/oto1_lite_isolate.otow`, SHA-256
    `171d1cd2f66a5d267a13979ee3996ceb6ac971c6d74b7f2d0c68aac1dd924023`)
- Used: all four weight files, compiled into native builds (the browser build loads its weights
  at runtime instead).
- License: MIT OR Apache-2.0, like the rest of Oto (code and weights).
- Training data: only permissively licensed corpora (`docs/training-data-audit.md`). The weights
  contain no audio, but in the spirit of the CC-BY terms the sources are credited here:
  - **CSTR VCTK Corpus 0.92** (University of Edinburgh, Centre for Speech Technology Research),
    CC-BY-4.0: 44,283 clips of 48 kHz studio speech.
  - **NVIDIA HiFiTTS-2**, CC-BY-4.0 metadata over public-domain LibriVox recordings: 144,597
    clips of fullband read speech.
  - **FSD50K** (Freesound Datasets, Music Technology Group, Universitat Pompeu Fabra), filtered
    per clip to CC0 and CC-BY-4.0 only: 43,379 clips of noise and interferers. Per-clip
    attribution for the CC-BY clips (uploader, Freesound ID and licence) is in the dataset's
    `*_clips_info_FSD50K.json` metadata.
  - **FMA: A Dataset for Music Analysis** (Defferrard et al.), filtered per track to CC0 and
    CC-BY only: 7,974 music clips. Per-track attribution is in the dataset's `tracks.csv`.
  - Synthetic 48 kHz room impulse responses generated with **pyroomacoustics** (MIT), not
    distributed.
