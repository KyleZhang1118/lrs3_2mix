# LRS3-2Mix

**English** | [简体中文](README.zh-CN.md)

Generate two-speaker mixtures from fixed LRS3 source pairs. Both mono and static
four-channel audio support `min` and `max` lengths. Once the input WAV files and
configuration are ready, run `generate.sh` to generate the selected splits.

## Quick start

### 1. Prepare the input and install dependencies

Input files must be **16 kHz, mono, PCM16 WAVs**, with paths and sample counts
matching `lists/sources.csv`:

```text
/PATHto/LRS3/
└── wav/pretrain/<talk>/<clip>.wav
```

Users must obtain the source material with the appropriate permissions. See
[DATA_LICENSE.md](DATA_LICENSE.md) for the scope of source-media and derived-audio
licensing. Activate a Python 3.10 environment and install dependencies from the
repository root:

```bash
pip install -r requirements.txt
```

For multichannel generation, also install the spatial dependencies. CUDA, CMake
and a compatible C++ compiler are required:

```bash
pip install -r requirements-spatial.txt
```

### 2. Choose a configuration and set the paths

| Dataset variant | Configuration | Default output placeholder |
|---|---|---|
| Mono | `conf/mono.yaml` | `/PATHto/lrs3_2mix/mono_min` |
| Static four-channel | `conf/mc_static.yaml` | `/PATHto/lrs3_2mix/mc_static_min` |

In the selected configuration, replace `/PATHto/...` in `input.root` and
`output.root` with your actual paths. `input.root` is the directory containing
`wav/` in the layout above. The generator creates the output directory.
Change the following options as needed, keeping the remaining parameters:

| Option | Default | Alternatives |
|---|---|---|
| `mixing.length` | `min` | `max` keeps the longer source and zero-pads the shorter dry source. Use a separate output directory, such as `mono_max` or `mc_static_max`. |
| `run.splits` | `[train, val, test]` | Use `[train_large, val, test]` for the large training set. |
| `run.workers` | 8 for mono, 1 for multichannel | Number of worker processes. Each multichannel rendering worker uses its own CUDA context. |

### 3. Generate the dataset

Run the command for your selected mode:

```bash
# Mono
bash generate.sh --config conf/mono.yaml
```

```bash
# Static four-channel
bash generate.sh --config conf/mc_static.yaml
```

The script generates the splits selected in the configuration. Multichannel
generation samples and saves room and source geometry, then renders the audio.
Set `CUDA_VISIBLE_DEVICES` before the command to select a GPU for multichannel
generation.

You can override the splits and worker count on the command line. For example,
to generate the large mono dataset:

```bash
bash generate.sh --config conf/mono.yaml --splits train_large val test --workers 8
```

The same `--splits` option works with the multichannel configuration.
To resume an interrupted run or append splits under the same protocol, add
`--resume` to the original generation command:

```bash
bash generate.sh --config conf/mono.yaml --resume
```

### 4. Locate the output

Files are saved under the configured `output.root`, with one directory per
selected split:

| Mode | Audio directories in each split |
|---|---|
| Mono | `mix/`, `s1/`, `s2/` |
| Static four-channel, default outputs | `mix_reverb/`, `s1_early/`, `s2_early/` |

For example, mono training audio is stored in
`<output.root>/train/{mix,s1,s2}/`. Each split also contains `metadata.csv`.
The output root contains the effective protocol in `config.yaml`, the source
mapping and summary statistics. Multichannel output additionally contains
`spatial.jsonl` in each split and `spatial_summary.csv` at the output root.
All audio is saved as 16 kHz PCM16. The default multichannel targets are early
source images.

## Dataset splits

| Split | Speaker-directory IDs | Sources | Mixtures |
|---|---:|---:|---:|
| train | 1000 | 28000 | 14000 |
| train_large | 2285 | 68000 | 34000 |
| val | 150 | 6000 | 3000 |
| test | 150 | 6000 | 3000 |

`train` is an exact prefix of `train_large`, with identical parameters for shared
pairs. Source utterances and speaker-directory IDs are disjoint across
`train_large`, `val` and `test`. No source utterance is reused within a split.
Training quotas are constrained to 20–45 sources per speaker-directory ID.
`train` is nearly balanced: 4 IDs have 27 sources, 992 have 28, and
4 have 29. Original training sources are at least four seconds long.
LRS3 video-directory IDs serve as speaker identity proxies, and the dataset
partition is defined at the directory level. The validation and test splits
are defined by this dataset.

The fixed lists in this repository define the dataset:

- `lists/sources.csv`: source ID, speaker ID, original sample count, sample rate
  and relative WAV path.
- `lists/{train,train_large,val,test}.csv`: mixture ID, filename, two source IDs,
  shared minimum length, SIR and overall gain.

The generator mixes sources according to the pairs, lengths, SIR and overall
gain stored in the CSV lists. SIR is rounded to four decimal places in filenames;
generation uses the six-decimal values stored in the CSV files.

## Source selection and text annotations

Sources are selected from LRS3 pretrain. The complete selection and pairing
rules, per-split statistics and CSV checksums are recorded in
[`lists/selection_protocol.json`](lists/selection_protocol.json).

During data preparation, we observed inaccurate word timestamps in some original
LRS3 transcripts. The dataset retains the original annotations. Some clips also
begin with audience applause or laughter. To reduce these extended non-speech
openings, sources are selected with the first annotated word starting at or
before **2.0 s**.

Training sources are at least **4 s** long; val/test use sources with positive
duration. Source selection uses original utterances. Each pair contains two
different speaker-directory IDs and aligns both sources at their original sample
zero. Each source participates in one mixture within a split. The mixing process
applies the selected `min` or `max` length rule.

Text statistics are computed over the complete `min` mixture window. A word is
counted when more than half of its original duration falls inside this window:

| Split | Mean words/target | Median | Min–max |
|---|---:|---:|---:|
| train | 21.19 | 19 | 2–157 |
| train_large | 21.55 | 19 | 2–173 |
| val | 19.41 | 17 | 2–98 |
| test | 19.20 | 17 | 2–100 |

<details>
<summary>Mixing protocols, spatial parameters and metadata (optional reading)</summary>

## Mono mixing

Let Nmin be the shorter source length and Nmax the longer source length:

1. Align both sources at their original sample zero. Compute RMS over the first
   Nmin samples as `RMS = sqrt(mean(x²))`.
2. The listed SIR is in [-5, +5] dB; a positive value makes s1 stronger.
   Source gains are `g1 = 10^(SIR/40) / RMS1` and
   `g2 = 10^(-SIR/40) / RMS2`.
3. `min` outputs the first Nmin samples. `max` outputs Nmax samples, zero-padding
   the shorter source at the end.
4. Find the maximum absolute peak across mix, s1 and s2 over the current output
   window. Apply the same factor to all three signals:
   `min(1, 0.95/peak) × 10^(overall_gain_db/20)`.
5. Mixing uses float64. Quantize once to PCM16 with `rint(x × 32768)`.

The original sources must have at least -80 dBFS RMS in the shared window.
Both length variants calibrate SIR over the shared min window, but each controls
its own output peak, so their overall amplitudes may differ. The measured SIR
over the entire max output can change because of its single-speaker tail.
After quantization, min-window SIR error must not exceed 0.05 dB, and the
mixture-to-source-sum error must not exceed 1 LSB.

Overall gain lies in [-6, 0] dB. Compute SHA256 of
`lrs3_2mix-overall-gain:42:<mix_id>`, take its first 53 bits, and divide by `2^53`
to obtain u. The gain is `round(-6 + 6*u, 6)`. Final parameters are stored in the
lists. Mono generation is deterministic across worker counts and processing orders.

## Static multichannel mixing

`conf/mc_static.yaml` defines the room and array distributions. Keep these
settings when reproducing the dataset. The supplied settings are:

| Parameter | Setting |
|---|---|
| Room dimensions | Length and width: 4–10 m each; height: 2.5–4 m |
| Target RT60 | 0.2–0.6 s |
| Microphone array | Horizontal four-microphone square, 4.57 cm side length |
| Array height | 0.5–1.5 m |
| Array horizontal rotation | 0–360° |
| Source horizontal distance | 0.3–2.5 m from the array center |
| Source height | 0.6–1.9 m |
| Wall clearance | 0.3 m |
| Early window | 50 ms after the direct arrival for each source–microphone pair |

The two sources are sampled independently and remain stationary throughout each
recording. Scenes must satisfy room boundary constraints. Random state is
determined by the spatial seed and mixture ID, so shared train/train_large pairs
use identical geometry.

Rendering uses the full image-source model in gpuRIR and preserves propagation
delay:

- `min` reads the first Nmin samples of each dry source and keeps the first Nmin
  samples after convolution.
- `max` reads both full dry sources, zero-pads the shorter one to Nmax, and keeps
  the first Nmax samples after convolution. Reverberation following the end of
  the shorter source is retained within this window. Total output length is Nmax.
- Both variants calibrate RMS/SIR on the first Nmin samples of the first
  full-reverberant microphone channel. Each source gain is shared across all
  channels and its early/full components.
- Dry-source min-window RMS must be at least -80 dBFS. Rendered reference-channel
  power must be finite and nonzero.
- Peak control considers every early/full mixture and source signal, across all
  channels, within the current output window. The listed overall gain is then
  applied before quantization to PCM16.

The default four-channel outputs are `mix_reverb`, `s1_early` and `s2_early`.
Other outputs can be selected through `outputs`; saving options do not change
the signal set considered when computing the shared gains.

## Metadata and coordinates

At the output root, `config.yaml` records the effective generation protocol,
`sources.csv` stores the source mapping, and `summary.csv` summarizes durations,
SIR, gains and source usage. Padding is excluded from source usage duration.
Each split's `metadata.csv` contains pair identities, filename, SIR, overall gain
and the following fields:

| Field | Meaning |
|---|---|
| `num_samples` | Output sample count for the selected variant |
| `min_num_samples` | Shared source-window length |
| `source_1_gain` / `source_2_gain` | Final gains including RMS/SIR calibration, peak scaling and overall gain |
| `actual_sir_db` | Full-output SIR of mono sources, or of the full-reverberant reference channel |
| `min_actual_sir_db` | SIR over the first Nmin samples of the same signals |
| `early_sir_db` | Full-output SIR of the multichannel early reference channel |
| `min_early_sir_db` | Early reference-channel SIR over the first Nmin samples |

The final two fields apply to multichannel data. The full-reverberant reference
channel's min-window SIR must match the listed SIR within 0.05 dB. Early signals,
other channels and the complete max output may have different measured values.

Each line of multichannel `spatial.jsonl` records one scene:

- `source_ids`: two source IDs, ordered as s1 and s2.
- `room_dimensions_m`, `rt60_s`, `wall_reflection_coefficients`: room and acoustic
  parameters.
- `array_center_m`, `array_rotation_deg`: array center and rotation about the
  vertical axis.
- `microphones_m`: microphone positions in room coordinates, ordered as the WAV
  channels.
- `trajectories`: source positions in room coordinates; static positions use
  `sample_indices: [0]`.
- `num_samples`: current output length.

Coordinates are in meters, with the room z-axis pointing upward. Microphone
positions in the configuration use array-local coordinates. Saved source,
microphone and array-center positions use room coordinates.
Subtract the array center from a source position, then rotate about z by
`-array_rotation_deg` to obtain array-local coordinates.
Local +x is azimuth 0°, increasing toward +y. Elevation is 0° in the horizontal
plane and positive upward. `spatial_summary.csv` summarizes direction differences,
distances and RT60 distributions.

</details>

## Optional: validation and statistics

After generation, the following commands check files, peaks and metadata,
and summarize dataset statistics:

```bash
python scripts/check.py --config conf/mono.yaml --workers 8
python scripts/check.py --config conf/mc_static.yaml --workers 8
python scripts/statistics.py --config conf/mono.yaml --splits train train_large val test
```

Use the same configuration and splits as for generation. By default, `check.py`
checks saved files on CPU. Adding `--lrs3-root /PATHto/LRS3` recomputes the output
from the original audio; multichannel recomputation requires a GPU.
`statistics.py` summarizes the fixed lists and available geometry records.

## License

The original generation code is licensed under the [Apache License 2.0](LICENSE).
See [NOTICE](NOTICE) for the copyright notice.
Original LRS3 material, third-party resources and generated mixture/target audio
are outside the scope of the code license. Their use and redistribution must
follow the applicable source-material terms. See [DATA_LICENSE.md](DATA_LICENSE.md).
