# Prepare MGPHot locally

Obtain the original [MGPHot release](https://zenodo.org/records/15372063) and use [MGPHot-audio](https://github.com/MTG/MGPHot-audio) to reconstruct the canonical index and collect audio. The commands use revision `d7da8e576e954a52c5beac0e9d447d2cb9c91b16`.

```sh
git clone https://github.com/MTG/MGPHot-audio.git
cd MGPHot-audio
git checkout d7da8e576e954a52c5beac0e9d447d2cb9c91b16
python reconstruct_index.py
python download_audio.py
```

The reconstruction script downloads annotations from the original release, creates `genome_index_split.json` and the tag index, and checks upstream MD5 checksums. Follow upstream instructions for downloader dependencies and your local authentication file. Keep authentication files, reconstructed indices, annotations and audio outside this repository. This benchmark does not provide another downloader.

Dataset annotations are for non-commercial use. Audio rights remain with their owners. The upstream YouTube mapping metadata is CC BY-NC-SA 4.0. The benchmark code's MIT license does not license those inputs. Cite both dataset papers:

- Sebastian Oramas and colleagues, *MGPHot: A Dataset of Musicological Annotations for Popular Music (1958–2022)*, TISMIR 8(1), 108–120 (2025).
- Pedro Ramoneda and colleagues, *Benchmarking Music Autotagging with MGPHot Expert Annotations vs. Generic Tag Datasets*, arXiv:2509.06936 (2025).

The paper results use 12,520 available training, 4,140 full-recording selection-validation and 4,183 test recordings. CNN stopping validation uses a distinct 3,293-recording membership and ten uniform crops. Use the ID lists in `configs/paper/memberships.json`. Counts alone do not identify a cohort. Original supports use eight paired nested draws (seeds 20260908–20260915). A changed audio cohort or new draw creates a benchmark variant. Compare methods within that variant.

Convert your locally reconstructed index to the core CSV format (audio paths follow the pinned downloader's three-character video-ID subdirectories and MP3 filenames):

```sh
python scripts/prepare_index.py --index /path/to/genome_index_split.json \
  --audio-root /absolute/path/to/audio --output local-data/index.csv
```

Use the downloader's `genome_audio/` directory as the audio root. The converter writes absolute paths, so subsequent commands can use `--audio-root .`.

For an existing two-character Opus collection, add `--prefix-length 2 --extension opus`. For a flat directory, use `--prefix-length 0`.
These arguments change paths only. They do not convert audio or change recording IDs.
The converter preserves the 58-attribute order in `configs/paper/scenarios.json`, recording IDs and splits. It rejects malformed label arrays.

Install audio decoding support before the real-audio preflight:

```sh
python -m pip install '.[audio]'
```

The minimal install handles PCM WAV fixtures. The optional SoundFile decoder handles upstream audio formats. The optional baselines additionally require FFmpeg on PATH.
