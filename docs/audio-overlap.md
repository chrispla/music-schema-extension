The paper analysis matches an exact video ID **or** an exact normalized
artist/title pair. Artist/title agreement indicates possible exposure to
the song; it does not establish identical audio. An unmatched recording is
not certified unseen. Missing metadata limits what can be checked.

Matching and metric recomputation are separate:

```sh
python scripts/prepare_overlap_inputs.py tracks --index /path/no-gene-index.json \
  --sidecars /path/validated-sidecars --output local-identities.csv
python scripts/prepare_overlap_inputs.py sources --manifest local-source-files.json \
  --output local-training-identities.csv
python scripts/reproduce_overlap.py match --tracks local-identities.csv \
  --sources local-training-identities.csv --output local-membership.csv
python scripts/reproduce_overlap.py score --inputs local-aligned.npz \
  --membership local-membership.csv --groups local-groups.json --output overlap.csv
python scripts/check_paper_results.py
```

The track CSV has `track_id,youtube_id,main_artist,sidecar_artist,title`.
The source CSV has `model,source,subset,youtube_id,artist,title`, with model
`mf` or `clap` and confirmed training subset `train` or `all`.
For local source preparation, copy the relevant source entries from
`configs/paper/overlap_sources.json` and add a `files` list to each entry.
Split the general-CLAP entry into one entry per actual training view; retain
its explicit artist/title field lists. CSV, JSON, and JSONL need only the
standard library. Parquet requires `pyarrow`; YAML requires `PyYAML`.
Use `encoding: "latin-1"` for the Clotho metadata. AudioSet commented
headers and Music4All's tab separator are supported. The track preparer
uses sidecar titles, matching the original protocol; missing sidecars
leave artist/title comparisons unavailable while video-ID checks remain.
Extract only explicit artists/performers; never infer an artist from an
uploader, username, tags, or captions. Keep validation/test source subsets
out of matching. Repeated source matches count a recording once.

Normalization uses NFKD ASCII conversion, casefolding, and `[a-z0-9]+`
tokens joined with spaces. Artist normalization removes `feat`, `featuring`,
and `ft` and changes `&` to `and`. Title normalization preserves words such
as `official`, `lyrics`, and `video`; no relaxed or fuzzy match is used.
Either the main artist or the locally validated sidecar artist may match.

The NPZ contains uniquely ordered `track_ids`, `attribute_ids`, `targets`,
`mf`, and `cnn`, with predictions already aggregated at recording level
and clipped according to their recorded policy. All three matrices share
the same row/column order. Groups JSON maps group names to attribute IDs.
Matching rejects duplicate IDs; scoring requires identical membership.
These identity files, labels, and individual predictions stay local.

The bootstrap samples 4,183 recording positions with replacement 2,000
times using NumPy `default_rng(20260912)`. Each replicate's retained
cohort uses the same positions after filtering by the fixed retention
mask. Both models use those same resamples. Compute per-attribute RMSE,
average within a group, subtract full from retained, then subtract the
CNN change from the MF change. Intervals are the linear 2.5th and 97.5th
percentiles. Report observed changes, rather than bootstrap means.
The intervals are conditional on the fixed trained models/source policy.

The paper uses 4,183 full recordings, 1,700 MF matches, three
general-CLAP matches, 1,703 in their union, and 2,480 retained recordings.
The comparison uses the single all-58 supervised CNN and selected MF
five-option predictor at T=1. The CLAP overlap analysis concerns the
documented 630k-AudioSet checkpoint. These counts do not apply to a
different locally available cohort.

Recoverable source locations, versions, and original file digests are in
`configs/paper/overlap_sources.json`. Obtain their metadata locally under
each source's terms; the release does not redistribute source corpora.
The public MF sources are incomplete, and some CLAP metadata lacks
comparable artist/title fields. Preserve the listed training views and
proxies when attempting reproduction.

![Main-paper audio-overlap results: paired changes in macro RMSE after exclusion](../figures/audio-overlap-results.png)
