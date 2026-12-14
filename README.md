# figure-screen

Screen a research field for figures reused across papers, from the journals' original figure files, on one GPU workstation.
This is the code behind the method in [METHODS.md](METHODS.md) (also at https://science.caseyhandmer.com/image_reuse_howto.md),
which covers the steps, the recall test and its limits, costs, and the results of the non-image checks on one run. The general
method sits in section 5 of the audit playbook, https://science.caseyhandmer.com/playbook/. It finds candidate pairs and measures them. It does not decide whether a reuse is
legitimate: that needs both papers' captions and Methods, read by a person.

## Pipeline

| step | script | what it does |
|---|---|---|
| 1 | `ad_lab.py fetch <person>` | every paper of one researcher (OpenAlex, 1995–2025, any author position) → PMCID (NCBI ID converter) → the original figure files from the PMC open-access bucket (`pmc-oa-opendata`, anonymous; supplementary files skipped) |
| 2 | `ad_lab.py pack <person>` | one figure-only PDF per paper, one page per figure, image embedded unchanged at 1 px = 1 pt |
| 3 | `img_index.py build lab_<person> --invert <pdf_dir>` | SIFT keypoints (kornia, GPU, RootSIFT, oriented) on photo-like texture, four copies of each region: as published, mirrored, contrast-inverted, both; plot channel kept apart |
| 4 | `img_index.py query lab_<person>` | all-against-all cosine matching on the GPU with a crowd test (closer than 0.7 × the 16th neighbour from other papers), RANSAC affine verification, fan-out cap → `matches.json` |
| 1–4 | `ad_lab.py batch <person> ...` or `batch --file ids.txt` | all of the above per person, then deletes the bulky intermediates |
| 5 | `ad_sheet.py <person>` | contact sheets (crop A \| crop B, inverted side shown as a negative) for the eye check |
| 6 | `ad_ev.py out.png "header" match <person> <PMCID_A> <PMCID_B>` | evidence image A \| B \| registered overlay (A green, B magenta, white = same) with high-pass NCC at σ = 2 and 4 px and a shifted-alignment control; ECC fallback for smooth blot lanes |
| — | `ad_screen.py ids \| fetch \| run \| reuse \| summary` | the non-image checks over the same papers' JATS XML: statcheck-style p recomputation, GRIM on MMSE/MoCA means, Carlisle baseline test, SEM CR/AVE, tortured phrases, chatbot and template residue, hidden reviewer prompts, data-availability class, 8-word shingle text recycling |

## Seeded random numbers

`seeded_rng.py` looks for table values that are a rescaled, rounded stream from a common pseudo-random generator with a
guessable seed (numpy legacy and PCG64, which covers MATLAB `rand`; Python `random`; PyTorch CPU `rand`/`randn`; seeds
0–20,000 plus common large seeds). `python seeded_rng.py build` writes the rainbow table to `$SA_DATA/rng/table.npz`
(about 10 minutes on one core); `test` plants rescaled sequences and runs a null set; `scan <jats_xml_dir> <out.json>`
tests every table column and row. The method is described in section 5.2 of the playbook. The idea comes from an
anonymous PubPeer comment of October 2026, scaled up by [Blacklight](https://blacklight.science/posts/papers-report-rng-data/);
Dan Elton's independent open-source detector is at https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector.

## Duplicated values in source data

`dup_values.py` looks for copied numbers in source-data spreadsheets and CSVs: runs of four or more consecutive values that
reappear elsewhere in the workbook, either exactly or shifted by a constant (a copy with 0.2 added). Every column and row of
numeric cells is a sequence. Values are compared at printed precision; stored spreadsheet floats are rounded to 12 significant
digits so formula noise does not hide an offset copy. Dose and time-point series, near-constant runs and values with fewer than
3 significant digits are skipped. The chance baseline comes from shuffling each column 200 times and recounting.
`python -I dup_values.py file.xlsx [file.csv ...] [-k 4] [--shuf 200] [--json out.json]`. The pattern follows the December
2026 case of a Nature paper on DNA repair, where PubPeer commenters and Nick Brown found hundreds of duplicated values,
some with a constant offset ([Retraction Watch](https://retractionwatch.com/2026/12/11/hundreds-of-duplicated-values-found-in-nature-paper-on-dna-repair/)).

`img_forensics.py` and `plot_forensics.py` are the per-PDF detectors (copy-move inside one paper, and repeated curve ink in
line plots); `img_index.py` reuses their feature extraction.

## Setup

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export SA_DATA=$PWD/data            # everything is written here
python ad_lab.py batch A5000000000  # OpenAlex author id(s)
python ad_sheet.py A5000000000
```

Person ids are OpenAlex author ids. Works come from the OpenAlex API (anonymous; set `OPENALEX_API_KEY` to use your own
free key). Optionally, `SA_DSN` (and `SA_SCHEMA`) point at a PostgreSQL copy of an OpenAlex snapshot with `work` and `authorship`
tables and the Retraction Watch dataset as `retraction_watch`; then person ids are the snapshot's integer ids, and `ad_screen.py`
also fills the retraction-notice and author-overlap columns. For `ad_screen.py`, list the person ids in `$SA_DATA/people.txt`.

A GPU with 16 GB or more is assumed (CUDA via PyTorch). Feature extraction runs at about 4 s per paper.

## Limits

- Only open-access figure files are seen. Retracted papers lose their figure files in the PMC bucket and many NIH author
  manuscripts never had them; in our screen about half of each researcher's PMC papers had figure files. A clean result
  means "nothing found in the figures we could get".
- Line art and schematics are excluded from the photo channel by design; plots are matched only against plots.
- Each matched region must hold at least 15 inliers (25 for plots) over at least 60 px in both directions, so small
  crops, heavily smoothed images and very small reused panels can be missed.
- Matching is within one researcher's papers. Reuse between unrelated groups needs a bigger index (`img_index.py build`
  over any set of PDFs works, but the cost grows with the square of the corpus inside each IVF cell).
- Most candidates are innocent (atlas templates, cartoons, credited reproductions, correction notices, one paper stored
  twice). Every candidate needs an eye check against both papers' captions.

## Licence

MIT, see LICENSE.
