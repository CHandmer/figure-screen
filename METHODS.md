# How to screen a field for reused figures

This is the method behind our screen of the 200 most-cited Alzheimer's research groups. It needs one workstation with a consumer GPU, free public data, and open-source libraries. A journal can run the same thing on its own archive with better inputs than we had: its original figure files, including the papers we could not get.

## 1. Pick the people, then get all their papers

Image reuse usually happens within one lab's own output. The unit of search is the researcher, not the paper.

- **Rank the researchers.** We used OpenAlex (free, CC0): citations as last or corresponding author on wet-lab papers in the field's topics, top 200.
- **Get every paper they co-authored**, in any author position. We took 1995–2025 from OpenAlex. Fabricated panels often appear in papers where the senior author is a middle author.
- **Map DOIs to PubMed Central IDs** with the NCBI ID converter (`https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?ids=...`, up to 200 per call).

## 2. Download the original figure files, not the PDFs

PMC's open-access data is a public S3 bucket (`https://pmc-oa-opendata.s3.amazonaws.com/`, list with `?list-type=2&prefix=PMC1234567.`). For each article, take the newest version prefix and download its figure files (JPG/PNG/GIF/TIFF) at the resolution the journal supplied. Skip supplementary files. Their names match `ESM|supp|_S\d|mmc\d|media-\d`.

PDF renders lose detail and add page furniture. Original figure files match far better.

What you will not get: retracted papers lose their figure files in the bucket, and many NIH author manuscripts never had them. In our set only about half of each researcher's PMC papers came with figures. A journal has all of its own.

## 3. Describe every image region

For each figure:

- Render it in greyscale, longest side at most 1600 px.
- Extract SIFT keypoints with orientation (we used kornia's `SIFTFeature` on the GPU, RootSIFT descriptors, `upright=False`). Use 1,500–6,000 keypoints, scaled with image area.
- Keep only keypoints on photo-like texture. Micrographs and blots have sensor noise, so few pixels share one exact grey value; charts, labels and schematics are flat fills. Excluding flat areas removes most false matches from text and plot axes.
- Index four copies of each region: as published, mirrored left–right, contrast-inverted (255 − grey), and mirrored + inverted. Orientation-aware SIFT plus an affine fit already covers rotation and rescaling. Mirroring and inversion each need their own copy, because they change the descriptors themselves. A 180° flip is a mirror plus a rotation.

Plots (line and bar charts) go in a separate channel. Strip text, axes and markers so only the curve ink is left, then describe that. Plots never match photos.

## 4. Match everything against everything, per researcher

Within one researcher's papers, match each unmodified descriptor against all descriptors from *other* papers. Use cosine similarity, in fp16 on the GPU.

The usual Lowe ratio test fails across a corpus, because an image reused in three papers has two true nearest neighbours. Instead, keep a match when it is clearly closer than the crowd: distance < 0.7 × the distance to the 16th-nearest neighbour from other papers. Publisher logos and licence badges are close to many papers at once, so they fail this test.

Group matches by (region, region, copy type) and verify each group geometrically: a RANSAC affine fit (reprojection threshold 4 px). Require at least 15 inliers (25 for plots), covering at least 60 px in both directions on both sides. Scale must lie between 0.2× and 5× and the fit must have no reflection, since mirrors are handled by the mirrored copy.

Two pitfalls cost us matches until we found them:

- Filters meant to drop journal mastheads and page templates (same box at the same spot in two PDFs) will also drop real reuse if your figures are laid out uniformly. Apply them to publisher PDFs only.
- One paper stored twice (preprint and published version, English and German editions, a correction notice that reprints a figure, a conference abstract and its full paper) is not reuse. Deduplicate by DOI and file hash, and expect to dismiss these by eye.

## 5. Look at every candidate

Our 200 groups gave 1,306 candidate pairs in the first pass and 310 more after we added inversion and fixed the filters. Most are innocent: atlas templates, cartoons, credited reproductions in reviews, correction notices, duplicate abstract records.

Each candidate goes on a contact sheet: crop A | crop B, with the inverted side shown as a negative. A person, or a model with vision, dismisses the obvious ones. For each remaining pair:

- **Measure on the originals.** Register the crops (SIFT + RANSAC affine, refined with ECC), then compute the normalised cross-correlation of the high-pass images (original minus a Gaussian blur, σ = 2 and 4 px) over the overlap. Repeat with the alignment shifted by a few dozen pixels as a control. The same image typically gives 0.5–1.0; the shifted control gives about 0. Different images of similar tissue stay near 0 even when aligned.
- **Read both captions and Methods.** Is the image described as the same specimen, treatment and experiment in both papers (consistent reuse; check whether the later paper cites the earlier), or as something different: another treatment, antibody, cell line, patient, brain region or time point?

Only the second kind goes in a report. State what the documents show and nothing about why.

For an inverted match, invert one crop before registering. Lay the evidence out as A | B | overlay, with A in green and B in magenta, so matching pixels read white.

## 6. Test recall, and know what the test can't tell you

We tested the pipeline in two ways.

- **Planted copies.** We took real micrographs and made rotated, rescaled, cropped, mirrored and contrast-inverted copies (a 17° rotation at 0.8× and inverted, for example), put them in separate "papers", and ran the full pipeline. It found every one, with hundreds of inliers and a high-pass correlation near 0.99 after registration. Line-art crops are rejected by the photo filter, as designed.
- **Hidden known cases.** We put three researchers with 42 retracted or flagged papers between them into the list, unlabelled. The test told us nothing. All 42 papers are in PubMed Central, but the open-access store held only their text: retracted papers lose their figure files, and many NIH author manuscripts never had them.

So the screen can only be as complete as the figures it gets. Report the share of each researcher's papers that came with figure files (about half, in our set), and read a clean result as "nothing found in the figures we could get".

## 7. What it costs

- **Compute:** feature extraction runs at about 4 seconds per paper on one RTX-class GPU. Our 14,700 papers with figures took a few days of unattended runtime, including downloads.
- **Eye checks:** a few dollars of model calls per few hundred candidate pairs, or an afternoon of a trained person's time.
- **Data:** free.

## 8. Other checks we ran

None of these needs a GPU, and all of them run on PMC's full-text XML:

We ran them over the 19,141 papers of the 200 groups that have full text in PMC's open-access store.

- **statcheck-style recomputation:** recompute each reported p from its test statistic and degrees of freedom. Expect many false alarms: pathway z-scores, Prism's variance F test printed next to a t-test p, post hoc p-values next to an omnibus F. 66 papers had a result reported as significant that recomputes as not significant. Most were artefacts or typing slips; in three, a stated conclusion rests on such a number.
- **GRIM on whole-number scales.** Only MMSE- and MoCA-type scores qualify; age and education are not whole numbers. Expand merged table cells before reading group sizes, take n from the most specific header row, require n ≥ 5, and allow for missing data. 206 papers had testable tables and 8 were flagged: 5 parser misreads (an SD read as a mean, z-scores, regression coefficients, change scores, a sub-table), 2 single cells that look like typing slips, and 1 table whose own counts disagree with its group sizes. None affects a conclusion.
- **Carlisle's baseline-similarity test.** It applies only to randomised arms with distinct participants. One weak flag, in a small pilot trial.
- **Text recycling** between papers: hashed 8-word shingles outside Methods, sampled 1 in 8, ignoring shingles found in more than 12 papers, pairs sharing at least 25. Of 26 pairs sharing at least 30% of their text, 15 were reviews reusing the authors' earlier reviews, 6 were one paper in two records (translations, versions, corrections, and a paper retracted for data errors with its corrected re-analysis), 3 were other overlaps (two descriptions of one brain-donation programme, a review sharing figure-legend text with a paper it cites, two correction notices), and 2 were pairs of research papers reporting the same results without citing each other. One of those 2 belongs to an author profile that turned out to merge different people, so only 1 pair counts for our list.
- **Paper-mill and chatbot fingerprints:** none.
- **Hidden instructions to AI reviewers:** none.

These turned up ordinary errors and a little duplicate publication. The images are where the problems were.

## 9. Software

Python 3 with OpenCV, kornia, PyTorch, NumPy, PyMuPDF, Pillow, lxml and SciPy. Every step above is a few hundred lines. The scripts are in this repository. The general method, alongside the other checks we use, is in section 5 of the [audit playbook](https://science.caseyhandmer.com/playbook/).
