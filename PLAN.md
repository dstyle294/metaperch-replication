# MetaPerch replication plan

Paper: *MetaPerch: Learning from Metadata for Bioacoustics Foundation Models*
(Chasmai, Dumoulin, Hamer — arXiv:2607.14072). Local copy: `paper/`.

## 1. What the paper claims (what we want to reproduce)

MetaPerch = **BioBaseline** (Perch 2.0 minus source-prediction and self-distillation)
\+ **auxiliary metadata-prediction heads** trained jointly with species ID:

| Aux task | Formulation | Head (Vizier optimum, Tab. A3) | λ |
|---|---|---|---|
| Location | S2-cell **level 7** classification, softmax CE | 1 hidden layer, 265, swish | 1.006 |
| Season | 4-way (from date + hemisphere), softmax CE | 2 hidden layers, 512, relu | 0.955 |
| Background species | multi-hot species, softmax CE (like foreground) | 1 hidden layer, 512, relu | 1.042 |

All three use *standard* (not adversarial) training. Missing metadata → placeholder
target, loss masked (Eq. 6). Under mixup, metadata is mixed **if any** source has it
(multi-hot union of present values).

Headline deltas (MetaPerch − BioBaseline, mean of 5 seeds):

| Benchmark | Metric | BioBaseline | MetaPerch | Δ |
|---|---|---|---|---|
| BirdSet (7 PAM sets) | mean ROC-AUC | 0.891 | 0.906 | **+0.015** (PER +0.045) |
| BEANS classification | mean acc | 0.854 | 0.870 | **+0.016** |
| BEANS detection | mean cmAP | 0.506 | 0.512 | +0.006 |
| WABAD | proto ROC-AUC | 0.928 | 0.946 | **+0.018** |
| WABAD | linear ROC-AUC | 0.741 | 0.811 | +0.070 |

Ablations of interest: per-metadata gains (Fig 7c: location & background species biggest),
location formulations (Fig 7d: S2 L7 best), metadata availability down to 1% (Fig 7b),
mixup variants (Tab 5b).

## 2. Why a direct replication isn't feasible here

- Paper scale: 18k h audio (XC + iNat + Tierstimmenarchiv + FSD50K, ~14.6k classes),
  EfficientNet-B3, **500K steps × batch 256**, Vizier sweeps, 5 seeds × 2 models.
  That is TPU-pod scale; this box is 12 CPU / 125 GB RAM / 1 GPU.
- **No code or checkpoint released yet** — `google-research/perch/chirp/projects/metaperch`
  only has a "coming soon" README. We do have the Perch 2.0 reference components
  (`chirp/models/perch_2.py`, `heads.py`: GeneralizedMixup, EfficientNet-B3 embedding
  model, ProtoPNet head).
- The GPU driver is currently broken on `kastner-ml`
  (`nvidia-smi`: "Driver/library version mismatch", kernel module 595.71.05 vs NVML
  595.112 — needs an admin/reboot). Everything below runs on CPU until that is fixed.

**Strategy:** reproduce the *relative* claim (metadata aux heads > species-only baseline,
same recipe, same compute) at reduced scale, on a training set where the paper's
metadata is available, evaluated on the paper's public benchmarks.

## 3. Scaled-down setup

**Training data — BirdSet XCM** (HF `DBD-research-group/BirdSet`, config `XCM`):
Xeno-Canto focal recordings for the 409 species occurring in the BirdSet test sets
(~90k recordings). Per-recording metadata fields available: `lat`, `long`,
`ebird_code_secondary` (background species), `local_time`, `quality`, `call_type`,
`sex`, `microphone`. **No date** → season must be recovered by joining the XC id in
`filepath` against the Xeno-Canto API (`date` field). Scale-up path: `XCL` (~9.7k species, ~530k recordings).

**Evaluation (in priority order):**
1. **BirdSet** PER/NES/UHH/HSN/NBP/SSW/SNE test sets — direct analogue of Table 2
   (species are in the training vocabulary, so use the trained heads directly). ROC-AUC, cmAP.
2. **BEANS** classification + detection — frozen-embedding probes (Table 3). Cheap.
3. **WABAD** — later; most species won't be in XCM vocab, so start with 1-shot retrieval.

**Eval-harness sanity check (independent of our training):** run public **Perch 2.0**
embeddings through our BEANS / BirdSet probe code and compare with the Perch 2.0 rows of
Tables 2–3. If those match, eval-side discrepancies later are ruled out.

**Model / recipe** (paper §3.2, A.3, A.5, A.6), implemented in PyTorch:
- Frontend: 32 kHz, 5 s windows, log-mel 128 bins 60 Hz–16 kHz, 20 ms window / 10 ms hop,
  nfft 1024, magnitude, scaled by 1/Σwindow, `0.1·log(max(x,1e-5))` → 500×128.
- Backbone: EfficientNet-B3 (timm, 1 input channel, from scratch), spatial embeddings.
- Heads: linear (on pooled emb, dropout 0.389) + ProtoPNet (spatial emb, **stop-grad**,
  orthogonality loss). Softmax CE with multi-hot targets normalized to sum 1.
- Mixup: beta-binomial #signals (max 5, α=15.09, β=12.84), Dirichlet weights (c=5.73).
- Adam, lr 2.98e-4.
- MetaPerch: + 3 MLP heads above on pooled embedding; optional gradient reversal layer.

### Metadata exploration findings (`notebooks/01_birdset_metadata.ipynb`)

- XCL: location 98%, local time 93% (mostly rounded to :00/:30), background species 31%
  (XCM 37%), call type 98% (free text, ~10k tokens), sex 15%, quality 100% (A–C only).
  `microphone`/`source` are constant. **No date → no season** without an XC-API join on `xc_id`.
- S2 L7 on XCL = 8,465 classes, 47% of cells have <10 recordings.
- Shuffle-corrected information gain about species: location 1.90 bits ≫ call type 0.59
  > sex 0.29 > day part 0.26 > quality 0.07.
- Training recordings within 500 km of test sites: UHH 492, NES 5k, PER 6.7k vs. HSN 8.4k.
  NBP test set has no coordinates.

## 4. Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Prototype: model, frontend, metadata encoders, metadata-aware mixup, masked multi-task loss, train loop; synthetic-data smoke test | `pytest` green, loss decreases on CPU — **this commit** |
| M1 | Data: BirdSet XCM download → 32 kHz shards + metadata table (S2 L7, background, daypart); XC API join for dates/season; availability stats vs Fig 4 | metadata table + coverage report |
| M2 | Eval harness: BirdSet test loaders, ROC-AUC/cmAP; BEANS probes; validate with Perch 2.0 embeddings | Perch 2.0 numbers within ~0.01 of Tables 2–3 |
| M3 | Small pilot (GPU): BioBaseline vs MetaPerch on XCM, ~50k steps, 1 seed | both train stably; first Δ estimate |
| M4 | Main result: 3–5 seeds each, BirdSet + BEANS | mean ± std table vs paper |
| M5 | Ablations: single-metadata (Fig 7c), adversarial vs standard, metadata fraction (Fig 7b), mixup variants (Tab 5b) | plots |
| M6 (optional) | Scale to XCL; WABAD | — |

## 5. Known gaps / assumptions to track

- Our baseline won't match absolute numbers (less data, fewer steps); compare **Δs**.
- Day-part boundaries ("broad boundaries") unspecified — we use dawn 04–08, day 08–17,
  dusk 17–21, night otherwise (only matters for ablations; not in final MetaPerch).
- Season is meteorological by hemisphere (N: MAM/JJA/SON/DJF; S shifted 6 months).
- ProtoPNet prototypes/class not stated in the paper — default 4 (configurable).
- Empty background-species list treated as *missing*, not "no background species"
  (paper: "absence of background annotations does not imply absence").
- Metadata multi-hot targets are normalized to sum 1 (same as species), assumed.
- No Vizier: we use the paper's reported optimum (Table A3) as-is.
