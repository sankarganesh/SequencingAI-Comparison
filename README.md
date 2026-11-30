# Empirical Comparison of Sequencing AI Algorithms for Six Real-World Problems

Code, data and results for the paper of the same name.

Four sequencing algorithms — Selective State Space Duality (SSD), Quiet-STaR,
ReST-MCTS and Lookahead Decoding — are compared across six real-world
prediction problems under the QCSRQISV framework: eighteen metrics organised
in five levels, every metric computed on held-out data.

The headline result: six problems produced six apparent winners, and only two
survived both robustness checks.

> DOI: [10.5281/zenodo.24680678](https://doi.org/10.5281/zenodo.24680678)

## Requirements

- **Java 11 or later** — the published results were produced with OpenJDK 26.0.1
- **Python 3** — for the dataset scripts only
- No external libraries. Standard library only, in both languages.

## Build and run

```bash
# compile
mkdir -p build
javac -d build $(find src -name '*.java')

# single run: all six problems, all eighteen metrics
java -cp build app.Main

# repeated-split study: 20 redrawn splits x 7 weighting schemes
java -cp build app.SeedStudy
```

`app.SeedStudy` takes roughly 25 minutes per run on a modern laptop.

## Folders

| Folder | Contents |
|---|---|
| `src/` | the four algorithms, the eighteen metrics, the weighting schemes, the runner |
| `scripts/` | Python scripts that fetch or rebuild each dataset |
| `data/` | the three datasets whose licences permit redistribution |
| `output/` | all results reported in the paper |

## Datasets

Three are included here. Three are not, because their licences do not permit
redistribution or no licence is stated — for those, run the script and it
rebuilds the exact file used in the study.

| Problem | Records | Features | Source | Licence | In repo? |
|---|---:|---:|---|---|---|
| Air Quality Index | 30 | 2 | Open-Meteo Air Quality API (CAMS) | CC BY 4.0 | yes |
| Financial Inclusion | 158 | 6 | World Bank Global Findex and WDI | CC BY 4.0 | yes |
| Claim Settlement | 3,000 | 9 | CFPB Consumer Complaint Database | US public data | yes |
| Customer Expectation | 1,172 | 85 | CoIL Challenge 2000 (via UCI, DOI 10.24432/C5630S) | non-commercial research and education only | no — run `build_expectation_dataset.py` |
| Agent Communication | 2,000 | 9 | avis-assurance.fr reviews, via `mlouward/insurance-reviews-nlp` | none stated | no — run `build_insurance_dataset.py` |
| Fraud Detection | 1,846 | 22 | carclaims, via `Rashmi-77/Vehicle-Insurance-Fraud-Detection` | none stated | no — run `build_fraud_dataset.py` |

```bash
python3 scripts/build_expectation_dataset.py
python3 scripts/build_insurance_dataset.py
python3 scripts/build_fraud_dataset.py
```

Each script records its source URL in its header comment.

**Known limitation.** `build_insurance_dataset.py` and
`build_fraud_dataset.py` pull from third-party GitHub repositories that carry
no licence and no guarantee of persistence. Both resolved and reproduced the
study's datasets byte-for-byte when last checked (30 November 2026), but
either could move or disappear.

## Reproducing the paper's numbers

| Output file | Backs |
|---|---|
| `output/combined/all_problems_combined.txt` | Tables 4, 5, 6; Figures 1, 2, 3; Sections 5.1 and 5.2 |
| `output/seedstudy/repeated_splits_20_seeds.txt` | Table 7; Section 5.3 — the canonical reported run |
| `output/seedstudy/repetitions/repetition_1..6.txt` | Table 8; Sections 5.4 and 7 — the six-repetition stability study |

The train/test split is seeded (`BASE_SEED = 4242`), so the splits repeat
exactly. The three cost metrics — Time, Space and Energy Complexity — are
measured on the host machine and will differ on different hardware. This is
why the paper reports a no-cost diagnostic alongside the seven weighting
schemes.

## Method, in brief

- Each dataset is divided by a **stratified 70/30 split** before anything else
  touches it.
- The scaler is fitted on the **training half only**, so no held-out record
  influences training.
- A **competence gate** at R² = 0 screens out any algorithm that cannot beat
  the mean baseline. It is non-compensatory: no strength on other metrics
  rescues a failure here.
- Weights are varied across **seven schemes** — Equal, three Splits, Entropy,
  CRITIC and AHP — to test whether a ranking holds.

## Citing

Please cite the paper, and the Zenodo DOI above for the code and data.

## Licence

Source code and scripts: MIT — see `LICENSE`.
Datasets: each carries its own licence, as listed in the table above.
