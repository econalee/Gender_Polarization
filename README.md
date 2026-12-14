# Replication materials

"Beyond Male Backlash: Gender Attitudes and Partisan Evaluations among Young South Koreans, 2020–2026," *Asian Survey* (forthcoming)

## Contents

- `data/` — the four survey waves (2020, 2022, 2025, 2026), limited to the variables used in the article, and `codebook.csv`
- `build_data.py` — how the data files were derived from the original survey files
- `analysis.py` — the estimates and figures reported in the article and its Supplementary Materials
- `analysis.R` — the same estimates in R, plus the measurement-invariance tests
- `results/` — the output of the two analysis scripts

## Running

```
pip install numpy pandas scipy statsmodels matplotlib
python analysis.py
Rscript analysis.R
```

`analysis.R` needs the packages `sandwich` and `lavaan` and is run from this folder. Results are written to `results/python/` and `results/R/`. Each file is named after the table or figure it reproduces; files beginning with `text_` hold numbers reported only in the text.

Versions used: Python 3.13 (numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2) and R 4.3.3 (sandwich 3.1-0, lavaan 0.6-17).

## Data

The surveys were commissioned by the Institute for Demographic Change and Sustainable Democracy, Hankuk University of Foreign Studies (https://sustaindemo.hufs.ac.kr/), and fielded online by Global Research. Each file has one row per respondent (N = 1,236, 1,149, 1,500, and 1,500) and contains only the variables used in the article, coded as described in `data/codebook.csv`. Question wording is given in Supplementary Table S2.

The original survey files cover many topics beyond this article and remain the property of the Institute. They are not publicly available, so `build_data.py` documents the recoding but cannot be run with these materials alone.

## Terms of use

The data are provided for verifying the results reported in the article. Any other use, and any redistribution, requires the permission of the Institute.
