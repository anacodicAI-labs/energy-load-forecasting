# EnsembleCI: Ensemble Learning for Carbon Intensity Forecasting

## 1. CITATION (verbatim)
- Authors in order: Leyi Yan (University of Waterloo); Linda Wang (University of Waterloo); Sihang Liu (University of Waterloo); Yi Ding (Purdue University). (p. 1)
- Corresponding author: Yi Ding, yiding@purdue.edu. (p. 1 footnote)
- Title: "EnsembleCI: Ensemble Learning for Carbon Intensity Forecasting" (p. 1)
- Venue: The 16th ACM International Conference on Future and Sustainable Energy Systems (E-ENERGY '25), June 17-20, 2025, Rotterdam, Netherlands. ACM, New York, NY, USA, 5 pages. (p. 1, ACM Reference Format)
- Year: 2025 (p. 1)
- DOI: https://doi.org/10.1145/3679240.3734630 (p. 1)
- ACM ISBN: 979-8-4007-1125-1/2025/06 (p. 1)
- arXiv ID: arXiv:2505.01959v2 [cs.LG] 6 May 2025 (p. 1 sidebar)
- VERSION: BOTH. Published camera-ready (ACM Reference Format, DOI, ISBN, CC-BY license, E-ENERGY '25) AND arXiv preprint v2 dated 6 May 2025 [cs.LG]. (p. 1)
- Code/data: https://github.com/emmayly/EnsembleCI (Abstract, p. 1)

## 2. PROBLEM
- Quantity predicted: carbon intensity (CI), CONTINUOUS, in gCO2e/kWh. Generation-based definition of CI (accounts for average carbon emissions from power generation at each source). (Abstract; §1, p. 1)
- Horizon: multi-day, up to 96 hours (4 days) into the future, hourly resolution. (§1, p. 1; §4.1, p. 4)
- Decision made with it: load shifting and workload scheduling to reduce operational carbon emissions of computing and energy systems. (§1, p. 1)
- Test systems / grids: 11 regional grids, 6 in US and 5 in EU (Table 1, p. 2): CISO (CA, avg CI 230); PJM (IL, MI, IN, OH, PA, NJ, DE, DC, KY, WV, VA, NC; 398); EPE (TX, NM; 540); ISNE (ME, VT, NH, MA, CT, RI; 298); ERCOT (TX; 371); MISO (MN, WI, IA, IL, IN, MI, AR, MS, LA, KY, ND, TX, MO; 485); DE (Germany; 333); SE (Sweden; 23); ES (Spain; 125); NL (Netherlands; 263); PL (Poland; 704). Avg CI in gCO2e/kWh, 2024. (Table 1, p. 2)
- Dataset: CarbonCast v3.0 dataset. (§4.1, p. 4)
- Contingency order (N-1/N-2/N-k): NOT FOUND (paper is CI forecasting, not contingency screening).
- Active constraints (voltage/thermal/stability/feasibility): NOT FOUND.

## 3. GUARANTEE
- PER-CASE or POPULATION: POPULATION-level, empirical only. Reports average MAPE across grids/runs. No per-case guarantee. (§4.2, p. 4)
- DETERMINISTIC or STATISTICAL (prob 1-alpha): NEITHER. No formal statistical or deterministic guarantee stated. No (1-alpha) coverage claim. (whole paper)
- Assumptions (exchangeability/i.i.d./convexity/etc.): NOT FOUND. No formal assumptions stated.
- What EXACTLY is bounded: NOTHING. No theorem, proposition, or bound stated. No numbered theoretical results in paper.
- Prediction intervals / ensemble variance as uncertainty: NOT FOUND. EnsembleCI produces POINT forecasts of CI via weighted stacking; it does not output prediction intervals and does not use ensemble variance/disagreement as a calibrated uncertainty signal. (§3, p. 3; §4.2, p. 4)
- Calibration: NOT FOUND (no conformal or other calibration of intervals). Ensemble weights are "optimized during training and remain static post-deployment"; periodic retraining suggested for adaptation. (§3, Model Adaptability, p. 3)
- Relative to what: MAPE computed against groundtruth CI (historical 24-hour groundtruth carbon intensity values used as reference). (§4.1, p. 4)
- COST (conservatism/FP rate/coverage loss/restricted architecture): Restricted architecture note only: CarbonCast excluded as a sublearner because its two-tier design cannot integrate into the end-to-end EnsembleCI; a uni-tier CarbonCast sublearner left as future work. (§3, Sublearner selection, p. 3). No coverage/FP cost (no intervals).

## 4. HEADLINE NUMBERS
- Speedup: NOT FOUND. No runtime/speedup metric or formula reported (paper emphasizes accuracy, not speed; "end-to-end architecture that streamlines training and prediction across redundant computations" is qualitative). (§1, p. 1)
- Charges for data gen: N/A — uses existing CarbonCast v3.0 dataset (§4.1, p. 4). NOT quantified.
- Charges for training: mentioned qualitatively (each sublearner trained independently, base + stacking stages) but no training cost/time reported. NOT FOUND (numeric).
- Charges for calibration: NOT FOUND (no calibration stage).
- Charges for verification: NOT FOUND.
- Baseline: CarbonCast [26, 27] (state-of-the-art, two-tier NN then CNN-LSTM). Also internally compared vs LightGBM, CatBoost, NN (and tested XGBoost, Random Forest which underperformed). (§2.3, p. 2; §3, p. 3; Fig 4, p. 3)
- Error metric definition: MAPE (mean absolute percentage error), lower is better. (§2.1, p. 2; §4.1, p. 4)
- Headline accuracy (Abstract/§1): EnsembleCI achieves lowest MAPE in almost all grids; improves prediction accuracy by average 19.58% (Abstract). CarbonCast achieves lowest MAPE in at most 1 grid. (Abstract; §1, p. 1)
- Day-1 to day-4 relative improvement over CarbonCast: 18.1%, 17.13%, 19.69%, 23.4%. (§1, p. 1; §4.2, p. 4)
- Average MAPE (%) over all 11 grids (Table 2, p. 4): EnsembleCI = 5.92 (d1), 8.16 (d2), 9.08 (d3), 9.56 (d4); CarbonCast = 7.05, 9.62, 11.12, 12.48.
- # grids where each has lowest MAPE (Table 2, p. 4): EnsembleCI = 10 (d1), 11 (d2), 11 (d3), 11 (d4); CarbonCast = 1, 0, 0, 0.
- Long-term robustness: average day-4 MAPE increase EnsembleCI 3.63% vs CarbonCast 5.43%. (§4.2, p. 4)
- DE example: EnsembleCI MAPE 11.57 (d1) -> 14.23 (d4), total increase 2.66%; CarbonCast 10.45 (d1) -> 24.7 (d4), increase 14.25% (~5x greater than EnsembleCI). (§4.2, p. 4; Table 2, p. 4)
- CISO d1: EnsembleCI 6.67, reduces error by 31.32% vs CarbonCast 9.57. (§4.2, p. 4; Table 2)
- PJM d4: EnsembleCI 4.19, 38.88% improvement vs CarbonCast 6.85. (§4.2, p. 4; Table 2)
- Full Table 2 (MAPE %, EnsembleCI d1/d2/d3/d4 | CarbonCast d1/d2/d3/d4), p. 4:
  - CISO: 6.67/8.89/9.73/10.15 | 9.57/13.07/14.58/15.87
  - PJM: 2.43/3.24/3.78/4.19 | 3.25/4.76/5.96/6.85
  - EPE: 1.13/1.19/1.22/1.22 | 1.68/1.74/1.75/1.76
  - ISNE: 3.74/5.1/5.63/5.94 | 4.8/6.02/6.69/7.28
  - ERCOT: 7.69/10.3/10.86/11.23 | 8.87/10.98/11.88/12.67
  - MISO: 4.61/6.64/7.65/7.91 | 5.87/7.2/7.75/8.26
  - DE: 11.57/13.7/13.93/14.23 | 10.45/14.86/18.69/24.7
  - SE: 6.78/9.17/10.2/10.37 | 8.87/12.2/13.9/15.03
  - ES: 11.41/19.15/23.32/25.55 | 13.93/20.05/23.86/25.81
  - NL: 5.68/7.73/8.68/9.33 | 6.44/9.63/11.82/13.31
  - PL: 3.43/4.67/4.87/4.99 | 3.87/4.9/5.39/5.78
- Fig 4 (internal comparison of LightGBM/CatBoost/NN vs CarbonCast): three tested predictors outperform CarbonCast in 10 grids; average MAPE improvements 17.57%, 16.49%, 15.84% respectively. MAPE standard deviations lower than CarbonCast: LightGBM 0.051, CatBoost 0.0528, NN 0.0566 vs CarbonCast 0.0574 (more consistent). (§3, p. 3)
- Interval/coverage metrics (PICP, MPIW, coverage vs nominal): NOT FOUND (no intervals produced).
- Reproducibility: results are the average of five runs (§4.1, p. 4). No explicit random-seed values given (NOT FOUND). No error bars in Table 2; MAPE standard deviations reported only in §3/Fig 4 for the three sublearners vs CarbonCast (0.051, 0.0528, 0.0566, 0.0574).

## 5. THRESHOLDS AND LIMITS
- Numeric decision thresholds: NOT FOUND (no classification/deferral threshold; regression task).
- Architecture hyperparameters (NN sublearner): FastAI Tabular Model, input layer + three fully connected layers; first two layers use ReLU, batch normalization, dropout, with 200 and 100 neurons; final layer outputs a single prediction value. (§3, p. 3) Justification/source: FastAI [22]; no sweep reported.
- Forecast structure: two models — Day-1 model (initial 24h) and Day 2-4 model (subsequent 24h); each has 24 sub-models, each sub-model predicts CI for one hour; Day 2-4 model applied recursively across three iterations to generate next 72 hours. (§3, Implementation, p. 3)
- Threshold sweeps / sensitivity study: NOT FOUND.

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]
- Distribution of errors: reported as per-grid MAPE across 11 grids and 4 forecast days (Table 2, p. 4; Fig 2, Fig 4). No histograms/quantiles of residuals. (p. 3-4)
- Ensemble disagreement / variance reported: NOT FOUND as an uncertainty signal. Related quantity: MAPE standard deviation ACROSS the three sublearner models (0.051 LightGBM, 0.0528 CatBoost, 0.0566 NN vs 0.0574 CarbonCast) used to argue consistency, NOT inter-agent spread on a per-forecast basis. (§3, p. 3)
- Ensemble disagreement related to prediction error: NOT FOUND (no such correlation analysis).
- Which regions/times highest error (CarbonCast baseline, §2.1, p. 2): ES highest average MAPE 21.03% (23.86% and 25.81% on latter days); CISO 13.27%, ERCOT 11.1%, DE 17.18%, NL 10.3%, SE 12.5% moderate; PJM 5.21%, EPE 1.73%, ISNE 6.2%, MISO 7.27%, PL 4.99% lowest. (§2.1, p. 2)
- Energy-mix explanation of error (§2.2, p. 2): High-renewable grids harder to forecast. ES: 24.36% wind, 13.17% hydro, 25.55% solar -> MAPE ranges 13.93% to 25.81%. EPE: 90.12% natural gas -> MAPE 1.68% to 1.76% (fossil-heavy grids more accurate). Fig 3 shows energy source mixes for 11 grids in 2024.
- Error growth over horizon: EnsembleCI errors grow more slowly with horizon than CarbonCast (DE: +2.66% total vs CarbonCast +14.25%, ~5x). (§4.2, p. 4)
- Where errors fall (shallow/severe): NOT FOUND (no severity classification).

## 7. SAMPLING / DATA GENERATION
- Data source: historical, CarbonCast v3.0 dataset. (§4.1, p. 4)
- Time span / split — US grids (6): training 2019 through first half of 2022; testing second half of 2022. EU grids (5): training 2019 through first half of 2021; testing second half of 2021. (§4.1, p. 4)
- Input features: historical 24-hour groundtruth CI; historical 24-hour energy source production data (used only for day-1 forecasts); future 24-hour datetime features (sin/cos transformations of hour of day, day of year, and day of week); 24-hour weather forecasts. (§4.1, p. 4)
- Fairness adjustment: for both CarbonCast and EnsembleCI they REMOVE the one-day-ahead source production predictions and instead use external forecasts from OASIS [8] and ENTSO-E [16]. (§4.1, p. 4)
- Oversample near a boundary / importance sampling: NOT FOUND (standard chronological historical split).
- Number of points/solves, acceptance rate, convergence filtering: NOT FOUND (no simulation/solve sampling; historical time series).
- Runs: average of five runs. (§4.1, p. 4)
- Sublearners selected: LightGBM [24], CatBoost [14], NN (FastAI Tabular [22]); also tested XGBoost [12] and Random Forest [7] which underperformed. CarbonCast NOT included as sublearner. (§3, p. 3)
- Ensembling strategy: multi-layer stacking inspired by AutoGluon [17]; two stages — Base stage (each sublearner trained on raw features) and Stacking stage (each sublearner takes concatenation of raw features + base-stage predictions); final prediction aggregates stacking-stage outputs in a weighted manner via ensemble selection [10]. Implemented on AutoGluon [17]; preprocessing/eval via scikit-learn [29]. (§3, Figure 5, p. 3)
- Feature importance method: permutation importance [5]. Table 3 (p. 4) top-3 features for CISO, MISO, DE: CISO and DE dominated by hist_solar, forecast_dswrf, hist_CI; MISO prioritizes hist_coal and hist_wind. (§4.3, p. 4)

## 8. WHAT THEY CITE THAT MATTERS
- Selective prediction / reject / abstention: NOT FOUND.
- Conformal prediction: NOT FOUND.
- Ensemble uncertainty / disagreement-based uncertainty:
  - [10] Rich Caruana, Alexandru Niculescu-Mizil, Geoff Crew, and Alex Ksikes. Ensemble selection from libraries of models. In Proceedings of the Twenty-first International Conference on Machine Learning (ICML), 2004.
  - [23] D. Jimenez. Dynamically weighted ensemble neural networks for classification. In IEEE International Joint Conference on Neural Networks Proceedings. IEEE World Congress on Computational Intelligence (Cat. No.98CH36227), volume 1, pages 753-756 vol.1, 1998.
  - [33] Kai Ming Ting and Ian H. Witten. Stacking bagged and dagged models. In Proceedings of the Fourteenth International Conference on Machine Learning (ICML), 1997.
  - [6] Leo Breiman. Bagging predictors. Machine learning, 24:123-140, 1996.
  - [19] Yoav Freund, Robert E Schapire, et al. Experiments with a new boosting algorithm. In icml, volume 96, pages 148-156. Citeseer, 1996.
  - [30] Saeed Shafiean and Mohammad Zulkernine. Multi-layer stacking ensemble learners for low footprint network intrusion detection. Complex & Intelligent Systems, 2023.
- Carbon intensity forecasting (CarbonCast etc.):
  - [26] Diptyaroop Maji, Prashant Shenoy, and Ramesh K Sitaraman. Multi-day forecasting of electric grid carbon intensity using machine learning. In Proceedings of the 9th ACM International Conference on Systems for Energy-Efficient Buildings, Cities, and Transportation (BuildSys), 2022.
  - [27] Diptyaroop Maji, Prashant Shenoy, and Ramesh K Sitaraman. Multi-day forecasting of electric grid carbon intensity using machine learning. ACM SIGENERGY Energy Informatics Review, 3(2):19-33, 2023.
  - [1] Electricity Maps. https://app.electricitymaps.com/map/.
  - [2] WattTime. https://watttime.org/.
  - [25] Amy Li, Sihang Liu, and Yi Ding. Uncertainty-aware decarbonization for datacenters. In Workshop on Sustainable Computer Systems (HotCarbon), 2024. [uncertainty-related]
  - [11] D. Chaturvedi and Ison Singh. Solar power forecasting: A review. 07 2016.
- Permutation feature importance:
  - [5] Andre Altmann, Laura Tolosi, Oliver Sander, and Thomas Lengauer. Permutation importance: a corrected feature importance measure. Bioinformatics, 2010.
- Security boundary proximity / loadability margin: NOT FOUND.
- Contingency screening with ML: NOT FOUND.
- Deferral/abstention rate vs threshold/margin: NOT FOUND.
- Sublearner algorithm refs: [24] Ke et al. LightGBM (NeurIPS 2017); [14] Dorogush et al. CatBoost (arXiv:1810.11363, 2018); [22] Howard & Gugger. Fastai (Information, 2020); [12] Chen & Guestrin. XGBoost (KDD 2016); [7] Breiman. Random forests (Machine learning, 2001); [17] Erickson et al. AutoGluon-Tabular (arXiv:2003.06505, 2020); [15] Dorogush et al. CatBoost fighting biases (arXiv:1706.09516, 2017); [29] Pedregosa et al. Scikit-learn (JMLR, 2011).

## 9. RED FLAGS (yes/no + anchor)
- PER-CASE guarantee for contingency screening: No — not a contingency-screening paper; no per-case guarantee. (whole paper)
- Screens UNDER-VOLTAGE: No — NOT FOUND (regression CI forecasting, no voltage). 
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically: No — no deferral/screening mechanism. (whole paper)
- Relates abstention/deferral rate to DENSITY/MASS near a threshold: No — NOT FOUND. Nearest analogue: relates forecasting error to renewable-energy share of the generation mix (higher renewables -> higher MAPE), §2.2, p. 2, but this is not threshold-density.
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed: No / NOT FOUND. No speedup-vs-miss-rate tradeoff framing exists; paper reports MAPE accuracy improvements only (e.g., avg 19.58%, day-4 23.4% over CarbonCast). (§1, §4.2)

## 10. UNCERTAIN
- Some Table 2 decimal digits were transcribed from a dense typeset table (e.g., ISNE d2 "5.1", DE d2 "13.7"); trailing zeros may be rendered as one digit. Values believed correct but verify against p. 4 if used for precise reproduction.
- Fig 2 per-grid MAPE percentages (§2.1) are read from both the text prose and the bar chart; text-quoted values used where available.
- PJM state list in Table 1 read as "IL, MI, IN, OH, PA, NJ, DE, DC, KY, WV, VA, NC" — last entries dense; verify "NC" vs "NA" on p. 2 if load-bearing.
- MISO 2024 avg CI read as 485 gCO2e/kWh; dense row, verify if load-bearing.
