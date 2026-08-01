# CarbonCast: Multi-Day Forecasting of Grid Carbon Intensity

## 1. CITATION (verbatim)
- Authors (paper order, exact): Diptyaroop Maji; Prashant Shenoy; Ramesh K. Sitaraman (title block, p. 1)
- Affiliation for all three: University of Massachusetts Amherst, Amherst, Massachusetts, USA (p. 1)
- Title (exact): "CarbonCast: Multi-Day Forecasting of Grid Carbon Intensity" (p. 1)
- Venue: The 9th ACM International Conference on Systems for Energy-Efficient Buildings, Cities, and Transportation (BuildSys '22), November 9-10, 2022, Boston, MA, USA (ACM Reference Format, p. 1)
- Proceedings publisher: ACM, New York, NY, USA (p. 1)
- Page count in proceedings: 10 pages (ACM Reference Format, p. 1); printed page numbers 198-207
- Year: 2022 (p. 1)
- DOI: https://doi.org/10.1145/3563357.3564079 (p. 1)
- ACM ISBN: 978-1-4503-9890-9/22/11 (copyright block, p. 1)
- arXiv ID: NOT FOUND (no arXiv identifier on the PDF)
- VERSION: Published (ACM proceedings camera-ready). "(c) 2022 Copyright held by the owner/author(s). Publication rights licensed to ACM." (p. 1). This is the ACM published version, not an arXiv preprint.

## 2. PROBLEM
- Quantity predicted: continuous value - average grid carbon intensity of electricity, in g/kWh (units grams/kWh) (Abstract, p. 1; §2.3, p. 3)
- Forecast horizon: multi-day, up to 96 hours (4 days), hourly granularity (Abstract, p. 1; §3.1, p. 4)
- Two-tier: Tier 1 predicts hourly electricity generation (in MW) per source for next 96 hours; Tier 2 predicts hourly carbon intensity (§3.1-3.3, pp. 4-5)
- Decision the forecast supports: demand-side carbon-aware scheduling - when to shift/defer load, where to shift, and to what hours (§1, p. 1). Examples: smart EV charging, deferring laundry, intelligent battery charging, scheduling long-running cloud jobs, interruptible batch/ML workloads (§1, p. 1)
- Test systems / bus & branch counts: NOT FOUND (this is a data-driven grid-region carbon paper, not a power-flow network model). Regions studied: 6 regions - US: California (CISO), Pennsylvania-Jersey-Maryland Interconnection (PJM), Texas (ERCOT), New England (ISO-NE); Europe: Sweden (SE), Germany (DE) (§2.1, p. 2)
- Contingency order (N-1/N-2/N-k): NOT FOUND
- Active constraints (voltage/thermal/stability/feasibility): NOT FOUND

## 3. GUARANTEE
- This paper provides NO formal guarantee. There is no theorem, proposition, or lemma. Performance is empirical (MAPE on held-out data) only.
- PER-CASE or POPULATION: NOT FOUND (no guarantee stated). Reported errors are population/aggregate error statistics (mean/median/percentile MAPE), not a per-case bound (Tables 4, 5).
- DETERMINISTIC or STATISTICAL: NOT FOUND (no probabilistic coverage claim; no 1-alpha statement anywhere).
- Assumptions (exchangeability/i.i.d./convexity/etc.): NOT FOUND. Modeling simplifications stated instead: imports/exports ignored when computing carbon intensity (§2.3, p. 3); unreported sources lumped as "other" with an approximate CEF (§2.1, pp. 2-3); CEF of "other" assumed same across all regions (§2.2, p. 3); weather variables assumed constant across the 3 hours of the 3-hourly forecast (§4.1, p. 6).
- What EXACTLY is bounded (verbatim theorem): NOT FOUND. No theorem/proposition exists.
- Guarantee relative to what ground truth: N/A - no guarantee. Evaluation ground truth = actual/observed average carbon intensity computed via Eq. 1 from actual source mix (§2.3 Eq. 1, p. 3; §4.1, p. 6). Note the "ground truth" itself is a surrogate: it is Eq. 1 applied to reported generation with imports/exports ignored and standardized median CEFs (Table 1), not a directly measured emissions figure.
- Cost of guarantee: N/A (no guarantee).

## 4. HEADLINE NUMBERS
- Primary accuracy metric: MAPE (Mean Absolute Percentage Error) (§4.1, p. 6)
- 96-hour aggregate MAPE range across regions: 4.80 - 13.93% (direct emission factors) (Abstract, p. 1; §4.3, p. 8). Same 4.80-13.93% quoted in §4.3 header (p. 8).
- Average 96-hour MAPE across all regions: 9.96% (direct) / 8.63% (lifecycle) (§1 "Improving the state-of-the-art", p. 2; §4.3, p. 8; Conclusions, p. 7)
- Day-wise MAPE range across regions: 3.44 - 17.52% (direct) / 3.69 - 15.55% (lifecycle) (§4.3, p. 8)
- Improvement over state-of-the-art: average MAPE reduction of 14.38% (direct) / 11.91% (lifecycle) over current SOTA across all regions (Abstract, p. 1; §1, p. 2; §4.5, p. 6; Conclusions, p. 7)
- 90th-percentile MAPE improvement of CarbonCast vs non-hierarchical eq-based approach: 18.39% (day1), 15.83% (day2), 23.47% (day3), 25.57% (day4) with direct factors; 21.64% (day4) with lifecycle - averaged across regions (§4.2.2, p. 4)
- Per-region 96-hour MAPE, DIRECT factors (Table 4, p. 5): CISO mean 13.37 / median 11.96 / 90th 22.21 / 95th 25.99; PJM 4.80 / 4.04 / 8.10 / 9.70; ERCOT 11.13 / 8.76 / 21.25 / 27.17; ISO-NE 6.46 / 5.55 / 11.33 / 13.50; SE 10.07 / 8.54 / 17.78 / 20.39; DE 13.93 / 11.30 / 24.34 / 29.99
- Per-region 96-hour MAPE, LIFECYCLE factors (Table 5, p. 5): CISO 11.45 / 9.91 / 18.58 / 24.27; PJM 5.29 / 4.51 / 8.74 / 10.17; ERCOT 11.14 / 8.40 / 21.44 / 28.85; ISO-NE 6.41 / 5.50 / 10.96 / 13.29; SE 5.78 / 5.12 / 9.47 / 11.36; DE 11.72 / 9.16 / 20.90 / 27.60
- Speedup: NOT FOUND as a "speedup" ratio. Paper reports absolute runtime, not a speedup vs a baseline. Runtime (commodity hardware, §4.6, p. 6): Tier-1 = 2 secs/epoch, limited to 100 epochs -> at most 200 secs to train; forecasting six months at a time ~30 secs; single 96-hour forecast 0.15 secs on average; Tier-1 runtime upper bound ~4 mins. Tier-2 = 9 secs/epoch, max 100 epochs -> at most 15 mins to train; a 4-day forecast takes 0.5 secs on average. Total ~20 mins, most of it training. DACF-replacement mode: ~20 mins on day one, <1 sec on days 2-n (§4.6, p. 6).
- Does runtime charge for data generation? NOT FOUND explicitly (data is publicly downloaded per Table 2; no generation-solve cost charged).
- Does runtime charge for training? YES - training dominates the ~20 min total (§4.6, p. 6).
- Does runtime charge for calibration/verification solves? NOT FOUND (no conformal calibration or verification-solve stage exists).
- Baseline the improvement is measured against: two SOTA baselines - SOTA1 = Bokde et al. [15] (seasonal-trend-noise decomposition + FFNN/ARIMA recombination; they implement a representative Seasonal-ARIMA (SARIMA) at 96-hour horizon); SOTA2 = DACF [11] (Day-Ahead Carbon intensity Forecasting; per-source forecast + Eq. 1) (§4.5, p. 5)
- Error rates (FN/FP/missed violation/recall/precision/coverage): NOT FOUND. No classification or violation-detection task; these do not apply.
- Accuracy metrics reported: MAPE (%). MAE/RMSE/R^2 as reported metrics: NOT FOUND (RMSE is used only as the training LOSS function, §4.1, p. 6, not reported as a result). MAPE units = percent; carbon intensity units = g/kWh.
- Reproducibility: "CarbonCast uses stochastic methods, we take an average of three runs whenever we report the values." (§4.1, p. 6). n = 3 runs, mean reported. Error bars / variance across the 3 runs: NOT FOUND. Random seeds: NOT FOUND.

## 5. THRESHOLDS AND LIMITS
- Numeric operational limits (voltage pu, thermal MVA): NOT FOUND (no network limits in this paper).
- Carbon emission factors used (Table 1, p. 3, g/kWh), Lifecycle / Direct:
  - Coal 820 / 760; Oil 650 / 406; Natural gas 490 / 370; Nuclear 12 / 0; Solar 45 / 0; Wind 11 / 0; Hydro 24 / 0; Other 700 / 575; Biomass 230 / 0; Geothermal 38 / 0 (Table 1, p. 3)
- Justification of CEF values: standardized median CEFs taken from references [5, 6]; CEFs are treated as an input to CarbonCast, not derived by it; "Determining CEFs is a separate problem" (§2.2, p. 3). "Other" CEF assumed same across all regions (§2.2, p. 3).
- Limit sweeping: NOT FOUND (no limit swept). They DO sweep input noise (see §6).

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]
- Distribution of outcomes vs a limit / margin distribution / proximity index / security distance: NOT FOUND (no limit or security concept in the paper).
- CDF plots of MAPE (Fig. 6, p. 4): they report full CDF curves of MAPE for CarbonCast vs non-hierarchical, per day (Day1 0-24h, Day2 24-48h, Day3 48-72h, Day4 72-96h). Quantitative point extracted: 90th-percentile MAPE improvements listed in section 4 above. Curve numeric values otherwise: NOT FOUND (only qualitative "CarbonCast CDF becomes better than eq-based approach from day two onwards", §4.2.2, p. 4).
- Percentile MAPE values are tabulated (90th, 95th percentile) in Tables 4 & 5 (p. 5) - transcribed in section 4 above.
- Which buses/branches/regions most often critical: NOT FOUND (no bus/branch concept). Region-level pattern instead: MAPE is higher in regions with more solar+wind penetration; Fig. 10 (p. 5) shows positive correlation between solar+wind generation % and MAPE (ISO-NE and PJM low error ~5-6%, CISO and DE high ~13-14%) (§4.3, p. 5).
- Where errors fall relative to a limit (shallow vs severe miss): NOT FOUND (no limit). General error behavior: MAPE increases with forecasting period / day index (§4.3, p. 5; Fig. 9, p. 4 shows forecasts get progressively worse for longer horizons).

## 7. SAMPLING / DATA GENERATION
- Data are HISTORICAL / observational, not simulated or sampled from a distribution (§4.1, Table 2, p. 6).
- Data sources (Table 2, p. 6): Historical source mix - EIA [1] (US), ENTSOE [18] (EU); Day-ahead solar/wind forecasts - OASIS [3] for CISO / N/A for other US, ENTSOE [18] (EU); 96-hour weather forecasts - NCEP GFS ds084.1 [22] (all regions). Weather aggregated over region using bounding boxes from [7] and weighted-average procedure from [21] (§4.1, p. 6).
- Training/testing period: Tier-1 ANN trained on hourly historical source production Jan 1 - Dec 31 2019; predicts the remaining period; retrained every 6 months with new data (§4.1, p. 6). Tier-2 input data = Jan 1 2020 - Dec 31 2021, hourly (§4.1, p. 6). Overall data considered 2019-2021 (§4.1, p. 6).
- Train-validation-test split: 50%-25%-25% (§4.1, p. 6).
- Sliding-window training: at each ~1-hour step, model looks at most recent 24 hours as input and next 24 hours as labels (§4.1, p. 6). During testing, predict next 96 hours 24 hours at a time; use actual data for day i-1 to predict day i first 24 hours, then feed forecasts forward until 96 hours reached (§4.1, p. 6).
- Deliberate oversampling near a boundary: NOT FOUND (no boundary sampling; observational data).
- Number of operating points / total solves / convergence-acceptance rate: NOT FOUND (not a solve-based dataset).
- Weather forecasts and generation/electricity data are hourly; weather given at 3-hour granularity, assumed constant across the 3 hours (§4.1, p. 6).

## 8. WHAT THEY CITE THAT MATTERS
- Selective prediction / reject option / abstention: NOT FOUND (no such references).
- Conformal prediction (any variant): NOT FOUND (no such references).
- Security boundary proximity / loadability margin / security regions / security distance: NOT FOUND.
- Contingency screening with ML: NOT FOUND.
- Deferral/abstention rate vs decision threshold/margin: NOT FOUND.
- Closest-adjacent references actually in this paper's reference list (carbon forecasting, not screening):
  - [11] D. Maji et al. 2021. DACF: Day-Ahead Carbon Intensity Forecasting of Power Grids Using Machine Learning. In Proceedings of the Thirteenth ACM International Conference on Future Energy Systems (e-Energy '22). ACM, New York, NY, USA. https://doi.org/10.1145/3538884.3538849 (p. 8, refs)
  - [13] K. Leerbeck et al. 2020. Short-term forecasting of CO2 emission intensity in power grids by machine learning. Applied Energy 277 (2021), 124676. (p. 8, refs)
  - [15] N. D. Bokde et al. 2021. Short-term CO2 emissions forecasting based on decomposition approaches and its impact on electricity market scheduling. Applied Energy 281 (2021), 116061. (p. 8, refs)
  - [20] Gordon Lowry 2018. Day-ahead forecasting of grid carbon intensity in support of heating, ventilation and air-conditioning plant demand response... Building Services Engineering Research and Technology 39, 6 (2018), 749-760. (p. 8, refs)

## 9. RED FLAGS
- Per-case guarantee for contingency screening? NO. No guarantee of any kind; no contingency screening (whole paper; no theorem).
- Screens for UNDER-VOLTAGE specifically? NO. Voltage is never discussed (whole paper).
- Explains mechanistically WHY a screening/deferral rate has a floor/ceiling? NO. There is no deferral/screening rate; N/A (whole paper).
- Relates abstention/deferral/screening rate to DENSITY/MASS of outcomes near a threshold? NO. Not addressed; there is no threshold, no abstention concept (whole paper). This is the key question and the answer is that the paper is silent on it.
- Reports better speed/safety tradeoff than 3.29x @ 4.72% missed, or 1.6x @ <1% missed? NOT COMPARABLE. Paper reports no speedup ratio and no "missed" rate. Its numbers are accuracy MAPE (avg 9.96% direct / 8.63% lifecycle over 96h; 14.38%/11.91% relative MAPE reduction vs SOTA) and absolute runtime (~20 min train, ~0.15-0.5 sec/forecast) (§4.3, §4.5, §4.6, pp. 5-6). No safety/miss tradeoff frontier exists.

## 10. UNCERTAIN
- Reference [5] appears in §2.2 as a CEF source ("[5, 6]") but the printed reference list entry [5] is "Francois Chollet. 2015. Keras. https://keras.io" - this looks like a citation-numbering inconsistency in the paper (Keras is the ML library). The CEF-source citation "[5, 6]" may be a typo; [6] = UK Dept for Business, Energy & Industrial Strategy GHG conversion factors 2021. Flagging as an in-paper ambiguity, not resolving it.
- Figures 6, 7, 8, 10, 11 numeric values were read from axis labels/annotations; exact underlying values beyond the annotated points (e.g., full Fig. 6 CDF curves, Fig. 8 per-noise-level MAPE bars) are not tabulated in text - treated as NOT FOUND where not annotated. Fig. 11 gradient annotations read as: crbn 0.29, h_sin 0.19, temp -0.1, dpt -0.14, dswrf -0.08, precip 0.09, nuclear_fcst -0.09, solar_fcst -0.33, nat_gas_fcst 0.18, wind_fcst -0.26 (Fig. 11, p. 5) - these are California direct-factor feature gradients; sign/magnitude read from the bar chart, verify against source if load-bearing.
- No random seeds or per-run variance reported despite averaging 3 runs (§4.1, p. 6) - cannot assess run-to-run stability.
- The evaluation "ground truth" carbon intensity is itself a computed quantity (Eq. 1 with median CEFs, imports ignored); the paper does not validate it against independently measured emissions - flagged as a surrogate-truth caveat.
