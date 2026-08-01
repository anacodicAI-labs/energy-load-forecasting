# Carbon-Aware Computing for Datacenters

## 1. CITATION (verbatim)

- Authors in paper order: Ana Radovanovic, Ross Koningstein, Ian Schneider, Bokan Chen, Alexandre Duarte, Binz Roy, Diyue Xiao, Maya Haridasan, Patrick Hung, Nick Care, Saurav Talukdar, Eric Mullen, Kendal Smith, MariEllen Cottman, and Walfredo Cirne (p. 1270).
- Exact title: "Carbon-Aware Computing for Datacenters" (p. 1270).
- Venue: IEEE Transactions on Power Systems, vol. 38, no. 2, pp. 1270-1280, March 2023 (p. 1270).
- Year: 2023 (p. 1270). Manuscript received 11 August 2021; revised 27 January 2022 and 26 April 2022; accepted 30 April 2022. Date of publication 6 May 2022; date of current version 27 February 2023 (p. 1270).
- DOI: 10.1109/TPWRS.2022.3173250 (p. 1270).
- arXiv ID: NOT FOUND.
- VERSION: Published (IEEE Transactions on Power Systems, journal article). "This work was supported by Google. Paper no. TPWRS-01286-2021." Corresponding author: Bokan Chen (p. 1270).

## 2. PROBLEM

- Quantity predicted/classified: continuous. Day-ahead forecasts of (i) hourly inflexible cluster CPU usage, (ii) daily flexible compute usage, (iii) daily total compute reservations, (iv) hourly reservations-to-usage ratio; plus near-term (48-hour) average carbon intensity forecasts (kgCO2e/kWh) retrieved from Tomorrow/electricityMap (§III, §III-B, §III-B3; p. 1274-1276).
- Decision made with it: compute next day's hourly Virtual Capacity Curves (VCCs) = hourly resource/power usage limits per cluster that shape (delay) temporally flexible batch workload to lower-carbon hours; the VCC is a constraint on real-time flexible-job admission (§II-C, §III; p. 1273-1274).
- Test systems, bus and branch counts: NOT FOUND (not a power-flow / network study). System is Google's fleet: impacts load in more than 20 datacenters on 4 continents, consuming more than 15.5 terawatt hours of electricity (p. 1272).
- Contingency order (N-1, N-2, N-k): NOT FOUND.
- Active constraints: NOT FOUND (no voltage/thermal/stability power-system constraints). Constraints used are: cluster total machine capacity, power capping (circuit-breaker) SLO, campus-level energy-contract power limits, daily usage-conservation for flexible load, and flexible-workload SLO (§III-C, Eqs. 7-11; p. 1276-1277).

## 3. GUARANTEE

- PER-CASE or POPULATION: POPULATION / probabilistic. SLO defined over a time horizon (violation "not more often than one day per month averaged over a given time horizon"), not per-case (§III-B2, p. 1276).
- DETERMINISTIC or STATISTICAL: STATISTICAL. Power-capping SLO stated as a probability: P[U_IF(h) + (1+delta(c,h)) tau_U(d)/24 >= U_pow] <= gamma, with 0 < gamma << 1 (§III-C, Eq. 8; p. 1277).
- Assumptions: relies on empirical prediction-error quantiles from previous 90-day relative errors of day-ahead predictions (Eq. 4); uses historical day-ahead predictions and actual measured inflexible CPU usage for the (1-gamma)th quantile (§III-C, p. 1277). No exchangeability/i.i.d./convexity theorem stated. Conformal prediction: NOT FOUND. No formal distributional assumption named.
- What EXACTLY is bounded: no numbered theorem or proposition in the paper. The constraints imposed are: flexible-workload daily-capacity SLO via Eq. 3 (sum_h VCC(h) = (T_R(d))_.97, the 97th percentile of total daily capacity requirement); power-capping SLO Eq. 8 bounding max allowable flexible load per hour to the (1-gamma)th quantile U_pow - (U_IF(h))_{1-gamma} (§III-B2, §III-C, Eqs. 3, 8; p. 1276-1277). No theorem/proposition environment appears in the paper.
- Relative to what: relative to empirical/forecasted percentiles of historical demand and forecast error (surrogate ground truth from Google's own operational measurements), and to Tomorrow/electricityMap carbon-intensity forecasts (§III-B, §III-B3; p. 1275-1276). Not relative to an AC power-flow solution.
- What it COSTS: conservatism from using the 97th-percentile of daily capacity requirement / 97%-ile all-load reservations (Theta(d) = (T_R(d))_.97, Eq. 3-4) inflates assigned capacity; large forecast errors (>50% APE) cause "inactive or ineffective shaping" of those clusters (§III-B2, §IV, p. 1276, 1278). VCC set to full machine capacity (no shaping) when cluster is too full or data insufficient (§IV, p. 1278).

## 4. HEADLINE NUMBERS

- Speedup: NOT FOUND (no computational speedup claim; this is not a screening-acceleration paper).
- Charge for data generation / training / calibration / verification solves: NOT FOUND (no speedup accounting).
- Baseline for speedup: NOT FOUND.
- Error rates (FN, FP, missed violations, recall, precision, coverage): No classification error rates. Forecast accuracy in APE: median APEs of inflexible usage, total load reservations, and reservations-to-usage ratio predictions are smaller than 10% for more than 90% of clusters (§IV, Fig. 5, p. 1278). Daily flexible compute usage forecasts have larger APEs; rare high APEs greater than 50% observed for clusters with small flexible usage or sudden transient increase (§IV, p. 1278). Confidence interval coverage: stated only qualitatively -- proposed model performance "comparable" to a structural time-series model "in metrics including MAPE, and confidence interval coverage" (§IV, p. 1278); no numeric coverage value given.
- Accuracy (power model): daily MAPE of the piecewise-linear CPU->power model is less than 5% for more than 95% of PDs (§III-A, from [31]; p. 1274). Carbon-intensity forecast MAPE ranges 0.4% - 26% over forecast horizons of 6-32 hours for day-ahead (§III-B3, p. 1276).
- Units: APE/MAPE in percent; carbon intensity in kgCO2e/kWh and kgCO2e/MWh; power normalized (Figs. 6-8).
- Reproducibility: single in-production deployment; Fig. 8 controlled experiment over two months beginning February 12th, 2021, with per-day randomization (50% probability of shaped vs not-shaped) and 95% confidence intervals on hourly means across days and clusters (§IV, Fig. 8, p. 1279). Seeds / number of independent runs: NOT FOUND.

## 5. THRESHOLDS AND LIMITS

- Numeric limits used:
  - lambda_e (cost of 1 kg/CO2e carbon footprint) = 40; lambda_p (cost of power infrastructure per MW/day) = 10 ("set internally and subject to change") (§III-C, Eq. 6; p. 1276).
  - SLO violation target: flexible daily compute cannot be violated more often than one day per month averaged over horizon, ~= 3 days within a 100-day horizon, ~= 0.03 upper bound on violation probability (§III-B2, p. 1276).
  - Capacity percentile: 97%-ile (Theta(d) = (T_R(d))_.97) for all-load daily capacity reservations (§III-B2, Eq. 3-4; p. 1276). Optimizer makes decisions based on 97th percentile of forecasts (§IV, p. 1278).
  - EWMA half-lives: weekly mean value half-life 0.5 (decay rate 0.45); intra-week hourly/daily factors half-life 4 (decay rate 0.07) (§III-B, p. 1275).
  - 90-day history window for hourly factors and for relative-error quantiles (Eq. 4) (§III-B, §III-C; p. 1275, 1277).
  - Feedback trigger: when actual daily reservations demand approaches Theta(d) limit for two days in a row, system stops shaping those clusters for a week (§III-B2, §III opening; p. 1274, 1276).
- Justification/source for each: lambda_e, lambda_p "set internally and subject to change" (§III-C, p. 1276); SLO one-day-per-month is Google's stated reliability target (§III-B2, p. 1276); 97%-ile chosen to preserve SLOs; EWMA parameters "selected via exploration over a given range so that out-of-sample MAPE is minimized" (§III-B, p. 1275).
- Do they vary/sweep the limit: they discuss "larger and longer drops" in capacity obtained by increasing lambda_e in Eq. 6 and relaxing conditions for delta, which causes total daily flexible compute (and power) to slightly decrease in shaped clusters because some flexible jobs move to different clusters (§IV, Fig. 8 discussion, p. 1279). No systematic numeric sweep table given.

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]

- Distribution of outcomes relative to a limit: Fig. 5 shows histograms of percent of clusters (y) vs Absolute Percent Error (x, rounded to nearest 3% increment) with median, 75%-ile, and 90%-ile APE for four forecast quantities; "outliers are in the 50-100% range" but "the majority have far smaller errors" (§IV, Fig. 5, p. 1278).
  - Median APEs of inflexible usage, total load reservations, reservations-to-usage ratio < 10% for > 90% of clusters (p. 1278).
  - Rare high APEs > 50% for clusters with small flexible usage or sudden transient increases; omitted when Fig. 5 was created (p. 1278).
- Which clusters most often critical: two example clusters on a large Google campus:
  - Cluster X: average VCC ~18% higher than average load demand (97th-quantile forecast is 18% higher than actual); VCC drops flexible load by roughly 50% during peak carbon-intensity hours, driving an 8% drop in power for ~6 hours (§IV, Fig. 6; p. 1278).
  - Cluster Y: average VCC ~33% higher than average load demand; VCC drops by almost 50% during peak carbon hours but shorter, ~3 hours, giving ~8% power decrease; higher predictability in X allows more effective shaping and higher carbon reductions than Y (§IV, Fig. 7; p. 1278).
- Where errors fall relative to a limit (shallow/severe): Fig. 5 majority small; severe tail (APE 50-100%) associated with rare/transient clusters, deliberately omitted from Fig. 5 (§IV, p. 1278).
- Fleet-level power impact: Fig. 8 shows average cluster power drops by 1-2% during highest-carbon hours in shaped vs control clusters across a campus over ~2 months (§IV-§V, Fig. 8; p. 1279).

## 7. SAMPLING / DATA GENERATION

- How sampled: uses Google in-production operational data; all usage data timestamped in Pacific Standard Time (PST) (§III, p. 1274). Historical 90-day usage (24/1 data points each day per cluster) used for hourly/daily factors (§III-B, p. 1275). LHS/importance sampling: NOT FOUND (observational operational data, not simulated sampling).
- Deliberate oversampling near a boundary: NOT FOUND.
- How many points / solves: optimizer runs once per day, at 6pm PT, using forecasted hourly carbon data for each location and each hour of next day (12am PT to 11pm PT); forecast horizon 6-32 hours (§III-B3, p. 1276). Fig. 8 experiment: two months from February 12th, 2021, per-day 50/50 randomization (§IV, p. 1279). Exact count of clusters/solves: NOT FOUND (stated as "more than 20 datacenters"; "hundreds of thousands of job scheduling requests every second" refers to scheduler, p. 1271).
- Convergence/filtering criteria, acceptance rate: clusters with insufficient data for forecasting or power-model estimation, or too full to shape, get VCC = total machine capacity (no shaping) (§IV, p. 1278). Numeric acceptance rate: NOT FOUND.

## 8. WHAT THEY CITE THAT MATTERS

- Selective prediction / reject option / abstention: NOT FOUND.
- Conformal prediction, any variant: NOT FOUND.
- Security boundary proximity / loadability margin / security regions / security distance: NOT FOUND.
- Contingency screening with ML: NOT FOUND.
- Anything relating deferral/abstention rate to a threshold or margin: NOT FOUND (closest is the internal SLO feedback trigger, not a cited method).
- Related-but-adjacent citations as printed:
  - [24] B. Johnson, "Carbon-aware kubernetes," Microsoft DevBlogs, Oct. 5, 2020. [Online]. Available: https://devblogs.microsoft.com/sustainable-software/carbon-aware-kubernetes/ (p. 1280).
  - [30] Electricity Map, "Tomorrow," [Online]. Available: https://www.tmrow.com/ (p. 1280).
  - [31] A. Radovanovic, A. Chen, S. Talukdar, B. Roy, A. Duarte, and M. Shahbazi, "Power modeling for effective datacenter planning and compute management," IEEE Trans. Smart Grid, vol. 13, no. 2, pp. 1611-1621, Mar. 2022 (p. 1280).
  - [4] M. Li, T. M. Smith, S. Ren, and E. J. Wilson, "Marginal emission factors considering renewables: A case study of the US midcontinent independent system operator (MISO) system," Environ. Sci. Technol., vol. 51, no. 19, pp. 11215-11223, 2017 (p. 1280).
  - [26] I. Goiri et al., "Greenslot: Scheduling energy consumption in green datacenters," in Proc. Int. Conf. High Perform. Comput. Netw. Storage Anal., 2011, pp. 1-11 (p. 1280).
  - [27] I. Goiri et al., "GreenHadoop: Leveraging green energy in data-processing frameworks," in Proc. 7th ACM Eur. Conf. Comput. Syst., 2012, pp. 57-70 (p. 1280).

## 9. RED FLAGS (yes/no + anchor each)

- PER-CASE guarantee for contingency screening: NO. No contingency screening; guarantees are population/probabilistic SLOs (§III-B2, §III-C; p. 1276-1277).
- Screens for UNDER-VOLTAGE specifically: NO. No voltage screening anywhere (whole paper).
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically: NO for screening. Closest: power-capping SLO Eq. 8 sets an upper bound on max allowable flexible load per hour from the (1-gamma) quantile; and the feedback mechanism stops shaping for a week after two consecutive near-SLO days (§III-B2, §III-C; p. 1276-1277). Not a screening/deferral-rate floor.
- Relates abstention/deferral/screening rate to DENSITY/MASS of outcomes near a threshold: NO. Load-shaping amount is driven by carbon-intensity forecast and 97%-ile capacity, not by density of outcomes near a security limit (§III-C, p. 1276-1277).
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed: NOT FOUND / not comparable. Paper reports no speedup-vs-missed-violation tradeoff. Its headline operational numbers are 1-2% average power reduction during highest-carbon hours (Fig. 8, p. 1279) and per-cluster ~8% power drops during peak-carbon hours (Figs. 6-7, p. 1278); these are carbon/power metrics, not screening tradeoffs.

## 10. UNCERTAIN

- The paper contains no numbered theorem/proposition/lemma environment; all "guarantees" are inline SLO statements (Eqs. 3, 8). Confirmed by full read; flag that no formal proof or coverage theorem exists.
- Confidence-interval coverage for the forecasting model is asserted "comparable" to a structural time-series baseline (§IV, p. 1278) but NO numeric coverage value is given -- cannot quote a number.
- Exact number of clusters, datacenters (">20"), and total solves is not enumerated precisely; only aggregate figures given (p. 1272).
- delta(c,h) matrix (n x 24) is described qualitatively (e.g., delta = -0.1 => 10% less than nominal flexible usage); no numeric optimizer output table for delta is provided (§III-C, p. 1276-1277).
- Figures 5-8 are read from plots/captions; exact bin heights and quantile values beyond those stated in captions/text are approximate and not transcribed as exact numbers.
- lambda_e = 40 and lambda_p = 10 units: stated as $/kg CO2e and $/MW/day respectively but "set internally and subject to change" -- treat as illustrative, not fixed (§III-C, p. 1276).
