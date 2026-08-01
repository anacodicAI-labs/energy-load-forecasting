# Carbon efficient smart charging using forecasts of marginal emission factors

## 1. CITATION (verbatim)
- Authors in order: Julian Huber, Kai Lohmann, Marc Schmidt, Christof Weinhardt (p. 1)
- Affiliations: (a) FZI Research Center for Information Technology, Haid-und-Neu-Str. 10-14, 76131, Karlsruhe, Germany; (b) Karlsruhe Institute of Technology (KIT), Kaiserstrasse 89-93, 76133, Karlsruhe, Germany (p. 1)
- Title: "Carbon efficient smart charging using forecasts of marginal emission factors" (p. 1)
- Venue: Journal of Cleaner Production 284 (2021) 124766 (p. 1)
- Year: 2021; published online 4 November 2020 (p. 1)
- Article history: Received 21 December 2019; Received in revised form 24 September 2020; Accepted 19 October 2020; Available online 4 November 2020 (p. 1)
- Handling Editor: Cecilia Maria Villas Boas de Almeida (p. 1)
- DOI: https://doi.org/10.1016/j.jclepro.2020.124766 (p. 1)
- ISSN line: 0959-6526/(c) 2020 Elsevier Ltd. All rights reserved. (p. 1)
- arXiv ID: NOT FOUND
- VERSION: Published (Elsevier, Journal of Cleaner Production, peer-reviewed). Not a preprint. (p. 1)

## 2. PROBLEM
- Quantity predicted: Marginal Emission Factors (MEF), continuous, in gCO2/kWh_el (short-term forecast of MEF during a charging session) (Abstract p. 1; §4.4 p. 9)
- Secondary predicted quantity: system load (hourly), continuous, used as input to derive MEF forecast (§4.4 p. 9)
- Decision made with it: schedule / shift BEV (battery electric vehicle) charging sessions to hours with lower CO2 emissions; provide real-time feedback to drivers on expected CO2 emissions and postponement value (Abstract p. 1; §2 p. 2-3)
- Test systems / grid regions: German power system / German energy market, year 2017 (Abstract p. 1; §3 p. 5)
- Contingency order (N-1/N-2/N-k): NOT FOUND (not a contingency-screening paper)
- Active constraints: Charging optimization constraints only: max charging power C_hat = 10 kW, battery capacity W^max, state of charge SoC_t, energy demand of session W^{t^d} = 30 kWh, parking duration d = t^d - t^a (§4.5 p. 10, Eq. 12-17). Voltage/thermal/stability/feasibility power-system constraints: NOT FOUND

## 3. GUARANTEE
- PER-CASE or POPULATION: NOT FOUND (no formal guarantee is stated). Results are population/aggregate averages over the year and over the test set (§5 p. 11-13)
- DETERMINISTIC or STATISTICAL: NOT FOUND (no probabilistic coverage guarantee; no 1-alpha statement)
- Assumptions: MEF estimated via linear regression on empirical data (Hawkes 2010 methodology); assumes no significant structural changes in the energy system over the assessment period so historical empirical data yields valid MEF estimates (§2.2 p. 4; §2.1.2 p. 4). Perfect-foresight scenarios assume the true (calculated) MEF is known in advance (§4.5 p. 10)
- What EXACTLY is bounded: NOT FOUND (no theorem, proposition, or bound is stated in the paper). No numbered theorems/propositions exist.
- Relative to what (true value/surrogate): No directly observable ground truth for MEF exists; the "ground truth" is the calculated MEF from the regression model under perfect foresight, itself an estimate/approximation (§4.5 p. 10; §6 p. 13). Forecast performance measured against this calculated-MEF ground truth. Explicitly stated as approximation/sensitive to assumptions (§6 p. 13)
- COST: Approach is described as a "conservative estimate" for emission saving potentials (using 1-h resolution understates savings) (§6 p. 13). No FP rate / coverage-loss quantity defined.

## 4. HEADLINE NUMBERS
- Speedup: NOT FOUND (no computational speedup metric; this is not a screening-acceleration paper)
- Charges for data gen: NOT FOUND (no notion of "charges"/cost per case)
- Charges for training: NOT FOUND
- Charges for calibration: NOT FOUND
- Charges for verification: NOT FOUND
- Baseline: Dumb / "direct and uninterrupted" charging = charge at max power (10 kW) starting at time of arrival (Psi^u); compared against smart charging (Psi^s). Also AEF-based vs MEF-based strategies compared (§4.5 p. 10, Table 4)
- CO2 emission reduction range (headline): "accurate enough to obtain substantial saving in CO2 emissions from 1% to 10% depending on the charging parameters" (Abstract p. 1)
- Average MEF for Germany 2017 = 550 gCO2/kWh_el, ~17% higher than system-wide AEF of 469 gCO2/kWh_el (§5.1 p. 11). (Data-availability/byproduct restatement: average MEF 550 CO2/kWh_el, ~17% higher than system-wide AEF, strictly negative correlation with load, §7 p. 14)
- MEF regression fit: R^2 = 0.842, beta = 0.543 tCO2/MWh_el (Fig. 3, p. 7)
- MEF by load level: highest MEF at lowest load level = 729 gCO2/kWh_el (avg load 37 GW); highest load range MEF = 343 gCO2/kWh_el (avg load 75.5 GW) (§5.1 p. 11, footnotes 4-5)
- Load forecast accuracy (MLP): average out-of-sample MAPE = 3.83% averaged over whole forecast horizon (§5.2 p. 11). By horizon (Table 5, p. 11): t0+1 = 1.95%, t0+2 = 3.23%, t0+3 = 4.00%, t0+4 = 4.02%, t0+5 = 4.20%, t0+6 = 4.31%, t0+7 = 4.38%, t0+8 = 4.57%. Highest MAPEs ~7% at 6 a.m. and 7 a.m.; worst weekdays Mondays and Saturdays (§5.2 p. 11)
- MEF forecast accuracy: MAPE for MEF on test set = 3.23% (§5.2 p. 11)
- Perfect-foresight saving potentials: 3 h charging within 8 h parking = 7.43% average over year; general parking-duration statement "average CO2 saving potentials throughout the year are 7.43%" (§5.3.1 p. 12). Adding 1 h available charging time = +1.5% average saving (§5.3.1 p. 12). Highest emission saving = 24.0% achieved starting session at 03:00 a.m. with 8 h parking when only 3 h charging required (§5.3.1 p. 12)
- Morning hours 0-5 a.m.: saving potentials over 10%; between 3 p.m. and 9 p.m. savings under 2% (§5.3.1 p. 12)
- RQ2 (AEF approximation): average saving with AEF (Psi^{u,AEF} to Psi^{s,AEF}) = 6.0%, same level (6.40%) as Huber and Weinhardt (2018) (§5.3.2 p. 12)
- RQ3 (forecast vs perfect foresight): using forecasted MEF (Psi^hat{s,MEF}) vs perfect foresight (Psi^{u,MEF}) for 8 h parking / 3 h charging reduces average saving only by 0.42 absolute percentage points, from 7.27% down to 6.85% on test set (§5.3.3 p. 13)
- Forecast obtains CO2 reduction in 85.6% of occasions (§5.3.3 p. 13)
- 14.4% of events in test set: using forecast increases carbon emissions (increase rather low) (§5.3.3 p. 13; §6 p. 13)
- 441 arrival times in test set with no possible emission saving (first 3 h having lowest emission factors) (§5.3.3 p. 13)
- Fig. 8: MEF-based average savings peak ~24% around 2-3 a.m.; AEF-based peak ~15-16% around 6 a.m.; AEF second smaller peak ~6% in evening; MEF small offset peak ~11% late evening (Fig. 8 p. 12)
- Accuracy units: MAPE in % (Eq. 9 p. 9); emission factors in gCO2/kWh_el; MEF regression slope in tCO2/MWh_el
- Reproducibility: Grid search 5-50 neurons, resulting in 30 or 35 neurons in hidden layer (§5.2 p. 11; §4.4 p. 9); shuffled 5-fold cross-validation on 80% data; 20% test set via sampling 8-h splits; solver adam, ReLU activation, stops at 1000 iterations (§4.4 p. 9). Seeds: NOT FOUND. Number of runs / error bars on headline savings: NOT FOUND (single evaluation over year 2017). Fig. 6 AEF panel shows error bars on AEF vs load (Fig. 6 p. 9)

## 5. THRESHOLDS AND LIMITS
- MEF estimation restricted to power plants with installed capacity > 100 MW; justification: efficiency data availability (research efficiencies available beyond 100 MW_el); limitation acknowledged (§3.2 p. 5; §6 p. 13)
- Regression uses 5% quantiles -> 20 load ranges for load-level MEFs; justification: trade-off between refined MEF picture and regression stability / sufficient data points per range; follows Hawkes (2010) and Siler-Evans et al. (2012) (§4.3.3 p. 8)
- Forecast horizon = 8 h; justification: to cover average duration of a parking event (§4.4 p. 9)
- MLP inputs: last two values before forecasting; load one day before; one week before; based on auto-correlation function (§4.4 p. 9)
- Charging scenario limits: 30 kWh energy demand, 10 kW max power, flexibility 0 to 8 hours, time-step 1 h (Fig. 2 p. 6; §4.5 p. 10)
- Sensitivity sweep (power-plant selection for MEF): Table 3 (p. 8): (Lignite, Hard Coal, Natural Gas, Fuel Oil, Other Fossil Gases, Waste, Nuclear, Hydro, Pumped Storage) R^2=0.84 beta=0.54; without pumped storage R^2=0.97 beta=0.73; (Hard Coal, Natural Gas only) R^2=0.99 beta=0.69 (§4.3.2 p. 7; Table 3 p. 8)
- Parking-duration sweep: Fig. 7 sweeps parking durations 3h-8h vs time of arrival (Fig. 7 p. 12); Fig. 8 uses 5 h temporal flexibility (Fig. 8 p. 12)

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]
- Fig. 9: histogram of CO2 savings [%] on test set for perfect foresight (Psi^{u,MEF}) vs forecast (Psi^hat{s,MEF}); shows forecast distribution has mass at and below zero (negative savings = increased emissions) whereas perfect foresight is non-negative; forecast misses most very high (>20%) emission saving potentials (§5.3.3 p. 13; Fig. 9 p. 13)
- Density of system load: Fig. 6 bottom panel shows density function of system load with two peaks — one around 45-50 GW (medium-low load) and one around 65-70 GW (medium-high load) (Fig. 6 p. 9). Text: "There is one peak around medium-low load levels where baseload power plants (lignite and nuclear) have high shares of contribution and a peak at medium-high load levels where hard coal power plants contribute to a higher degree" (§5.1 p. 11)
- MEF vs load: negative correlation, monotone decline across 20 load quantiles from 729 to 343 gCO2/kWh_el (Fig. 6 p. 9; §5.1 p. 11)
- Which regions/times most critical: night / early morning (0-5 a.m.) = low load, high MEF, highest saving potential; midday (noon) low MEF; 3 p.m.-9 p.m. lowest saving potential (<2%) (§5.3.1 p. 12; Fig. 5 p. 8)
- Where forecast errors fall relative to decision: forecast errors can shift loads away from low-emission hours into higher-emission hours during charging; 14.4% of events see increased emissions; 441 arrivals have no saving possible (§5.3.3 p. 13)
- Load-forecast error pattern: highest MAPE ~7% at 6-7 a.m.; average error decreases in evening; worst on Mondays and Saturdays (model did not fully learn weekday/weekend distinction) (§5.2 p. 11)

## 7. SAMPLING / DATA GENERATION
- Data: historical German energy system data for 2017 (empirical, not simulated). ENTSO-E (2019a) system load and generation for power plants > 100 MW_el at 15-min resolution, aggregated to hourly by mean (§3.3 p. 5). Weather: DWD hourly for 78 stations, 4 stations used (Stuttgart, Berlin, Dusseldorf, Nuremberg) (§3.4 p. 5)
- MEF derived by linear regression of hourly change in emissions (Delta Gamma_t) on hourly change in generation/residual load (Delta G_t) (Eq. 6-8 p. 7)
- Train/test split: 20% test set sampled as 8-h splits over the whole year; remaining 80% used for shuffled 5-fold cross-validation; temporal integrity deliberately broken, citing Bergmeir and Benitez (2012) that this has no adverse effect on out-of-sample performance (§4.4 p. 9)
- Oversample near a boundary: NOT FOUND
- How many points/solves: fuel-specific emission factors account only for emissions during combustion (§3.1 p. 5); 90 of the power plants have researched efficiency, remainder estimated (§3.2 p. 5). Hourly data over year 2017 (8760 hours). Exact count of charging sessions evaluated: NOT FOUND (evaluated over all arrival times / year without further assumptions on charging behaviour, §4.5 p. 10)
- Convergence/acceptance rate: MLP solver adam stops at 1000 iterations or stopping criterion (§4.4 p. 9). Acceptance rate: NOT FOUND

## 8. WHAT THEY CITE THAT MATTERS
- Selective prediction / reject / abstention: NOT FOUND
- Conformal prediction: NOT FOUND
- Marginal emission factor estimation:
  - Hawkes, A.D., 2010. Estimating marginal co2 emissions rates for national electricity systems. Energy Pol. 38 (10), 5977-5987. (regression-based MEF methodology, the basis of this paper)
  - Siler-Evans, K., Azevedo, I.L., Morgan, M.G., 2012. Marginal emissions factors for the u.s. electricity system. Environ. Sci. Technol. 46 (9), 4742-4748.
  - Li, M., Smith, T.M., Yang, Y., Wilson, E.J., 2017. Marginal emission factors considering renewables: a case study of the u.s. midcontinent independent system operator (miso) system. Environ. Sci. Technol. 51 (24), 11215-11223.
  - Thind, M.P.S., Wilson, E.J., Azevedo, I.L., Marshall, J.D., 2017. Marginal emissions factors for electricity generation in the midcontinent iso. Environ. Sci. Technol. 51 (24), 14445-14452.
  - Zheng, Z., Han, F., Li, F., Zhu, J., 2015. Assessment of marginal emissions factor in power systems under ramp-rate constraints. CSEE Journal of Power and Energy Systems 1 (4), 37-49.
  - Zivin, J.S.G., Kotchen, M.J., Mansur, E.T., 2014. Spatial and temporal heterogeneity of marginal emissions: implications for electric cars and other electricity-shifting policies. J. Econ. Behav. Organ. 107, 248-268.
  - Ryan, N.A., Johnson, J.X., Keoleian, G.A., 2016. Comparative assessment of models and methods to calculate grid electricity emissions. Environ. Sci. Technol. 50 (17), 8937-8953.
  - McCarthy, R., Yang, C., 2010. Determining marginal electricity for near-term plug-in and fuel cell vehicle demands in California... J. Power Sources 195 (7), 2099-2109.
  - Regett, A., Baing, F., Conrad, J., 2018. Emission assessment of electricity: mix vs. marginal power plant method. In: 2018 15th International Conference on the European Energy Market (EEM). IEEE, pp. 1-5.
  - Olkkonen, V., Syri, S., 2016. Spatial and temporal variations of marginal electricity generation... J. Clean. Prod. 150, 515-525.
  - Lohmann, K., Huber, J., Weinhardt, C., 2019. Estimation of marginal co2 emission factors in germany 2017. (data and scripts — data availability)
- Security boundary proximity / loadability margin: NOT FOUND
- Contingency screening with ML: NOT FOUND
- Deferral/abstention rate vs threshold/margin: NOT FOUND
- Related (AEF feedback / smart charging foundation): Huber, J., Weinhardt, C., 2018. Waiting for the sun — can temporal flexibility in bev charging avoid carbon emissions? Energy Informatics 1 (1), 273. (prior AEF-based feedback/control system this paper builds on)
- Short-term load forecasting: Hong, T., 2010. Short Term Electric Load Forecasting. Ph.D. thesis. North Carolina State University, Raleigh, NC. (MLP methodology source); Hippert, H.S., Pedreira, C.E., Souza, R.C., 2001. Neural networks for short-term load forecasting: a review and evaluation. IEEE Trans. Power Syst. 16 (1), 44-55.
- Cross-validation for time series: Bergmeir, C., Benitez, J.M., 2012. On the use of cross-validation for time series predictor evaluation. Inf. Sci. 191, 192-213.
- Load-shift potential of EVs: Babrowski, S., Heinrichs, H., Jochem, P., Fichtner, W., 2014. Load shift potential of electric vehicles in europe. J. Power Sources 255, 283-293.

## 9. RED FLAGS (yes/no + anchor)
- PER-CASE guarantee for contingency screening? No — not a contingency-screening paper; no per-case guarantee stated (whole paper)
- Screens UNDER-VOLTAGE? No — no voltage screening; only CO2 emission optimization (whole paper)
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically? Partially/analogous only: explains merit-order dilemma — high-emission-factor (baseload lignite/nuclear/coal) plants dispatched at low load levels causes high MEF at night, driving the saving-potential ceiling and the negative MEF-load correlation (§5.1 p. 11; §6-7 p. 13-14). Not a deferral-rate mechanism.
- Relates abstention/deferral rate to DENSITY/MASS near a threshold? No — no abstention/deferral rate defined. Closest: 14.4% emission-increase events and 441 zero-saving arrivals tied to whether low-emission hours fall within parking window, but not framed as density near a decision threshold (§5.3.3 p. 13)
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed? No comparable speedup/miss-rate tradeoff exists. Closest analog: forecast obtains CO2 reduction in 85.6% of cases; increases emissions in 14.4% of cases; average saving loss only 0.42 pp (7.27% -> 6.85%) vs perfect foresight (§5.3.3 p. 13). No speedup factor is reported.

## 10. UNCERTAIN
- Exact number of charging sessions / arrival events evaluated is not stated explicitly; paper says evaluation runs over all arrival times of year 2017 without further behavioural assumptions (§4.5 p. 10) — count inferred as hourly-resolution over the year but not transcribed.
- Fig. 3 warning: a "WARNING!!! TEXT MISMATCH WITH THE INTERREF. PLEASE CHECK" note appears in the reference-list region of the extracted PDF (p. 15) — appears to be an extraction/OCR artifact of the working copy, not part of the published article content.
- Some reference entries were partially cut across columns and transcribed to best available legibility.
