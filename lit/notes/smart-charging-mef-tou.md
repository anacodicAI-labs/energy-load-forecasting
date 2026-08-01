# Smart charging strategy for EVs based on marginal carbon emission factors and time-of-use price

## 1. CITATION (verbatim)
- Authors: Jiale Li, Guilin Wang, Xuefei Wang, Yingkang Du (p. 1)
- Affiliations: (a) School of Civil and Transportation Engineering, Hebei University of Technology, Tianjin, China, 300401; (b) State Grid Tianjin Chengdong Electric Power Supply Company, Tianjin, China, 300250 (p. 1)
- Corresponding author: X. Wang; E-mail: xuefei.wang@hebut.edu.cn (p. 1)
- Title: "Smart charging strategy for electric vehicles based on marginal carbon emission factors and time-of-use price" (p. 1)
- Venue: Sustainable Cities and Society 96 (2023) 104708 (p. 1)
- Publisher: Elsevier Ltd. (p. 1)
- DOI: https://doi.org/10.1016/j.scs.2023.104708 (p. 1)
- Dates: Received 12 December 2022; Received in revised form 3 June 2023; Accepted 3 June 2023; Available online 5 June 2023 (p. 1)
- ISSN line: 2210-6707/(c) 2023 Elsevier Ltd. All rights reserved. (p. 1)
- arXiv ID: NOT FOUND
- VERSION: Published (journal article, Elsevier, final published version). Not a preprint. (p. 1)

## 2. PROBLEM
- Quantity optimized: EV charging start time / charging schedule (binary decision variable x_t^k = 0,1 indicating whether kth EV is charged during period t) (p. 6, Eq. 10; Nomenclature p. 2). Discrete/binary per-period charge decision. (p. 6)
- Two objectives jointly minimized: total CO2 emissions from EV charging (f1) and total user charging cost (f2). (§3.1, Eqs. 10, 15, p. 6-8)
- Decision made with it: when (in which hourly period) each EV should charge, to minimize charging cost and grid-side carbon emissions while respecting grid load and battery constraints. (§3.1, p. 6-8)
- Test systems / grid regions: Tianjin, a major city in North China; regional distribution network. Data from local network management department and local department of transportation in Tianjin. (Abstract p. 1; §2.1 p. 4; §2.3 p. 5)
- EV counts simulated: 400, 600, and 800 EVs. (§4 p. 10)
- Contingency order (N-1/N-2/N-k): NOT FOUND (this is an EV smart-charging optimization paper, not power-system contingency screening).
- Active constraints: grid load constraint (0 <= P_total <= P_g,max, Eq. 16); charging power constraint (0 <= P_t^k <= P_ch,max, Eq. 20); battery energy constraint (Q_k,min^t <= Q_k^t + Q_k,ini^t <= C_K, Eq. 21); SOC constraint (SOC_k,min^t <= SOC_k,ini^t, Eq. 22); charging time limit (t_c^k <= t_t^k <= T_k, Eq. 23); max simultaneous EVs (0 <= K <= K_t,max, Eq. 19). (§3.1 p. 8). Voltage / thermal / stability constraints: NOT FOUND.

## 3. GUARANTEE
- PER-CASE or POPULATION: NOT FOUND. Paper provides no formal guarantee; it reports optimization results from a genetic-algorithm heuristic (LS-GA).
- DETERMINISTIC or STATISTICAL (prob 1-alpha): NOT FOUND. No coverage / probabilistic guarantee is stated.
- Assumptions (exchangeability/i.i.d./convexity/bounded model/known distribution/nothing): No statistical guarantee assumptions. Modeling assumptions stated: MEF calculated as slope of linear fit of delta-emissions vs delta-generation (Eq. 4, R^2 = 0.961, alpha = 0.748 ktCO2/GWh, §2.2/Fig. 4 p. 5); EV connect/disconnect times follow normal distributions (Eqs. 12-13, p. 7); all EVs assumed to participate in smart charging management (§5 p. 15). (§2.2, §3, §5)
- What EXACTLY is bounded: NOT FOUND (no theorem/proposition/bound). No numbered theorem or proposition exists in the paper.
- Relative to true value / surrogate: NOT FOUND.
- COST (conservatism/FP rate/coverage loss/restricted architecture): NOT FOUND as a formal guarantee cost. (Empirical tradeoff: MEF-only Strategy 3 lowers carbon but raises cost; TOU-only Strategy 2 lowers cost but raises carbon; see §4.2 and Table 6/7.)

## 4. HEADLINE NUMBERS
- Speedup: NOT FOUND (no speedup claim; no ML-surrogate-vs-solver comparison). Note: computational burden increases with EV number; convergence time longer as EVs increase. (§4 p. 10). No exact speedup formula.
- Charges for data gen: NOT FOUND (no explicit training-cost accounting).
- Charges for training: NOT FOUND.
- Charges for calibration: NOT FOUND (no calibration step; not a conformal/statistical method).
- Charges for verification: NOT FOUND.
- Baseline (uncontrolled charging): Strategy 1 = EVs charged uncontrolled (charge immediately on arrival, only meeting demand, ignoring price and carbon). (§4 p. 10)
- Headline reduction vs uncontrolled (Abstract): proposed strategy reduces cost by up to 27% and carbon emissions by up to 16% compared with uncontrolled charging. (Abstract p. 1)
- Conclusion figures: cost reduced by 27.17% (workdays) and 26.79% (weekends); carbon emissions reduced by 16.03% (workdays) and 15.04% (weekends). (§5 point 2, p. 14)
- Strategy 4 vs Strategy 1 cost/carbon optimization rates: 400 EVs workday: 18.83% cost, 7.24% carbon; 800 EVs workday: 27.17% cost, 16.03% carbon. Weekend 400 EVs: 15.40% cost, 6.04% carbon; weekend 800 EVs: 26.79% cost, 15.04% carbon. (§4.2 p. 12; Tables 6, 7 p. 13-14)
- As EV number doubles (400 -> 800): workday cost optimization rate increases by factor 0.5, carbon optimization rate doubles; weekend cost optimization rate increases by 0.7 times, carbon optimization rate increases by factor 1.5. (§4.2 p. 12)
- Error rates: NOT FOUND (no missed-detection / false-positive rates; not a classification/screening task).
- Accuracy/objective units: charging cost in yuan; carbon emission in kg; peak-valley (peak-to-valley) difference rate in %. (Tables 6, 7 p. 13-14)
- MAE/RMSE: NOT FOUND for the charging optimization. MEF linear fit reports R^2 = 0.961 and alpha = 0.748 ktCO2/GWh. (Fig. 4 p. 5)
- Reproducibility (seeds, n runs, error bars, single run): NOT FOUND. No random seeds, number of repeat runs, or error bars reported. LS-GA parameters: population 200, iterations 500, crossover prob 0.9, mutation prob 0.05, generation gap 0.7, penalty function 1000 (Table 5 p. 10). Results appear to be single-run per configuration.

## 5. THRESHOLDS AND LIMITS
- Numeric limits (Table 5, p. 10): P_t^k = 60 kW; H (charging efficiency eta) = 90%; K_t,max = 1200 vehicles; P_ch,max = 60 kW; P_g,max = 120 MW; C_K = 30 kWh; SOC_k,min = 10%. (Table 5 p. 10; §3.3 p. 9-10)
- Justification / source per limit: P_t^k and P_ch,max = 60 kW because most EV users use fast-charging 60 kW (from charging data). (§3.3 p. 9-10). eta = 90% and battery capacity 24-48 kWh per Hu et al. (2022), Yin and Qin (2022); C_K set to 30 kWh, eta 90%. (§3.3 p. 10). P_g,max set to 120 MW and K_t,max set to 1200 vehicles "according to the actual situation" to avoid grid overload. (§3.3 p. 10). SOC_k,min = 10% per Yin et al. (2022), to avoid battery damage / mileage anxiety. (§3.3 p. 10). LS-GA params per J. Li et al. (2021, 2022). (§3.3 p. 10)
- MEF-related constants: MEF slope alpha = 0.748 ktCO2/GWh, R^2 = 0.961 (Fig. 4 p. 5). Max MEF difference in a day: 207.77 gCO2/kWh workdays, 114.78 gCO2/kWh weekends; both curves higher MEF at 23:00-4:00 due to coal in marginal mix at night/early morning. (§2.2 p. 5)
- Fuel-specific emission factors (Table 2, p. 4): Lignite 1082; Natural gas 410; Hard coal 832; Fuel oil 778; Water 0; Nuclear 0; Other fossil energy 971; Waste 997 (gCO2/kWh). (Table 2 p. 4)
- Vary / sweep + results: Weight sweep of lambda1 (cost) and lambda2 (carbon): lambda1/lambda2 = 0/1, 0.3/0.7, 0.5/0.5, 0.7/0.3, 1/0. As lambda1 increases (lambda2 decreases), Strategy 4 approaches Strategy 2 (economic incentive); as lambda1 decreases, Strategy 4 approaches Strategy 3 (environmental incentive). Base case uses lambda1 = lambda2 = 0.5. Analyzed for 600 EVs. (§4.3 p. 12-13; Fig. 15 p. 14). EV-count sweep (400/600/800) reported in Tables 6, 7. (§4 p. 10-14)

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]
- Distribution of outcomes relative to a limit: Not a limit-margin distribution. Figs. 13-14 show probability density (violin) distributions of per-EV user charging cost and per-EV carbon emission across Strategies 1-4 for 400/600/800 EVs (workdays Fig. 13, weekends Fig. 14). Under Strategy 4 vs Strategy 1, most charging costs and carbon emissions concentrate in the lower area; total cost and carbon reduced. Strategy 3 (MEF-only): cost distribution concentrated in higher area, carbon distribution in lower area. Strategy 2 (TOU-only) optimizes cost but increases carbon. (§4.2 p. 12; Figs. 13, 14 p. 12-13)
- Which regions/times most critical: Higher MEF at night/early morning 23:00-4:00 (coal-heavy marginal mix); charging at 23:00 raises CO2, charging at 11:00 (without control) raises peak load and cost. EV grid-connection start times concentrated 11:00-17:00 and 23:00-24:00. (§2.2 p. 5; §2.3 p. 5). Peak load hours: morning and evening peaks on workdays; single morning peak on weekends but higher max load on weekends. (§2.1 p. 4, Fig. 3)
- Where errors fall relative to a decision (shallow/severe): NOT FOUND (no decision-boundary error analysis).
- Margins / quantiles / proximity to a security limit: NOT FOUND.

## 7. SAMPLING / DATA GENERATION
- How sampled (historical/uniform/importance): Historical/empirical data. EV charging: 47,436 charging event datasets from 45 charging stations in Tianjin; after cleaning (removing events with energy demand < 1 kWh), 25,713 valid events (19,095 workday + 6,618 weekend). (Abstract p. 1; §2.3 p. 5). Power plant data: one year of generation data from 14 plant types at 15-min intervals, Jan 1 2021 to Jan 1 2022, open-source database (U.S.A.S. / ENTSO-E Transparency Platform). (§2.2 p. 4-5). TOU price and average daily load: one-month average from Tianjin network management department. (§2.1 p. 4)
- EV connect/disconnect times modeled as normal distributions: connect mu_c = 17.3938, sigma_c = 3.3710; disconnect mu_l = 8.9062, sigma_l = 3.2126 (Eqs. 12-13 p. 7). Charging duration peak frequency 30-70 min, peak period 60 min. (§2.3 p. 5, Fig. 7)
- Oversample near a boundary + justification: NOT FOUND (no boundary oversampling; not a security-boundary study).
- How many points/solves: Simulation over 24 h with 1 h time interval; scenarios of 400/600/800 EVs; LS-GA population 200 x 500 iterations. (§4 p. 10; Table 5). Exact total number of solves: NOT FOUND.
- Convergence / filtering / acceptance rate: Data cleaning excluded charging events < 1 kWh (47,436 -> 25,713 valid); repeated individuals removed in GA crossover; deletion operator removes constraint-violating EVs in local search. (§2.3 p. 5; §3.2 p. 9). Numeric acceptance rate: NOT FOUND.

## 8. WHAT THEY CITE THAT MATTERS
- Selective prediction / reject / abstention: NOT FOUND.
- Conformal prediction: NOT FOUND.
- Marginal emission factor (MEF) estimation:
  - Hawkes, A.D. (2010). Estimating marginal CO2 emissions rates for national electricity systems. Energy Policy, 38(10), 5977-5987. https://doi.org/10.1016/j.enpol.2010.05.053 (References p. 15)
  - Huber, J., Lohmann, K., Schmidt, M., & Weinhardt, C. (2021). Carbon efficient smart charging using forecasts of marginal emission factors. Journal of Cleaner Production, 284, Article 124766. https://doi.org/10.1016/j.jclepro.2020.124766 (References p. 15)
  - Zivin, J. S. G., Kotchen, M. J., & Mansur, E. T. (2014). Spatial and temporal heterogeneity of marginal emissions: Implications for electric cars and other electricity-shifting policies. Journal of Economic Behavior & Organization, 107, 248-268. https://doi.org/10.1016/j.jebo.2014.03.010 (References p. 16)
  - Zheng, Z., Han, F., Li, F., & Zhu, J. (2015). Assessment of marginal emissions factor in power systems under ramp-rate constraints. CSEE Journal of Power and Energy Systems, 1(4), 37-49. https://doi.org/10.17775/CSEEJPES.2015.00049 (References p. 16)
  - Fleschutz, M., Bohlayer, M., Braun, M., Henze, G., & Murphy, M. D. (2021). The effect of price-based demand response on carbon emissions in European electricity markets: The importance of adequate carbon prices. Applied Energy, 295, Article 117040. https://doi.org/10.1016/j.apenergy.2021.117040 (References p. 15)
  - Dixon, J., Bukhsh, W., Edmunds, C., & Bell, K. (2020). Scheduling electric vehicle charging to minimise carbon emissions and wind curtailment. Renewable Energy, 161, 1072-1091. https://doi.org/10.1016/j.renene.2020.07.017 (References p. 15)
  - Ryan, N. A., Johnson, J. X., & Keoleian, G. A. (2016). Comparative assessment of models and methods to calculate grid electricity emissions. Environmental Science & Technology, 50(17), 8937-8953. https://doi.org/10.1021/acs.est.5b05216 (References p. 16)
  - Miller, I., Arbabzadeh, M., & Gencer, E. (2020). Hourly power grid variations, electric vehicle charging patterns, and operating emissions. Environmental Science & Technology, 54(24), 16071-16085. https://doi.org/10.1021/acs.est.0c02312 (References p. 15)
- Security boundary proximity / loadability margin: NOT FOUND.
- Contingency screening with ML: NOT FOUND.
- Deferral/abstention rate vs threshold/margin: NOT FOUND.
- LS-GA / GA optimization method reference (relevant to method):
  - Li, J., Liu, Z., & Wang, X. (2021b). Public charging station location determination for electric ride-hailing vehicles based on an improved genetic algorithm. Sustainable Cities and Society, 74, Article 103181. https://doi.org/10.1016/j.scs.2021.103181 (References p. 15)

## 9. RED FLAGS (yes/no + anchor)
- PER-CASE guarantee for contingency screening: No. Not a contingency-screening paper; no per-case guarantee stated. (whole paper)
- Screens UNDER-VOLTAGE: No. No voltage screening; no voltage constraints modeled. (§3.1 constraints p. 8)
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically: No. No screening/deferral rate exists. (whole paper)
- Relates abstention/deferral rate to DENSITY/MASS near a threshold: No. No abstention/deferral concept. (whole paper)
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed: No comparable numbers. No speedup-vs-miss-rate tradeoff reported; paper reports cost/carbon reduction percentages only (up to 27% cost, 16% carbon vs uncontrolled). (Abstract p. 1; §5 p. 14)

## 10. UNCERTAIN
- Power plant data source cited as "U.S.A.S. (2021)" which in References resolves to "U.S.A.S. (2021). ENTSO-E Transparency Platform. doi: https://transparency.entsoe.eu." (References p. 15). Paper states data are for Tianjin/North China grid, but the cited generation-data platform is ENTSO-E (European). This apparent inconsistency is stated in the paper as-is; not resolved here. (§2.2 p. 4-5; References p. 15)
- Table 3 lists a "15 kWh" sampling value under Energy demand and Table 5 lists C_K = 30 kWh battery capacity; these are different fields (sample event energy vs rated battery capacity), not a contradiction, but noted for clarity. (Table 3 p. 7; Table 5 p. 10)
- MEF intercept delta and MEF slope alpha appear in Eq. 4; only alpha = 0.748 ktCO2/GWh is given numerically. Value of delta: NOT FOUND numerically. (Eq. 4 p. 5)
- Exact numeric definition of "peak-valley (peak-to-valley) difference rate" formula: NOT FOUND (only reported values in Tables 6, 7).
