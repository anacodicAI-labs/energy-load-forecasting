# Emission-aware Energy Storage Scheduling for a Greener Grid

## 1. CITATION (verbatim)

- Authors in order: Rishikesh Jha (University of Massachusetts Amherst); Stephen Lee (University of Pittsburgh); Srinivasan Iyengar (Microsoft Research India); Mohammad H. Hajiesmaili (University of Massachusetts Amherst); David Irwin (University of Massachusetts Amherst); Prashant Shenoy (University of Massachusetts Amherst) (p. 1).
- Title: "Emission-aware Energy Storage Scheduling for a Greener Grid" (p. 1).
- Venue: The Eleventh ACM International Conference on Future Energy Systems (e-Energy'20), June 22-26, 2020, Virtual Event, Australia. ACM, New York, NY, USA, 11 pages (p. 1, ACM Reference Format).
- Conference short name: e-Energy'20, June 22-26, 2020, Virtual Event, Australia (p. 1 footer).
- Year: 2020 (p. 1).
- DOI: https://doi.org/10.1145/3396851.3397755 (p. 1).
- ISBN: 978-1-4503-8009-6/20/06 (p. 1, copyright block).
- Copyright: "2020 Copyright held by the owner/author(s). Publication rights licensed to ACM." (p. 1).
- arXiv ID: arXiv:2005.12234v1 [eess.SY] 25 May 2020 (p. 1 left margin).
- VERSION: BOTH forms present. Published ACM version (DOI, ISBN, conference proceedings) AND arXiv preprint arXiv:2005.12234v1 [eess.SY], dated 25 May 2020 (p. 1). This file carries the arXiv v1 stamp with the ACM reference format embedded.
- Acknowledgements: "This research was supported in part by NSF grants 1645952, 1908298 and MA Department of Energy Resources." (p. 11).

## 2. PROBLEM

- Quantity optimized: continuous. Charge/discharge amount x_i(t) in R of distributed storage batteries, and aggregate x(t) = sum_i x_i(t); objective minimizes grid-wide carbon emissions (§3.2, Eqs (1),(8); EASS problem p. 6). Variables x_i(t) in R (p. 6, EASS formulation).
- Decision made with it: the optimal charging/discharging schedule of a distributed network of energy storage batteries controlled by the grid operator, to shift load off high-marginal-emission periods (§3, §6.2).
- Test systems, bus/branch counts: distribution grid dataset from a utility in the Northeastern US; 1,341 homes/smart meters connected to 100 transformers; transformer size 25 to 750 kVA; 5-minute granularity; 2-year trace (§5.1, Table 3, p. 8). On average each transformer connected to 13.4 smart meters (range 5 to 85) (§5.1, p. 8). Bus/branch counts: NOT FOUND.
- Contingency order (N-1/N-2/N-k): NOT FOUND.
- Active constraints: (i) transformer capacity threshold, C_i - x(t) - l_i(t) >= eta with eta = 1% of C_i (§3.2, Eq (7)); (ii) storage state-of-charge bounds s_i(t) <= B_i and s_i(t) >= 0 (Eqs (3),(4)); (iii) charge/discharge rate limit -rho_i <= x_i(t) <= rho_i (Eq (5)); (iv) discharge not greater than transformer load, -x_i(t) <= l_i(t) (Eq (6)); (v) storage evolution s_i(t+1) = s_i(t) + x_i(t) (Eq (2)) (§3.2, p. 6). Voltage/thermal/stability/feasibility power-system contingency constraints: NOT FOUND (only transformer-capacity overload constraint, Eq (7)).

## 3. GUARANTEE

- PER-CASE or POPULATION: Robust-optimization worst-case over an uncertainty set. The RO solution is "guaranteed to be feasible within all the possible realizations of the uncertainty sets" (§1, p. 2; §4, p. 6). Not per-instance statistical coverage of a prediction.
- DETERMINISTIC or STATISTICAL: Uses the "price of robustness" / budget-of-uncertainty framework of Bertsimas and Sim [4]; Gamma "can be chosen based on the level of robustness desired by the operators such that the constraint is satisfied [with probability] 1 - epsilon" (§4, p. 6). So a statistical (probabilistic 1-epsilon) guarantee is available by tuning Gamma; base RO gives worst-case-over-set (deterministic within the set).
- Assumptions: RO "does not rely on an underlying probability distribution of the uncertain input, and only requires limited information of the uncertain data, including mean, and interval prediction values, i.e., upper and lower bounds of the uncertain data" (§1, p. 2). Load uncertainty set L_i(t) = [l_i(t) - sigma_i(t), l_i(t) + sigma_i(t)] (Eq (9)). Problem is a linear program (EASS is "linear in nature", p. 6). No probability distribution assumed.
- What EXACTLY is bounded: the uncertain-load constraints (Eq (6) discharge<=load, and Eq (7) transformer capacity) are made robust so they hold for all load realizations in the interval uncertainty set, given budget Gamma (§4, Eqs (10),(11), p. 6-7). No numbered theorem/proposition of their own is stated; they invoke "[4, Section 3, Proposition 1]" for z* (Eq (11), p. 7). VERBATIM: "z* = arg max over z_i(t) in [0,1] of sum_{t=1}^{T} sigma_i(t) z_i(t), s.t. sum_{t=1}^{T} z_i(t) <= Gamma." (Eq (11), p. 7).
- Relative to what: relative to the interval bounds [l_i(t) - sigma_i(t), l_i(t) + sigma_i(t)] built from the forecast model; robustness is against forecast/actual load mismatch (§4, §4.1). It bounds constraint feasibility, not a true optimum.
- COST (conservatism): controlled by Gamma (budget of uncertainty). "the higher the value of Gamma, the higher the robustness, the lower the performance" (§4.1, p. 7). Gamma = 0 reduces EASS-RO to non-robust EASS; Gamma = |T| is most conservative (all z_i(t)=1) (§4.1, p. 7). Empirically Gamma in [10,20] used (Table 4). Gap of RO to offline optimal < 1.2% for battery size <= 1 hour (§6.3, p. 9).

## 4. HEADLINE NUMBERS

- Speedup: NOT FOUND (no runtime/speedup metric; not a screening-acceleration paper).
- Charges for data gen: NOT FOUND (no cost/compute accounting).
- Charges for training: NOT FOUND (forecasting NN trained but no training-cost metric reported).
- Charges for calibration: NOT FOUND (no conformal/calibration stage).
- Charges for verification: NOT FOUND.
- Baseline algorithms: (1) Optimal Offline Solution (best achievable, assumes full future knowledge, theoretical upper bound); (2) Online Linear Programming (day-ahead forecast into EASS LP, then feasibility-adjusted, Eqs (14)-(18)); (3) PreDay Algorithm (previous day's load and emission factor as input) (§5.2.1, p. 8). Forecasting baselines: ARIMA [7], TBATS [8] vs their Autoregressive Neural Network with exogenous variables (§6.1, p. 8).
- Error rates + definitions: forecasting error is MAPE (mean absolute percentage error), evaluated over a period of one year at all transformers (§6.1, p. 8). Average MAPE: Autoregressive NN with exogenous vars = 20.14% (lowest); ARIMA = 21.5%; TBATS = 34.17% (highest) (§6.1, p. 8; Fig 3).
- Accuracy/objective emissions reduction: main result >0.5 million kg CO2 annual reduction = 23.3% reduction in electric grid emissions, with a 1.5-hour battery, full penetration (Abstract p. 1; §1 p. 2; §6.3 p. 9). 0.5-hour battery: 10.16% reduction (§6.3, p. 9). 50% storage penetration: up to 13.9% reduction (§1 p. 2; §6.5 p. 10). Sample-day single transformer: mitigates 17.5 kg carbon (§6.2, p. 9). Charge/discharge rate 0.25 hr: 13.9% (13.93%); rate 1 hr: 19.12%; increase of 37.2% (§6.4, p. 10). Penetration 25%: 8.5%; 50%: 13.9%; 100%: 19.12% (§6.5, p. 10; Fig 7). 50% penetration is a 63.5% improvement over 25% penetration (§6.5, p. 10).
- Units: emission factor kg CO2/MWh (Table 1); marginal carbon intensity MCI in lbs/MWh (Fig 4); carbon savings in kg / million kg (§6).
- Reproducibility: MAPE reported as distribution (box plots) over one year across all transformers (Fig 3). Seeds: NOT FOUND. Number of runs / replications: NOT FOUND. Error bars: box-and-whisker in Fig 3 only; other emission-reduction curves (Figs 5,6,7) shown as single curves without stated error bars. Single dataset (one 2-year utility trace) (§5.1).

## 5. THRESHOLDS AND LIMITS

- eta (transformer capacity threshold violation) = 1% of C_i; set by the grid operator; Eq (7); Table 4 (§3.2, p. 6; Table 4, p. 8). Not swept.
- Charge/discharge rate limit = 60 mins (Table 4); rho_i is the max charge/discharge rate (Eq (5)). Swept in §6.4 / Fig 6 over 0.25 to 1.0 hours.
- Storage SoC bounds: 0 <= s_i(t) <= B_i (Eqs (3),(4)); B_i = storage capacity of transformer i (Table 2). Justification: physical battery operating limits (§3.2).
- Charge/discharge rate constraint: -rho_i <= x_i(t) <= rho_i (Eq (5)); assumes equal charge and discharge rate for simplicity (§3.2, p. 6).
- Initial and terminal SoC: s_i(t) = B_i/2 at t=1 and t=T=288, for all i, so same state of charge for next day (§5.2, p. 8). Storage initialized at half capacity (§5.2).
- Gamma (budget of uncertainty) in EASS-RO = [10,20] (Table 4). Range interpreted as Gamma in [0, |T|] with |T|=288 = most conservative (§4.1).
- Time horizon: one day, T = 12 x 24 = 288 slots of 5 minutes; T_d = 288 slots per day (§4.1, §5.2).
- Battery size swept 0.1 to 1.5 hours (hours of max transformer load it can sustain) (Fig 5, §6.3). Charge/discharge rate swept 0.25 to 1.0 hours (Fig 6, §6.4). Storage penetration swept 25/50/75/100% (Fig 7, §6.5).
- Emission factors (Table 1, kg CO2/MWh): Coal 962.97; Natural Gas 395.53; Oil 933.94; Nuclear 0; Hydro 0; Solar and Wind 0. Source: data publicly available from [14] (ISO New England) (Table 1, p. 3). Marginal fuel sources modeled: Coal, Oil, Gas (Table 4).

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]

- Distribution of outcomes relative to a limit (histograms/quantiles/margins/proximity to a security boundary): NOT FOUND. No distribution of constraint margins or proximity to any limit is reported.
- MAPE distribution: Fig 3 shows box plots of forecasting MAPE across transformers over one year (§6.1) — this is a distribution of forecast error, not of a security/limit margin.
- Which regions/times most critical: charging occurs when marginal emissions are low, "usually between 1 to 4 pm"; discharging when marginal emissions are high, "e.g., between 6 am to 9 am" (high-polluting hours) (§6.2, p. 9; Fig 4). Marginal factor of fuels varies over the 24-hour day (Fig 2(b)).
- Where errors fall relative to a limit (shallow/severe): NOT FOUND.
- Margins/quantiles near a boundary: NOT FOUND.

## 7. SAMPLING / DATA GENERATION

- How sampled: historical real traces. Grid-scale dataset from a utility in the Northeastern US, 1,341 smart meters / 100 transformers, 5-minute granularity, 2 years (§5.1, Table 3). Not synthetic; not scenario/importance sampled.
- Marginal carbon intensity data: not directly available for New England; estimated using the method of [28] (Rogers et al., rapid LMP-based marginal-unit-emissions approach), mapping hourly LMP and monthly fuel prices to fuel types via a symmetric Gaussian membership function M_f(t) (Eq (12)), then lambda_f(t) = M_f(t)/sum_f M_f(t) (Eq (13)) (§5.1, §5.2, p. 8). LMP from [10] (EIA), fuel prices from [16] (§5.1).
- Oversample near a boundary: NOT FOUND (no boundary-oriented sampling; interval uncertainty set derived from forecast std sigma_i(t)).
- How many points/solves: T=288 time slots per day optimized; horizon one day (§5.2). Total number of LP solves / days evaluated: NOT FOUND explicitly (evaluation "over a period of one year", §6.1). Convergence/filtering/acceptance rate: NOT FOUND.
- Forecast model: Autoregressive Neural Network [9] with inputs past p2 days at t+1, past p3 weeks at t+1, one-hot day-of-week exogenous variable, and temperature tau_{t+1} as external regressor (§4.1, Eq for l_i(t+1), p. 7). T_d = 288.

## 8. WHAT THEY CITE THAT MATTERS

- Selective prediction / reject / abstention / deferral rate vs threshold: NOT FOUND (no such citations).
- Conformal prediction: NOT FOUND (not used or cited).
- Chance constraints / DRO: NOT FOUND as named; closest is robust optimization framework: [3] Ben-Tal, El Ghaoui, Nemirovski. Robust optimization, vol. 28. Princeton University Press, 2009; [4] Bertsimas, D., and Sim, M. The price of robustness. Operations research 52, 1 (2004), 35-53.
- Marginal emission factors: [28] Rogers, M. M., Wang, Y., Wang, C., McElmurry, S. P., and Miller, C. J. Evaluation of a rapid lmp-based approach for calculating marginal unit emissions. Applied energy 111 (2013), 812-820. [14] ISO New England Web Services API v1.1. https://webservices.iso-ne.com/docs/v1.1/, 2018. [13] Hoedl, S. Location-Based ISONE Pollutant Intensity Analysis. Tech. rep., Harvard University's Office for Sustainability, 08 2016.
- Security boundary proximity / loadability margin: NOT FOUND.
- Contingency screening with ML: NOT FOUND.
- Competitive analysis / online algorithms (alternative to stochastic modeling): [6] Borodin, A., and El-Yaniv, R. Online computation and competitive analysis. Cambridge University Press, 1998; [12] Hajiesmaili, M. H., Chau, C.-K., Chen, M., and Huang, L. Online microgrid energy generation scheduling revisited: The benefits of randomization and interval prediction. In Proceedings of the Seventh International Conference on Future Energy Systems (2016), ACM.
- RO for smart grid scheduling: [21] Korolko, N., and Sahinoglu, Z. Robust optimization of ev charging schedules in unregulated electricity markets. IEEE Transactions on Smart Grid 8, 1 (2017), 149-157; [19] Kazhamiaka, F., Ghiassi-Farrokhfal, Y., Keshav, S., and Rosenberg, C. Robust and practical approaches for solar pv and storage sizing. In Proc. Ninth Intl. Conf. on Future Energy Systems (2018), ACM, pp. 146-156; [31] Wang, Z., Chen, B., Wang, J., and Begovic, M. M. Stochastic DG placement for conservation voltage reduction based on multiple replications procedure. IEEE Transactions on Power Delivery 30, 3 (2015), 1039-1047; [32] Wang, Z., Chen, B., Wang, J., Kim, J., and Begovic, M. M. Robust optimization based optimal DG placement in microgrids. IEEE Transactions on Smart Grid 5, 5 (2014), 2173-2182.
- Load forecasting: [9] Diaconescu, E. The use of narx neural networks to predict chaotic time series. Wseas Transactions on computer research 3, 3 (2008), 182-191; [20] Kong, W., Dong, Z. Y., Jia, Y., Hill, D. J., Xu, Y., and Zhang, Y. Short-term residential load forecasting based on lstm recurrent neural network. IEEE Transactions on Smart Grid (2017); [7] Brockwell, P. J., Davis, R. A., and Calder, M. V. Introduction to time series and forecasting, vol. 2. Springer, 2002; [8] De Livera, A. M., Hyndman, R. J., and Snyder, R. D. Forecasting time series with complex seasonal patterns using exponential smoothing. J. Amer. Statistical Assoc. 106, 496 (2011), 1513-1527.

## 9. RED FLAGS (yes/no + anchor)

- PER-CASE guarantee for contingency screening: NO — not a contingency-screening paper; guarantee is RO feasibility over an interval uncertainty set (§1, §4).
- Screens UNDER-VOLTAGE: NO — no voltage screening; only transformer capacity overload constraint Eq (7) (§3.2).
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically: N/A — no screening/deferral rate exists in this paper (no abstention mechanism). NO.
- Relates abstention/deferral rate to DENSITY/MASS near a threshold: NO — no abstention/deferral; no density-near-threshold analysis.
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed: NOT APPLICABLE / NOT FOUND — paper reports no speedup-vs-miss-rate tradeoff; metrics are emission-reduction % vs battery size/rate/penetration and forecast MAPE. No comparable numbers.

## 10. UNCERTAIN

- Reference [14] in text vs reference list: Table 1 and §5.1 cite "[14]" for ISO New England emission data; in the numbered reference list [14] is "ISO New England Web Services API v1.1" and [13] is "Hoedl, S. Location-Based ISONE Pollutant Intensity Analysis." The exact intended mapping between the two ISONE-related references is ambiguous from the extracted text.
- Exact numeric value of 75% penetration reduction (~17%) and precise per-point values in Figs 5/6/7 are read from plotted curves; only explicitly stated values (8.5%, 10.16%, 13.9%/13.93%, 19.12%, 23.3%) are transcribed as text.
- Whether the probabilistic 1-epsilon guarantee is actually enforced numerically (a specific epsilon) is not stated; only Gamma in [10,20] is given (Table 4). The mapping from Gamma to a numeric epsilon is not reported.
- p1, p2, p3 (forecast lookback parameters in §4.1) are referenced symbolically; their numeric values are NOT FOUND in the extracted text.
