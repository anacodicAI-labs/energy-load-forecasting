# Notes: A Multi-Criterion Approach to Smart EV Charging with CO2 Emissions and Cost Minimization

## 1. CITATION (verbatim)
- Title: "A Multi-Criterion Approach to Smart EV Charging with CO2 Emissions and Cost Minimization" (p. 1)
- Authors in order: Giuseppe C. Calafiore, Luca Ambrosino, Khai Manh Nguyen, Minh Binh Vu, Riadh Zorgati, Laurent El Ghaoui (p. 1)
- Affiliations: L. Ambrosino and G. C. Calafiore -- Department of Electronics and Telecommunications, Politecnico di Torino, Italy. K. M. Nguyen, M. B. Vu and L. El Ghaoui -- VinUniversity, Hanoi, Vietnam. R. Zorgati -- EDF Lab Paris-Saclay, France. (p. 1, footnote)
- Venue: NOT FOUND (no journal/conference named; arXiv preprint only)
- Year: arXiv header dates "1 Apr 2026" (p. 1, sidebar)
- arXiv ID: arXiv:2511.06131v2 [eess.SY] 1 Apr 2026 (p. 1, sidebar)
- DOI: NOT FOUND
- VERSION: preprint, arXiv v2 (arXiv:2511.06131v2) (p. 1, sidebar). Published venue: NOT FOUND.

## 2. PROBLEM
- Quantity optimized: continuous EV charging energy allocation y_{i,t} (energy assigned to EV i in slot t) minimizing a weighted sum of electricity cost + lambda * carbon cost (§III-B, Eq. 4). Also a separate continuous dispatch LP (generation schedule p_{t,j}) upstream (§II-B, Eq. 1).
- Decision made with it: hourly EV aggregate charging schedule for a 300-EV public charging station under a feeder cap; day-ahead / repeated day-ahead studies (Abstract, §III-B).
- Test systems / grid regions: Vietnam-inspired national system (data from Vietnam Electricity, EVN); single representative 24-hour day; representative demand 26.1-35.5 GW (§II-A, p. 2). No standard IEEE test bus system used.
- Contingency order (N-1/N-2/N-k): NOT FOUND (not a contingency-screening paper).
- Active constraints: demand-balance and hydro-reservoir dynamics in dispatch LP (Eq. 1); in charging LP -- per-EV energy delivery equality (sum_t y_{i,t}=E_i), feeder-cap C*Delta per slot, per-EV per-slot power limit p_bar*Delta (Eq. 4). Voltage / thermal-line / stability constraints: NOT FOUND.

## 3. GUARANTEE
- PER-CASE or POPULATION: NOT FOUND (no formal statistical/coverage guarantee stated). Determinism comes from solving a convex LP exactly, not from a proven bound.
- DETERMINISTIC or STATISTICAL: neither in the conformal/coverage sense. The result is a deterministic LP optimum for a given day; no probability 1-alpha statement (§III-B, §IV).
- Assumptions: linearity/convexity of costs ("All costs are linear so we seek a lightweight linear proxy", §II-B, p. 2); charging station acts as a price taker / exogenous carbon signal, valid because station is tiny vs system (§I, §II-A, §IV-F); perfect foresight of arrival/departure windows and day-ahead carbon signal (§IV-F, p. 5, stated as a limitation); one-way (decoupled) coupling between dispatch and charging (§I, §IV-F).
- What EXACTLY is bounded: NOT FOUND (no theorem/proposition/lemma numbered in paper; no bound quoted). The paper contains no formal theorem statements.
- Relative to what: results are relative to (i) a FIFO baseline and (ii) a cost-only LP (lambda=0); Pareto frontier is the "supported Pareto frontier" recovered by weighted-sum scalarization sweep of lambda (§III-B, §IV-D). Authors note weighted-sum recovers only *supported* Pareto points (§IV-D). Feedback check shows the exogenous-signal decoupling is an approximation, accurate for single/moderate aggregations (§IV-F, Fig. 6).
- COST (conservatism/coverage loss/restricted architecture): weighted-sum scalarization only recovers supported (exposed) Pareto points; "Several nearby lambda values collapse to the same point" -- optimizer stays on one exposed extreme point until scalar weight activates a different supporting hyperplane (§IV-D, p. 4). Charging is modeled as a price taker; perfect-foresight results are "an optimistic upper bound" (§IV-F).

## 4. HEADLINE NUMBERS
- Speedup: NOT FOUND as a speedup ratio. Absolute solve times given: dispatch LP (Eq. 1) solves in ~2 ms; charging LP (Eq. 4) solves in ~0.03 s (§IV-D, p. 4). Table III solve times: LP lambda=0 0.030 s, lambda=1 0.033 s, lambda=10 0.034 s; FIFO "-" (Table III). "solve in a few milliseconds on a standard desktop computer" (Abstract).
- Charges for data gen: NOT FOUND (uses EVN published data; no cost/charge accounting). Training: no ML training -- pure LP, no model training (§IV). Calibration: NOT FOUND (no calibration step). Verification: NOT FOUND (no formal verification step).
- Baseline: FIFO (first-in-first-out, non-anticipative, arrival-ordered) and cost-only LP (lambda=0) (§III-B, §IV).
- Error rates: NOT FOUND (no missed-detection / false-positive / classification error; not a classifier).
- Accuracy / objective (representative day, §IV-B, p. 4):
  - FIFO: 13.09 MVND bill, 1536.6 kg charging-associated CO2.
  - Cost-only LP (lambda=0): 10.36 MVND bill, 1620.4 kg CO2 (cuts bill but RAISES emissions vs FIFO).
  - Balanced LP (lambda=1): same 10.36 MVND bill, 1508.8 kg CO2.
  - LP lambda=10: 11.34 MVND bill, 1404.8 kg CO2.
  - Cost-only bill reduction = 19.8% vs FIFO; lambda=1 preserves same 19.8% bill reduction while cutting emissions 7.3% vs cost-only and 2.5% vs FIFO; lambda=10 emissions drop 9.3% vs FIFO while bill still 12.6% lower (Abstract; §IV-D, p. 4).
- Monte Carlo averages (Table III, 100 random days, mean delivered 3.82 MWh/day): FIFO 13.03 MVND/day, 1556.8 kg/day; LP lambda=0 10.45, 1637.3; LP lambda=1 10.45, 1518.2; LP lambda=10 11.39, 1412.4.
- Units: MVND (million VND) per day for bill; kg CO2 per day; carbon intensity gCO2/kWh; energy MWh.
- Reproducibility: 100 random days simulated (§IV-D, Table III). Seeds: NOT FOUND. Error bars / std dev: NOT FOUND (only means reported). Number of runs per config beyond the 100-day MC: single representative day otherwise.

## 5. THRESHOLDS AND LIMITS
- Feeder cap C = 0.8 MW (Table II; §III-B). Justification: "single feeder bottleneck" of a public charging hub (§IV-A); station peak = 0.8 MW vs system peak 35.5 GW, hub = 2.25e-5 of system peak demand (§I, p. 1). Swept: Fig. 6 replicates the 0.8 MW station across 1 / ... / 1000 / 5000 identical stations (feedback check), not a feeder-cap sweep per se.
- Per-EV power limit p_bar = 7.2 kW (Table II; §III-B).
- Reference carbon price tau = 1.785e6 VND/tCO2, "consistent with a 70 USD/t reference level discussed in carbon-pricing studies [14]" (Eq. 3; Table II; §III-A).
- TOU tariff bands off/std/peak = 1609 / 2887 / 5025 VND/kWh (Table II); from EVN business-customer TOU tariff, Decision No. 1279/QD-BCT dated 9 May 2025 (§II-A, §III-B, ref [15]).
- Hydro params: s0 = 110 GWh, s_min = 30 GWh, s_max = 160 GWh, flat inflow 7 GWh/h; "keep hydro energy in the same order of magnitude as its annual contribution" (§II-A, p. 2). Swept in Table IV: hydro budget scaled 0.8x / 1.0x / 1.2x (initial storage, storage bounds, hourly inflow all scaled).
- Carbon intensity kappa_t ranges 308 to 562 gCO2/kWh on representative day (§III-A, p. 3).
- lambda weight swept over {0, 1, 10, 20} in Pareto figure (Fig. 5); {0,1,10} in tables.
- N = 300 EVs; T = 144 slots of 10 min; horizon 24 h; Delta = 1/6 h (Table II; §III-B, §IV-A).
- Table I source data (Cap. share % / cost 10^6 VND/MWh / CO2 g/kWh): Coal 33.2 / 2.100 / 820; Gas 8.9 / 1.428 / 490; Fuel 1.4 / 3.000 / 740; PV 18.55 / 2.046 / 48; Wind 8.25 / 2.086 / 12; Hydro 28.4 / 1.128 / 24; Import 1.2 / 2.200 / 300 (Table I).
- Representative-day dispatch mix: 41.0% coal, 13.2% gas, 33.1% hydro, 7.0% PV, 5.6% wind, negligible fuel/imported (§III-A, p. 3).

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]
- Distribution of outcomes relative to a limit: no histogram/quantile of margin-to-a-limit. Pareto spread IS given -- Fig. 5 "supported Pareto frontier" over lambda in {0,1,10,20}: bill axis ~10.5-13.0 MVND/day, emissions axis ~1400-1650 kg/day; FIFO plotted as X and "dominated by multiple Pareto points"; cost-only LP (lambda=0) is one frontier endpoint (§IV-D, Fig. 5).
- Charging heatmaps (Fig. 4): slot-by-slot (144 slots) x EV-index (300, sorted by arrival) allocation matrix, kW color scale 0-~6 kW. FIFO = near-monotone staircase service pattern; carbon-aware LP interrupts and resumes sessions (temporal reshaping), moving energy from carbon-intensive to cleaner periods (§IV-C).
- Which regions/times most critical: carbon-aware policies push energy toward low-carbon windows around late morning / early afternoon (coal partially displaced by PV and hydro); cost-only shifts to off-peak overnight bands which are cheapest but not cleanest, actually INCREASING emissions (§IV-B, p. 3-4). Evening/late-morning peaks are the price-peak periods (§II-A).
- Where errors fall relative to a decision (shallow/severe): NOT FOUND (no decision-error concept in this paper).
- Aggregate power profiles (Fig. 3): TOU tariff, dispatch-derived carbon intensity (top panel, carbon intensity axis ~300-550 gCO2/kWh), and aggregate charging power (bottom panel, 0-~800 kW) for FIFO / cost-only(lambda=0) / carbon-aware(lambda=1) / carbon-focused(lambda=10).

## 7. SAMPLING / DATA GENERATION
- EV arrivals: two-cluster arrival model, half of EVs belong to a morning peak and half to an afternoon/evening peak (§IV-A, p. 3).
- Parking durations: random; each energy request is a beta-distributed fraction of the energy that could be delivered in the corresponding availability window ("keeps every instance feasible while producing heterogeneous flexibility levels") (§IV-A).
- Historical vs uniform vs importance sampling: supply-side data (source shares, costs, emission factors) from EVN / cited studies (Table I, refs [11],[16]); TOU tariff from EVN Decision (ref [15]). EV demand synthetically generated per the two-cluster + beta model. No importance sampling / no oversampling near a boundary described.
- Oversample near a boundary: NOT FOUND.
- How many points/solves: 100 random days for Monte Carlo (Table III); 1 representative day for main results; Fig. 6 feedback check replicates across 1..5000 identical stations. Each day serves on average 3.82 MWh (§IV-D). Mean delivered energy 3.82 MWh/day (Table II, Table III).
- Convergence / filtering / acceptance rate: NOT FOUND (LP solved directly; beta-fraction construction guarantees feasibility so no rejection sampling).

## 8. WHAT THEY CITE THAT MATTERS
- Selective prediction / reject / abstention: NOT FOUND (no such citations).
- Conformal prediction: NOT FOUND.
- Multi-objective optimization / Pareto: [3] M. R. Norouzi, A. Ahmadi, A. E. Nezhad, and A. Ghaedi, "Mixed integer programming of multi-objective security-constrained hydro/thermal unit commitment," Renewable and Sustainable Energy Reviews, vol. 29, pp. 911-923, 2014.
- Marginal emission factors / emissions-responsive charging: [7] Y. Gai, A. Wang, L. Pereira, M. Hatzopoulou, and I. D. Posen, "Marginal greenhouse gas emissions of Ontario's electricity system and the implications of electric vehicle charging," Environmental Science & Technology, vol. 53, no. 13, pp. 7903-7912, 2019. [8] Y. Tang, T. T. Cockerill, A. J. Pimm, and X. Yuan, "Reducing the life cycle environmental impact of electric vehicles through emissions-responsive charging," iScience, vol. 24, no. 12, Art. no. 103499, 2021. [9] R. Tu, Y. J. Gai, B. Farooq, D. Posen, and M. Hatzopoulou, "Electric vehicle charging optimization to minimize marginal greenhouse gas emissions from charging," Applied Energy, vol. 277, Art. no. 115517, 2020. [10] K.-W. Cheng, Y. Bian, Y. Shi, and Y. Chen, "Carbon-aware EV charging," in Proc. IEEE Int. Conf. Commun., Control, and Computing Technologies for Smart Grids (SmartGridComm), 2022, pp. 186-192.
- Security boundary proximity / loadability margin: NOT FOUND.
- Contingency screening with ML: NOT FOUND.
- Deferral / abstention rate vs threshold/margin: NOT FOUND.
- Robust / stochastic EV charging (guarantee-adjacent): [5] W. Sun, F. Neumann, and G. P. Harrison, "Robust scheduling of electric vehicle charging in LV distribution networks under uncertainty," IEEE Trans. Industry Applications, vol. 56, no. 5, pp. 5785-5795, 2020. [6] G. C. Calafiore, L. Ambrosino, R. Zorgati, D. Nguyen-Ngoc, and L. El Ghaoui, "Robust power scheduling for smart charging of electric vehicles," in Proc. European Control Conference, 2025, pp. 2796-2801.
- Unit commitment / carbon in dispatch: [2] N. Zhang, Z. Hu, D. Dai, S. Dang, M. Yao, and Y. Zhou, "Unit commitment model in smart grid environment considering carbon emissions trading," IEEE Trans. Smart Grid, vol. 7, no. 1, pp. 420-427, 2016.
- Carbon pricing reference (for tau): [14] I. Parry, "The case for carbon taxation," Finance & Development, International Monetary Fund, Dec. 2019.

## 9. RED FLAGS (yes/no + anchor)
- PER-CASE guarantee for contingency screening: No -- paper is not about contingency screening and states no per-case guarantee (whole paper).
- Screens UNDER-VOLTAGE: No -- no voltage screening; no network/voltage model (§II, §III).
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically: No -- no deferral/screening rate exists. Related mechanistic explanation given for Pareto behavior: weighted-sum LP "stays on one exposed extreme point until the scalar weight becomes large enough to activate a different supporting hyperplane," so several lambda values collapse to the same point (§IV-D) -- a supported-Pareto-point explanation, not a deferral-rate floor.
- Relates abstention/deferral rate to DENSITY/MASS near a threshold: No (no abstention concept) (whole paper).
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed: No comparable metric. Paper reports no speedup-vs-miss-rate tradeoff; its tradeoff is cost-vs-emissions (e.g., lambda=1: 19.8% cheaper than FIFO AND 2.5% cleaner; lambda=10: 12.6% cheaper AND 9.3% cleaner) (§IV-D). Not commensurable with a screening speedup/miss-rate.

## 10. UNCERTAIN
- Exact numeric coordinates of Fig. 5 Pareto points for lambda=20 read approximately from the plot (only lambda in {0,1,10,20} labeled). Treat as approximate; not tabulated.
- Fig. 3 / Fig. 4 axis magnitudes (carbon intensity ~300-550 gCO2/kWh; charging power 0-~800 kW; heatmap kW 0-~6) read from figure axes, not from text tables.
- Whether Table III solve times are per-day or total: text says charging LP ~0.03 s and dispatch LP ~2 ms (§IV-D); Table III per-row solve times (0.030-0.034 s) appear per-solve/per-day but the table does not state the aggregation basis explicitly.
- "MVND" is inferred to mean million VND (10^6 VND); Table I costs are given explicitly as "10^6 VND/MWh" but the bill-unit label MVND is not spelled out in text.
- Table IV hydro-sensitivity values (representative day) -- Mean CI g/kWh / Coal % / FIFO / LP lambda=1 / LP lambda=10 kg/day: 0.8x hydro 465.7 / 47.6 / 1737.0 / 1706.8 / 1580.4; 1.0x hydro 413.0 / 41.0 / 1536.6 / 1508.8 / 1404.8; 1.2x hydro 360.3 / 34.3 / 1346.9 / 1300.1 / 1248.2 (Table IV). Hydro-poor case: lambda=10 "8.2% cheaper and 9.0% cleaner than FIFO"; hydro-rich: lambda=10 10.90 MVND/day, "16.7% below FIFO" (§IV-E) -- transcribed but not independently re-derived here.
- Publication venue and any DOI could not be determined -- only the arXiv preprint identifier is present.
