# Carbon Explorer

## 1. CITATION (verbatim)

- Authors in order: Bilge Acun, Benjamin Lee, Fiodar Kazhamiaka, Kiwan Maeng, Udit Gupta, Manoj Chakkaravarthy, David Brooks, Carole-Jean Wu (p. 1).
- Title: "Carbon Explorer: A Holistic Framework for Designing Carbon Aware Datacenters" (p. 1).
- Affiliations: Bilge Acun (Meta, USA); Benjamin Lee (University of Pennsylvania, Meta, USA); Fiodar Kazhamiaka (Stanford University, USA); Kiwan Maeng (Meta, USA); Udit Gupta (Harvard University, Meta, USA); Manoj Chakkaravarthy (Meta, USA); David Brooks (Harvard University, USA); Carole-Jean Wu (Meta, USA) (p. 1).
- Venue: "Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS '23), March 25-29, 2023, Vancouver, BC, Canada." ACM, New York, NY, USA, 15 pages (p. 1).
- ACM Reference Format text: "Bilge Acun, Benjamin Lee, Fiodar Kazhamiaka, Kiwan Maeng, Manoj Chakkaravarthy, David Brooks, and Carole-Jean Wu. 2023. Carbon Explorer: A Holistic Framework for Designing Carbon Aware Datacenters. In Proceedings of the 28th ACM International Conference on Architectural..." (p. 1). NOTE: the ACM Reference Format author list on p. 1 omits Udit Gupta, who is listed in the author block at top of p. 1.
- Year: 2023 (p. 1).
- DOI: https://doi.org/10.1145/3575693.3575754 (p. 1).
- ISBN: 978-1-4503-9916-6/23/03 (p. 1).
- Copyright: "2023 Copyright held by the owner/author(s). Publication rights licensed to ACM." (p. 1).
- arXiv ID: NOT FOUND (no arXiv identifier for this paper on any page).
- VERSION: Published conference version (ASPLOS '23). Footer p. 15: "Received 2022-07-07; accepted 2022-09-22" (p. 15). Not a preprint.

## 2. PROBLEM

- Quantity optimized: minimize the sum of operational carbon + embodied carbon footprint of a datacenter (continuous objective), via exhaustive search of a design space (§2, p. 3; §5, Fig. 13, p. 9).
- Decision variables / outputs: carbon-optimal renewable investment amounts (solar MW, wind MW), battery capacity, and server capacity (Fig. 13, p. 9; §5, p. 9).
- Secondary quantity: "renewable coverage" = percentage of hours in the year where datacenter power (P_DC) is covered by renewable power (P_Ren); target is 24/7 (100%) hourly carbon-free coverage (§4.1, p. 6).
- Decision made with it: how much to invest in renewables/batteries/extra servers, and where (which geographic site) to place datacenters for carbon-optimal 24/7 operation (§1 findings p. 2; §5, p. 9).
- Test systems / workloads / regions: Meta's 13 U.S. datacenter locations, each tied to a balancing authority (Table 1, p. 4): Sarpy County NE (SWPP), Prineville OR (BPAT), Eagle Mountain UT (PACE), Los Lunas NM (PNM), Fort Worth TX (ERCO), DeKalb IL (PJM), Henrico VA (PJM), New Albany OH (PJM), Forest City NC (DUK), Altoona IA (MISO), Newton County GA (SOCO), Gallatin TN (TVA), Huntsville AL (TVA). Total renewable investment 5754 MW (1823 solar + 3931 wind) (Table 1, p. 4). Workloads = hyperscale datacenter power traces; Meta offline data processing ~7.5% of workloads, of which ~87.4% have SLOs >=4 hours (§4.3, p. 8). Google: flexible/best-effort-batch jobs with 4/8/24-hour SLOs ~40% of Borg jobs (§3.1, p. 4).
- Grid data: U.S. Energy Information Administration (EIA) Hourly Grid Monitor, hourly generation for lower 48 states, launched 2019 (§3, p. 3; ref [78]).
- Contingency order (N-1/N-2/N-k): NOT FOUND (not a power-system contingency-screening paper).
- Active constraints: Not power-system voltage/thermal/stability constraints. Modeling constraints present: Input Constraint 1: P_DCMAX = Maximum DC Capacity; Input Constraint 2: FWR = Flexible Workload Ratio (%); with P_DC(h) < P_DCMAX and P_DC(h) x FWR allowed to shift (§4.3, p. 8). Battery model constraints: energy content limits, efficiency loss, applied-power limits vs energy content, linear charge/discharge rates vs capacity on minute basis, depth of discharge (DoD) (§4.2, p. 7). Voltage/thermal/stability contingency constraints: NOT FOUND.

## 3. GUARANTEE

- PER-CASE or POPULATION: Neither in a statistical-guarantee sense. No formal per-case or population coverage guarantee is claimed. Reported "renewable coverage" is a deterministic annual-fraction metric computed over the modeled year (§4.1, p. 6). No probabilistic (1-alpha) statement anywhere.
- DETERMINISTIC or STATISTICAL: Deterministic simulation / exhaustive search over the design space; no statistical/probabilistic guarantee (1-alpha) (§2, p. 3; §5, p. 9).
- Assumptions: NOT FOUND as formal assumptions (no exchangeability/i.i.d./convexity/bounded-model/known-distribution assumptions stated). Modeling assumptions instead: hourly renewable supply linearly scaled to desired investment capacity, using max generated power over the year as max capacity (§4.1, p. 6); 40% of workloads assumed delay-tolerant/flexible in §5.2 holistic analysis (§5.2, p. 9); server power modeled as linear function of utilization with y-intercept = idle power (§5, p. 8); C-Rate of 1C assumed (§5.1, p. 9).
- What EXACTLY is bounded / theorem: NOT FOUND. No theorem, proposition, lemma, or numbered formal statement. Only definitions/equations: renewable coverage equation (unnumbered, §4.1, p. 6): {1 - sum_hour(P_DC - P_Ren) / sum_hour(P_DC)} x 100, for all hour in DateRange; CAS goal (unnumbered, §4.3, p. 8): for each day minimize sum_{h in hour}{P_DC(h) - P_Ren(h)}.
- Relative to what: The metric is computed relative to modeled/simulated hourly supply and demand; the paper warns using average daily generation instead of true hourly data gives "overly optimistic design conclusions" (§4.1, p. 6). Approximation nature acknowledged: parameterized models used because carbon-emission understanding is "still rapidly evolving" (§6, p. 10).
- COST (conservatism/coverage loss/restricted architecture): Long-tail conservatism to reach 100% coverage: >5x more renewables to go 95% -> 99.9% for Oregon (§4.1, p. 6; §1 p. 2); 5x more renewables to go from 95% to 99.9% and from 0% to 95% (§1, p. 2). Restricted/heuristic solvers: CAS uses greedy algorithm (§4.3, p. 8); Renewables+Battery+CAS uses heuristic priority solution (§5, p. 129 / final results). No accuracy/false-positive-rate cost since no classifier.

## 4. HEADLINE NUMBERS

- Speedup: NOT FOUND (no runtime/compute speedup claim; "speedup" not a metric here). Renewable-investment multipliers reported instead: "Datacenters require 5x more renewables to increase coverage from 95% to 99.9% than from 0% to 95%" (§1, p. 2); ">5x more investments in renewable energy generation to go from 95% to 99.9% than to go from 0% to 95%" for Oregon (§4.1, p. 6).
- Charges for data gen: N/A (no ML training). Inputs = EIA hourly grid data + Meta datacenter power traces (§3, p. 3).
- Charges for training: NOT FOUND (no model training; Carbon Explorer does exhaustive search / greedy / heuristic optimization) (§5, p. 9).
- Charges for calibration: NOT FOUND (no calibration step).
- Charges for verification: NOT FOUND.
- Baseline: "Net Zero" (annual REC/PPA matching) is the state-of-the-art baseline vs "24/7 carbon-free" target (§3.2, p. 4; §1 p. 1). Design-space baselines: Renewables Only vs Renewables+Battery vs Renewables+CAS vs Renewables+Battery+CAS (§5.2, p. 9; Fig. 14, 15).
- Error rates + definitions: NOT FOUND (no classification error / FP / FN rates; not a screening classifier).
- Accuracy / objective numbers (carbon reduction, coverage):
  - Renewables-only 24/7 coverage ranges 37% to 97% across regions (§1 p. 2; §5.2 p. 128).
  - Renewables-only for coverage: 5x more renewables 95% -> 99.9%, and 0% -> 95% (§1, p. 2).
  - Embodied-carbon carbon-optimal designs achieve 37% to 97% coverage (renewables) (§1, p. 2).
  - With batteries: 100% coverage optimal for four regions, >99% for majority of rest (§1, p. 2); Renewables+Battery reduces total carbon footprint by an order of magnitude in all geographic regions (§5.2, p. 128).
  - Battery capacity for optimal footprint ranges 200 MWh - 1800 MWh across datacenters (§5.2, p. 128).
  - With scheduling (CAS): increases coverage by 1%-22% depending on region (§1, p. 2); requires 6% to 76% additional servers to support deferred computation, justified when 40% of workloads are flexible (§1, p. 2; §5.2 p. 9).
  - All together (Renewables+Battery+CAS): reduces battery capacity required; makes 100% coverage optimal for five regions and >99% for rest except OR (§1, p. 2; §5.2 p. 129).
  - Additional server capacity to reach 24/7 varies 19% to over 100% (doubling servers) when all workloads flexible (§4.3, p. 8).
  - Batteries + carbon-aware scheduling reduce datacenter total carbon footprint by 15%-65% depending on region (§5.2, p. 129; §1 uses "15% to 65%").
  - North Carolina (solar only) requires 14 hours of battery-based compute for 24/7 (§4.2, p. 7).
  - Utah: adding ~5 hours battery capacity reaches 24/7 carbon-free operational energy; e.g., 2 hours for a 20MW datacenter = 40MWh (§4.2, p. 7).
  - Lowering DoD from 100% to 80% increases battery lifespan and (dis)charge cycles by 50% but embodied carbon increases by 43% in carbon-optimal config; 80% DoD lowers total carbon by 5% on average (§5.2 / Fig 16 discussion, p. 128-129); tuning DoD can lower total carbon by 3-9% across DC regions (§5.2, p. 129).
- Reproducibility (seeds, n runs, error bars, single run): NOT FOUND. No random seeds, run counts, or error bars reported; analyses are deterministic sweeps over 2020/2021 grid data (§4, §5). Framework open-sourced: https://github.com/facebookresearch/CarbonExplorer (Abstract p. 1; §1 p. 2).

## 5. THRESHOLDS AND LIMITS

- 24/7 / 100% hourly coverage target: threshold justified by UN 24/7 Carbon-Free Energy Compact [75] and US DoD/GSA carbon-pollution-free electricity goal [76] (§1, p. 1). Swept: coverage evaluated across full range of solar/wind capacity combinations (Fig. 7, 8, p. 6-7).
- Flexible Workload Ratio (FWR): example 10% of workloads flexible per hour (Fig. 11, §4.3, p. 8); holistic analysis assumes 40% delay-tolerant [74] (§5.2, p. 9). Source for 40%: Google Borg trace analysis (ref [74]) (§3.1, p. 4).
- Depth of Discharge (DoD): scenarios at 100% and 80% DoD; LFP life-cycle 3000 cycles at 100% DoD, 4500 cycles at 80% DoD [63]; 60% DoD implies 10,000 daily (dis)charge cycles and 27-year lifespan (counterproductive) (§5.1-§5.2, p. 9, 129). Source ref [63].
- C-Rate: assumed 1C (full discharge/charge in one hour) matching hourly data (§5.1, p. 9).
- Max DC capacity example: P_DCMAX assumed 17.6 MW in Utah CAS illustration (§4.3, Fig. 11, p. 8).
- Battery embodied footprint: 74-134 kg CO2 per kWh capacity [16,66] (§5.1, p. 9). Solar farm footprint 40-70 gCO2/kWh; wind 10-15 gCO2/kWh (§5.1, p. 9). Server: 744.5 kg eq CO2 (HPE ProLiant DL360 Gen10 proxy) [32]; construction multiplier 1.16x on server embodied carbon (§5.1, p. 9).
- Carbon intensity of sources (Table 2, p. 4): Wind 11, Solar 41, Water 24, Oil 650, Natural Gas 490, Coal 820, Nuclear 12, Other (Biofuels etc.) 230 (gCO2eq/kWh).
- Lifetimes: solar panels 25-30 years, wind turbines 20 years (§5.1, p. 9); server lifetime 5 years (§5.1, p. 9); hyperscale datacenter lifetime 15-20 years (§5.1, p. 9); utility-scale batteries 3000-4000 cycles (§5.1, p. 9).
- Battery price: $350/kWh [12] (§5.2, p. 128).

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]

- Distribution of renewable generation: Figure 5 shows yearly-average hourly wind/solar generation and histograms of daily sum for BPAT (OR), DUK (NC), PACE (UT), over full year 2020, highlighting day-to-day fluctuation (Fig. 5, p. 6). For BPAT best-ten-days offer ~2.5x more renewable energy than the average; worst days offer very little (§4.1, p. 6).
- Long-tail to 100% coverage: coverage curves flatten with diminishing returns; Fig. 8 (Oregon) each point = a different solar+wind combination, shows long tail (Fig. 8, p. 7). >5x renewables to close 95% -> 99.9% (§4.1, p. 6).
- Battery charge-level distribution: Figure 16 shows density of battery charge level [%] for OR, NC, UT; under carbon-optimal config batteries often fully charged or fully discharged at 100% DoD (Fig. 16, p. 12/129). Utah distribution concentrated near 100% charge; OR/NC spread lower (Fig. 16).
- Workload SLO distribution (Fig. 10, p. 8): breakdown of Meta data-processing workloads by completion-time SLO: Tier 1 (+/- 1 hour) 8.8%, Tier 2 (+/- 2 hours) 3.8%, Tier 3 (+/- 4 hours) 10.5%, Tier 4 (Daily) 71.2%, Tier 5 (No SLO) 5.7% (Fig. 10, p. 8).
- Regions/times most critical: solar-only regions (NC, GA, TN, AL) struggle for full 24/7 and incur highest carbon footprints since solar only available part of day (§5.2, p. 128). Windy/hybrid regions (NE, UT, TX, IA) best for minimizing carbon; supply valleys shallowest (§1 Site Selection p. 2; §5.2 p. 128). Oregon (majorly wind) suffers extreme day-to-day fluctuation with days of almost no wind -> greatest battery requirement (§4.2, p. 7).
- Carbon intensity time-of-day: Fig. 6 compares hourly operational carbon intensity of Grid-Mix vs Net Zero vs 24/7 Carbon Free scenarios (Net Zero spikes during no-renewable hours) (Fig. 6, p. 6). Fig. 11 shows carbon intensity varying by hour over three days (Utah) (Fig. 11, p. 8).
- Errors relative to a decision (shallow/severe): NOT FOUND (no error/screening decision framing).

## 7. SAMPLING / DATA GENERATION

- How sampled: Historical hourly grid data from EIA Hourly Grid Monitor (real 2020/2021 data), not synthetic/scenario/importance sampling (§3, p. 3; §4.1 p. 6). Renewable supply projected by scaling EIA hourly data linearly to desired investment capacity, using max generated power over the year as max capacity (§4.1, p. 6). Data computed over full year 2020 (Fig. 5) and 2021 (Fig. 6, 11) (§4.1, p. 6).
- Datacenter demand: Meta hyperscale datacenter hourly power traces; CPU utilization swings ~20% for average DC, min utilization 15% avg [74]; max-min energy demand difference ~4% (§3.1, p. 4).
- Oversample near a boundary / importance sampling: NOT FOUND (no boundary oversampling; design space searched by sweeping solar/wind capacity grid, e.g. Fig. 7 heatmaps / surfaces).
- How many points / solves: Carbon Explorer "exhaustively searches the design space" over solar+wind capacity combinations (each point in Fig. 8/14 = one combination) (§5, p. 9; Fig. 8, 14). Exact count of combinations/solves: NOT FOUND.
- Convergence / filtering / acceptance rate: NOT FOUND. Pareto-frontier analysis used to select carbon-optimal points (Fig. 14, §5.2, p. 9), but no acceptance-rate/convergence metric reported.

## 8. WHAT THEY CITE THAT MATTERS

- Selective prediction / reject / abstention: NOT FOUND (no such citations).
- Conformal prediction: NOT FOUND (no conformal-prediction citations).
- Carbon intensity forecasting: [86] Chaojie Zhang and Andrew A. Chien. 2021. Scheduling Challenges for Variable Capacity Resources. In Workshop on Job Scheduling Strategies for Parallel Processing (JSSPP). Springer, 209. (cited for time-series forecasting of renewable supplies and datacenter demand, §6 Carbon-Aware Scheduling, p. 10).
- [80] Philipp Wiesner, Ilja Behnke, Dominik Scheinert, Kordian Gontarska, and Lauritz Thamsen. 2021. Let's Wait Awhile: How Temporal Workload Shifting Can Reduce Carbon Emissions in the Cloud. arXiv preprint arXiv:2110.13234 (2021). (temporal workload shifting for carbon reduction).
- [88] Jiajia Zheng, Andrew A Chien, and Sangwon Suh. 2020. Mitigating curtailment and carbon emissions through load migration between data centers. Joule 4, 10 (2020), 2208-2222. (load migration for curtailment/carbon).
- [64] William Katsak, Inigo Goiri, Ricardo Bianchini, and Thu D Nguyen. 2015. GreenCassandra: Using renewable energy in distributed structured storage systems. In 2015 Sixth International Green and Sustainable Computing Conference (IGSC). IEEE, 1-8. (renewable-aware scheduling).
- [55] Zhenhua Liu, Iris Liu, Steven Low, and Adam Wierman. 2014. Pricing data center demand response. ACM SIGMETRICS Performance Evaluation Review 42, 1 (2014), 111-123. (demand response / electricity pricing signals).
- [79] Adam Wierman, Zhenhua Liu, Iris Liu, and Hamed Mohsenian-Rad. 2014. Opportunities and challenges for data center demand response. In International Green Computing Conference. IEEE, 1-10.
- Security boundary proximity / loadability margin: NOT FOUND.
- Contingency screening with ML: NOT FOUND.
- Deferral/abstention rate vs threshold/margin: NOT FOUND.
- Battery/LCA references relevant to methodology: [38] Fiodar Kazhamiaka, Catherine Rosenberg, and Srinivasan Keshav. 2019. Tractable lithium-ion storage models for optimizing demand response. Energy Informatics 2, 1 (2019), 1-22 (C/L/C battery model, §4.2 p. 7); [30] U. Gupta, Y. Kim, S. Lee, J. Tse, H-H. S. Lee, G. Wei, D. Brooks, and C. Wu. Chasing Carbon: The Elusive Environmental Footprint of Computing. In HPCA (embodied carbon, §5.1); [31] Garvin Heath. 2021. Life Cycle Assessment Harmonization. NREL (renewable LCA).

## 9. RED FLAGS (yes/no + anchor)

- PER-CASE guarantee for contingency screening? NO. No contingency screening and no per-case guarantee anywhere (whole paper; §3 guarantee absent).
- Screens UNDER-VOLTAGE? NO. No voltage screening; power-system contingency analysis absent (whole paper).
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically? PARTIAL / not for a screening rate. Explains mechanistically why 24/7 coverage has a hard tail/ceiling: renewable supply "fundamentally depends on weather and time of day," so solar-only regions cannot exceed ~50% much because solar is daytime-only, and diminishing marginal returns create the long tail (§4.1, p. 6; §5.2 p. 128). This concerns coverage, not a deferral/abstention rate.
- Relates abstention/deferral rate to DENSITY/MASS near a threshold? NO (key). No abstention/deferral-rate-vs-density analysis. Closest: CAS shifts P_DC(h) x FWR mass of workload to low-intensity hours, and coverage tail relates to the mass/frequency of low-renewable hours (Fig. 5 histograms, §4.1 p. 6), but not framed as abstention-rate vs threshold density.
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed? NOT FOUND. No screening speedup-vs-miss-rate tradeoff is reported (no missed-case metric exists in this paper). Analogous numbers: CAS needs 6%-76% extra servers for 1%-22% coverage gain (§1 p. 2); >5x renewables for the last 95% -> 99.9% coverage (§4.1 p. 6) - not comparable to a miss-rate tradeoff.

## 10. UNCERTAIN

- ACM Reference Format author list on p. 1 omits "Udit Gupta" while the top-of-page author block includes him; transcribed both as seen (§ CITATION). Which is authoritative is ambiguous from the PDF.
- Figure 10 caption is split across a line break: "Breakdown of data processing workloads by completion time SLO at Meta." Tier percentages (8.8 / 3.8 / 10.5 / 71.2 / 5.7) read from the stacked bar; Tier 5 value partly cut off but reads 5.7% (Fig. 10, p. 8).
- Figure 9 heatmap (Utah battery hours) values transcribed as visible (e.g., 44.4, 20.3, 10.9 bottom row); some interior cells low-contrast (Fig. 9, p. 7).
- Battery capacity range for optimal footprint stated as "200 MWh - 1800 MWh" (§5.2 p. 128); earlier Utah example uses "1800MWh" phrasing - units consistent (MWh).
- Exact number of design-space combinations/solves searched: not stated numerically; inferred "exhaustive" only (§5, p. 9).
- The 15%-65% total-footprint reduction from batteries+CAS (§5.2 p. 129) vs the 1%-22% (CAS coverage) and order-of-magnitude (battery) figures are reported separately; boundaries of each region set not enumerated in text.
