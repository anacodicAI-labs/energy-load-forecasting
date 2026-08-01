# Literature Index: Carbon-Intensity Forecasting & Carbon-Aware Scheduling

Cross-paper synthesis of the 15 notes in `lit/notes/`. Facts only, with anchors.
Source corpus is carbon-intensity forecasting / carbon-aware scheduling; it is NOT a
power-system contingency-screening corpus. Power-system fields (buses, N-k, voltage,
per-case screening guarantees) are NOT FOUND across all 15 papers unless stated.

Paper short-names (tier / venue):
- CarbonCast (A, BuildSys'22)
- CAC-Datacenters = Carbon-Aware Computing for Datacenters (A, IEEE TPWRS 2023)
- VarValue = Variable Value of Renewable Energy (A, JAERE 2018)
- Limits-Shifting = On the Limitations of Carbon-Aware Workload Shifting (A, EuroSys'24)
- LetsWait = Let's Wait Awhile (A, ref 2110.13234, Middleware'21)
- TCL-DRCC = Carbon-Aware Scheduling of TCLs: Bilevel DRCC (B, IEEE TSG 2025)
- SmartCharge-MEF = Carbon efficient smart charging w/ MEF forecasts (B, J.Clean.Prod. 2021)
- Storage-Sched = Emission-aware Energy Storage Scheduling (B, e-Energy'20)
- SmartCharge-TOU = Smart charging w/ MEF + time-of-use price (B, Sustain.Cities Soc. 2023)
- MultiCrit-EV = Multi-Criterion Smart EV Charging (B, arXiv:2511.06131)
- CarbonExplorer (C, ASPLOS'23)
- CarbonEdge (C, HPDC'25)
- Measuring-AI = Measuring the Carbon Intensity of AI in Cloud Instances (C, FAccT'22)
- GreenMirage = The Green Mirage (C, e-Energy'24)
- EnsembleCI (C, e-Energy'25)

---

## Table 1 - Guarantee landscape

| paper | predicts | per-case or population | deterministic or statistical | assumes | relative to | cost of guarantee |
|---|---|---|---|---|---|---|
| CarbonCast | continuous grid carbon intensity g/kWh, 96h horizon (§2 p.1) | population (aggregate MAPE stats) (§3) | neither; no formal guarantee (§3) | none stated; modeling simplifications only (imports ignored) (§3) | surrogate ground truth = Eq.1 on reported mix w/ median CEFs (§3) | N/A - no guarantee (§3) |
| CAC-Datacenters | continuous compute usage + 48h carbon intensity (§2 p.1274) | POPULATION SLO ("<=1 day/month over horizon") (§3-B2 p.1276) | STATISTICAL; power-cap SLO P[...]<=gamma, gamma<<1 (Eq.8 p.1277) | empirical prev-90-day error quantiles; no i.i.d./conformal (§3-C p.1277) | Google operational percentiles + electricityMap forecasts (surrogate) (§3-B) | conservatism from 97th-pctile capacity inflation; >50% APE clusters unshaped (§3-B2, §IV) |
| VarValue | MOER/MEDR/MEV/MAC per region (§2 p.43) | POPULATION averages over 2010-12 hours (§3 p.48) | STATISTICAL; block-bootstrap 95% CI (fn.16 p.48) | marginal changes only; fossil-only at margin; daily-block resampling (§2 pp.48-50) | observed historical fossil dispatch regression (§3 eq.8 p.55) | not valid for large/non-incremental RE-EE; conditions on study-period structure (§ p.43) |
| Limits-Shifting | upper bound on carbon reduction g.CO2eq (§2 p.4) | neither (idealized upper bound, means/std over 8760 starts) (§3 p.5) | neither; no 1-alpha claim (§3 p.5) | perfect future knowledge, infinite capacity, zero overhead (§3.2 p.5) | carbon-agnostic baseline; global avg 368.39 g/kWh (§3.1.3 p.6) | bound is optimistic; real reductions lower (§5, §5.3.1) |
| LetsWait | avg regional carbon intensity signal + simulated savings (§2, §3.3) | neither; no guarantee (§3) | neither (§3) | perfect forecast in potential analysis; i.i.d. normal noise sigma=0.05*mean (§3, §5.1.1) | baseline schedule (jobs at 1am / at issue) (§5.1.1) | N/A - no guarantee (§5.3 lists practical limits) |
| **TCL-DRCC** | TCL power schedule (q_i,t), ESS, carbon allowance (§2 p.1236) | **POPULATION chance constraint, violation <= epsilon** (Eq.14 p.1237; Eq.38 p.1239) | **STATISTICAL; distributionally robust over inf-Wasserstein set** (Eq.38-40 p.1239-40) | convexity + monotonicity; inf-Wasserstein ambiguity set radius r; finite empirical support (§IV-A, §III) | worst-case distribution in ambiguity set (DRCC); empirical dist for CVaR (§III-IV) | more conservative -> higher cost as r grows; convexity/monotonicity restricted (Table VII; Eq.41) |
| SmartCharge-MEF | Marginal Emission Factors gCO2/kWh (§2 p.1) | population averages over year/test set (§3 p.11) | neither; no probabilistic guarantee (§3) | linear-regression MEF (Hawkes); no structural change (§3, §2.2) | calculated-MEF ground truth under perfect foresight = estimate (§3 p.10) | described as conservative estimate; no FP/coverage cost (§3, §6) |
| Storage-Sched | battery charge/discharge x_i(t) (§2 p.6) | worst-case over interval uncertainty set (RO) (§3 p.2,6) | robust worst-case-in-set; tunable to prob 1-eps via budget Gamma (§4 p.6) | no distribution assumed; only mean + interval bounds; LP (§3-4) | interval bounds [l-sigma, l+sigma] from forecast (§4) | conservatism grows w/ Gamma; higher Gamma -> lower performance (§4.1) |
| SmartCharge-TOU | EV per-period charge decision, binary x_t^k (§2 p.6) | neither; GA heuristic (§3) | neither; no coverage guarantee (§3) | MEF linear fit R^2=0.961; normal connect/disconnect times (§2.2, §3) | not stated (§3) | N/A - no guarantee (empirical cost-carbon tradeoff) (§4.2) |
| MultiCrit-EV | continuous EV energy allocation y_i,t (LP) (§2 Eq.4) | neither; deterministic LP optimum per day (§3) | deterministic LP; no 1-alpha (§3-B, §IV) | linear/convex costs; price-taker; perfect foresight of windows (§II-B, §IV-F) | FIFO baseline + cost-only LP (lambda=0); supported Pareto frontier (§III-B, §IV-D) | weighted-sum recovers only supported Pareto points; perfect-foresight optimistic (§IV-D, §IV-F) |
| CarbonExplorer | min operational+embodied carbon; renewable/battery/server sizing (§2 p.3) | neither; deterministic annual-fraction metric (§3 p.6) | deterministic exhaustive search; no 1-alpha (§2, §5) | hourly renewable linearly scaled; 40% flexible workloads; 1C rate (§4.1, §5) | modeled hourly supply/demand; avg-daily gen = "overly optimistic" (§4.1 p.6) | long tail: >5x renewables for 95->99.9% coverage; greedy/heuristic CAS (§4.1, §4.3) |
| CarbonEdge | min edge-placement carbon f; placement x_ij, power y_j (§4.2 p.6) | neither; hard latency constraint per placement (§4.2 Eq.2) | deterministic OR-Tools optimization; no 1-alpha (§4.3, §5.1) | availability of real-time + forecast CI; avg forecast CI l_j (§2.2, §4.2) | per-app latency limit t_i; forecast/avg carbon intensity (§4.2) | carbon savings cost latency (<5.5ms testbed, up to 14.3ms sim); +energy vs energy-aware (§1, §6.3.5) |
| Measuring-AI | measured CO2 of AI jobs gCO2eq, kWh (§2 p.1) | neither; measurement framework (§3) | neither; no 1-alpha (§3) | oracle-perfect CI for optimization; pause/resume instant + zero energy (§6, §6.1.2) | estimates are explicit underestimates (GPU-only) (fn.1 p.3) | N/A - no guarantee (§3) |
| GreenMirage | location- vs market-based carbon intensity + savings discrepancy (§2 p.1,4) | neither; empirical measurement study (§3 p.1) | neither; no 1-alpha (§3) | renewables=0 CEF; grid exchange ignored; f=0 (no PPA) for main claims (§3, §3.2) | market-based CI treated as more accurate for non-PPA consumers (§2.3, §4) | N/A - no guarantee (§3) |
| EnsembleCI | continuous carbon intensity gCO2e/kWh, 96h (§2 p.1) | POPULATION; avg MAPE across grids/runs (§3 p.4) | neither; no formal guarantee, no intervals (§3 pp.3-4) | none formal; static ensemble weights post-train (§3) | historical 24h groundtruth CI (§4.1 p.4) | no intervals -> no coverage; CarbonCast excluded as sublearner (arch restriction) (§3) |

Guarantee summary: 0/15 per-case. 3/15 carry an actual statistical/robust guarantee, all POPULATION-level: CAC-Datacenters (SLO chance constraint), VarValue (bootstrap CI), TCL-DRCC (DRCC chance constraint); Storage-Sched is robust worst-case-in-set (deterministic within set, tunable to prob 1-eps). The other 11 state no guarantee.

---

## Table 2 - Performance landscape

"speedup" = computational speedup ratio. No paper in the corpus reports a screening/surrogate speedup-vs-miss frontier; "charges" columns are N/A where no speedup is claimed. FN/FP: no paper is a classifier/screener, so no FN/FP rate exists except TCL-DRCC's constraint-violation rate (analogue).

| paper | system | speedup | charges training? | charges data gen? | charges verification solves? | FN rate | FP rate | baseline |
|---|---|---|---|---|---|---|---|---|
| CarbonCast | 6 grid regions (CISO,PJM,ERCOT,ISO-NE,SE,DE) (§2.1 p.2) | none (absolute runtime only, ~20min train, 0.15-0.5s/forecast) (§4.6 p.6) | N/A (training dominates runtime) (§4.6) | N/A (public data) | N/A (no verify stage) | none (not a classifier) | none | SARIMA (SOTA1) + DACF (SOTA2) (§4.5 p.5) |
| CAC-Datacenters | Google fleet, >20 datacenters, >15.5 TWh (§2 p.1272) | none (§4) | N/A | N/A | N/A | none | none | structural time-series model; carbon-agnostic scheduling (§IV p.1278) |
| VarValue | 6 US ISOs (CAISO,ERCOT,ISONE,MISO,NYISO,PJM) (§2 p.49) | none (§4) | N/A | N/A | N/A | none | none | Graff Zivin 2014, Siler-Evans 2012, Novan 2015 estimates (§4 pp.58,61) |
| Limits-Shifting | 123 regions, 99 datacenter sites (§3.1.1 p.4) | none (§4) | N/A (traces) | N/A | N/A | none | none | carbon-agnostic scheduling (§3.1.3 p.6) |
| LetsWait | 4 regions (DE,GB,FR,CA), single-node sim (§3.1) | none (§4) | N/A (no ML trained) | N/A | N/A | none | none | jobs at fixed 1am (Sc.I) / at issue (Sc.II) (§5.1.1, §5.2.1) |
| TCL-DRCC | single 4-zone building HVAC (§V-A p.1241) | none; **SLOWER than CVaR baseline** (Table IV p.1242) | YES (real: NN forecasts load/temp) (§V-A) | YES (synthetic: 5000 Gaussian samples) (§V-A) | YES (bilevel feasibility check in binary search) (Alg.1,3) | violation rate eps_hat: 0.0464 (HL) / 0.0502 (BCD) / 0.0224 (CVaR) at N=500, r=10%, target eps=0.1 (Table VI p.1242) | none (not a classifier) | Oracle, SG, RO, CVaR-DRCC, MILP-DRCC (§V-C1 pp.1242-43) |
| SmartCharge-MEF | German grid, 2017 (§2 p.1) | none (§4) | N/A | N/A | N/A | none | none | dumb charging (max power at arrival); AEF vs MEF (§4.5 p.10) |
| Storage-Sched | NE-US distribution grid, 1341 meters/100 transformers (§5.1 p.8) | none (§4) | N/A (NN trained, no cost reported) | N/A | N/A | none | none | Optimal Offline; Online LP; PreDay; ARIMA/TBATS forecasts (§5.2.1, §6.1) |
| SmartCharge-TOU | Tianjin distribution network; 400/600/800 EVs (§2, §4 p.10) | none (LS-GA; convergence slower w/ more EVs) (§4) | N/A | N/A | N/A | none | none | Strategy 1 = uncontrolled charging (§4 p.10) |
| MultiCrit-EV | Vietnam (EVN) system, 300-EV station (§2 p.2) | none (absolute: dispatch LP ~2ms, charge LP ~0.03s) (§IV-D p.4) | no ML training (pure LP) (§IV) | N/A (EVN data) | N/A | none | none | FIFO + cost-only LP (lambda=0) (§III-B, §IV) |
| CarbonExplorer | Meta 13 US datacenters (§2 p.4) | none (exhaustive/greedy search) (§5 p.9) | N/A (no ML) | N/A (EIA + Meta traces) | N/A | none | none | "Net Zero" annual REC/PPA matching (§3.2 p.4) |
| CarbonEdge | 11-server FL testbed; 496 Akamai DC sim; 148 carbon zones (§3, §6.1) | none (placement runtime: ~3.3ms + 1.01s deploy; 50 apps/400 servers in 3s) (§4.3, §6.5) | N/A (no ML in method) | N/A (2023 traces) | N/A | none | none | Latency-aware / Energy-aware / Intensity-aware (§6.1.3 p.8) |
| Measuring-AI | 11 models, 16 Azure regions (§2 p.5-6) | none (measurement) | YES (energy measured for 11 training runs) (§4) | N/A | N/A | none | none | unoptimized run (no time/region shift) (Fig.5, Table 2) |
| GreenMirage | 123 regions; 5 AWS regions detail (§3.3, §4.3) | none (§4) | N/A (no model trained) | N/A | N/A | none | none | carbon-unaware baseline + location-based eval (§4.1-4.3) |
| EnsembleCI | 11 grids (6 US, 5 EU) (§2 Table 1 p.2) | none (accuracy focus; qualitative only) (§1) | N/A (numeric not reported) | N/A (CarbonCast v3.0 dataset) | N/A | none | none | CarbonCast; internal LightGBM/CatBoost/NN (§2.3, §3) |

Performance summary: 0/15 report a speedup-vs-miss frontier. Fastest absolute solves: MultiCrit-EV (~0.03s charge LP), CarbonEdge (~3.3ms placement). Only TCL-DRCC reports a constraint-violation rate (the sole FN-analogue), and it is SLOWER than its baseline.

---

## Table 3 - Boundary / distribution reporting

"reports critical buses?" = no paper models buses; column reports the paper's nearest analogue (critical region/zone/time/unit). "error depth" = whether the paper reports where errors/misses fall in magnitude (shallow vs severe).

| paper | reports outcome distribution near limit? | reports critical buses? (analogue) | reports error depth? | numbers |
|---|---|---|---|---|
| CarbonCast | No limit; reports MAPE CDFs + 90/95th pctile (§4.2.2, Tables 4-5) | region-level: high-renewable regions higher MAPE (CISO/DE ~13-14%) (§4.3 p.5) | error grows with horizon; no severity-vs-limit (§4.3) | 90th-pctile MAPE improvement 15.83-25.57% vs eq-based (§4.2.2) |
| CAC-Datacenters | Yes (analogue): APE histograms Fig.5; SLO one-day/month (§IV p.1278) | cluster X vs Y predictability differs; West-US-type variance (§IV) | severe tail APE 50-100% for rare/transient clusters, omitted from Fig.5 (§IV) | median APE <10% for >90% clusters; VCC 18-33% above avg load (§IV) |
| VarValue | Box-whisker of MOER/MEDR by region/season (Figs.3-4); MOER 95% CIs (Table 2) | MISO highest MOER 1870; CA lowest 896 lb/MWh (Table 2 p.58) | proxy error: NYISO regional-avg overestimates solar PV displacement by ~190 lb/MWh (14%) (Table 3) | wind-site MEDR spread 1-4% (§4.1); regional MOER CIs (Table 2) |
| Limits-Shifting | Carbon-intensity distribution across regions; CV histograms (§4.1, Fig.3a) | Asia highest avg CI ~540; Sweden lowest ~16 g/kWh (§5.1.1) | prediction error injected as perturbation; +10-12% carbon at 50% error (§6.2) | 46% regions >400 g/kWh; global CV 0.12; 40x high/low ratio (§4.1) |
| LetsWait | Density plots of CI values per region (Fig.4); shifting-potential histograms (Fig.7) | CA highest shifting potential; FR almost none (§4.3) | no error-vs-limit; savings plateau w/ window (§5.1.2) | "44% of days CI reduced >80 g/kWh if shifted 6-8am" CA (§4.3) |
| TCL-DRCC | scalar violation prob eps_hat only; NO severity/margin histogram (§V-B2, Tables VI-VII) | regions S1/S2/S3 (CAISO/NW/ERCOT); Zone 1 does pre-cooling (§V-C2-3) | NOT FOUND (only scalar violation prob, no severity distribution) (§6) | eps_hat 0.0176-0.1932 across N and r sweeps (Tables VI-VII) |
| SmartCharge-MEF | Fig.9 histogram of CO2 savings; forecast mass at/below zero (§5.3.3) | night 0-5am low-load high-MEF, highest saving (§5.3.1) | Yes: 14.4% of events increase emissions; 441 zero-saving arrivals (§5.3.3) | forecast saves in 85.6%; loss only 0.42pp (7.27->6.85%) (§5.3.3) |
| Storage-Sched | MAPE box plots (Fig.3); NO margin-to-limit distribution (§6.1) | charge 1-4pm (low MCI), discharge 6-9am (high) (§6.2) | NOT FOUND | 20.14% NN MAPE; 23.3% emissions cut (1.5h battery) (§6.1, §6.3) |
| SmartCharge-TOU | violin density of per-EV cost/emissions by strategy (Figs.13-14) | high MEF 23:00-4:00 (coal marginal); EV connect 11-17,23-24h (§2.2-2.3) | NOT FOUND (no decision-boundary error) (§6) | max daily MEF diff 207.77 (workday)/114.78 (weekend) g/kWh (§2.2) |
| MultiCrit-EV | supported Pareto frontier spread (Fig.5); charging heatmaps (Fig.4) | low-carbon window late-morning/early-afternoon (PV+hydro) (§IV-B) | NOT FOUND (no decision-error concept) (§6) | Pareto bill ~10.5-13.0 MVND, emissions ~1400-1650 kg/day (§IV-D) |
| CarbonExplorer | renewable-gen histograms (Fig.5); coverage long-tail (Fig.8); battery-charge density (Fig.16) | solar-only regions (NC,GA,TN,AL) struggle; OR extreme wind fluctuation (§5.2, §4.2) | NOT FOUND (no error/screening framing) | >5x renewables for 95->99.9% coverage; best-10-days 2.5x avg (§4.1) |
| CarbonEdge | **CDF of pairwise carbon-intensity differences vs radius D** (Fig.5) | Central EU highest inter-zone variation (19.5x snapshot, 10.8x yearly) (§3.1) | NOT FOUND (no screening error) | at D=200/500/1000km: 32%/57%/78% of DCs have neighbor >20% diff; 12%/27%/45% >40% (§3.1 p.5) |
| Measuring-AI | emissions distribution across regions/time (Figs.1-2, min/max/quartiles) | West US high variance; region choice largest lever (§6, Abstract) | reduction depends on job length: short jobs >30% (up to 80%), long <1.5% (Fig.3) | Flexible Start up to ~80%; Pause&Resume up to ~25% (Figs.3-4) |
| GreenMirage | **histogram of CI_res-over-CI_lb increase, 123 regions, median 11.9%, tail 194%** (Fig.3); discrepancy CDFs (Figs.10,13) | high solar+wind regions most divergent (S.Australia 194%, CA large); Ontario/TX ~0 (§4.3, §5.3) | Yes, sign-flipping: reported savings become emission INCREASES (spatial +3%, DE +2.5%) (§4.1-4.2) | overestimation up to 55.1%; up to 28.2% less savings than claimed (Abstract, §4.3, §5.3) |
| EnsembleCI | per-grid MAPE table (Table 2); NO residual histograms/quantiles (§6) | ES highest MAPE 21%; high-renewable grids harder (§2.1-2.2) | error growth over horizon (DE +2.66% vs CarbonCast +14.25%) (§4.2) | avg MAPE 5.92/8.16/9.08/9.56 (d1-4); 19.58% avg improvement (Table 2, §1) |

Distribution summary: 4 papers report a distribution-of-outcomes-relative-to-a-threshold quantity that is the closest analogue to margin/proximity density -- CarbonEdge (CDF of pairwise carbon differences by radius), GreenMirage (histogram of CI residual increase, median 11.9% / tail 194%), SmartCharge-MEF (histogram of savings with mass below zero), Limits-Shifting (carbon-intensity CV distribution). None frames it as an abstention/deferral density.

---

## Fact list (no prose, no recommendations)

### Which papers make per-case guarantees
- None. 0/15. All papers: NOT FOUND for per-case guarantee.
- 3 make POPULATION statistical guarantees: CAC-Datacenters (SLO chance constraint P[...]<=gamma, §3-C Eq.8 p.1277); VarValue (block-bootstrap 95% CI, fn.16 p.48); TCL-DRCC (DRCC chance constraint violation <= epsilon, Eq.14 p.1237).
- 1 makes a robust worst-case-in-set guarantee (deterministic within an interval uncertainty set, tunable to prob 1-eps via budget Gamma): Storage-Sched (§4 p.6, Bertsimas-Sim price of robustness).

### Which papers screen under-voltage
- None. 0/15. No paper models or screens voltage; under-voltage NOT FOUND in all 15.

### Which papers explain a floor or ceiling mechanistically
- None for a screening/deferral rate (0/15 have a screening/deferral rate).
- Mechanistic ceiling/floor explanations for OTHER quantities:
  - Limits-Shifting: temporal-shifting benefit ceiling from low carbon-intensity variability; >70% regions CV<0.1; 365x slack -> only 3.1x reduction (§1 p.2, §5.2.6 pp.11-12).
  - SmartCharge-MEF: merit-order dilemma -- baseload lignite/nuclear/coal at low load causes high night MEF, setting the saving ceiling and negative MEF-load correlation (§5.1 p.11).
  - CarbonExplorer: 24/7 coverage hard tail -- solar is daytime-only so solar-only regions cap ~50%; diminishing returns create the long tail (§4.1 p.6).
  - Measuring-AI: reduction floor/ceiling by job length -- short jobs benefit from Flexible Start, long jobs cannot (average over days); Pause&Resume opposite (§6.1.1 p.4).
  - CarbonEdge: diminishing-returns ceiling on carbon savings vs latency limit; savings saturate (EU 10->25ms adds only 4%) (§6.3.2 p.10).
  - TCL-DRCC: violation rate falls as sample size N rises and as Wasserstein radius r rises; no floor/ceiling tied to distribution mass (§V-B2 p.1242).
  - GreenMirage: discrepancy floor is 0 for regions with no solar/wind (CI_res = CI_lb); mechanistic via CI_res formula (§3.2, §4.3).

### Which papers report any density-near-threshold quantity
- None frames it as abstention/deferral density near a decision threshold (0/15).
- Closest distribution-mass-vs-threshold quantities:
  - CarbonEdge: CDF of pairwise carbon-intensity differences vs radius D; 32%/57%/78% of edge DCs have a neighbor exceeding 20% carbon difference at D=200/500/1000 km; 12%/27%/45% exceed 40% (§3.1 p.5, Fig.5). Closest to a threshold-mass measure.
  - GreenMirage: histogram of CI_res-over-CI_lb increase across 123 regions, median 11.9%, long tail to 194% (S. Australia) (§3.3 p.5, Fig.3); discrepancy CDFs over 100+ regions, up to 50.8% (temporal) / 55.1% (autoscaling) (Figs.10,13).
  - SmartCharge-MEF: histogram of CO2 savings on test set; forecast distribution has mass at and below zero (14.4% emission-increase events) (§5.3.3 p.13, Fig.9).
  - Limits-Shifting: distribution of carbon-intensity CV across regions; 46% of regions >400 g/kWh; global CV 0.12 (§4.1 pp.6-7, Fig.3a).
  - CarbonExplorer: histograms of daily renewable generation; best-10-days ~2.5x average, coverage long-tail (§4.1 p.6, Figs.5,8).
  - VarValue: box-whisker distributions of MOER/MEDR across region-season clusters (§3.1, Figs.3-4).
  - CAC-Datacenters: APE histograms (Fig.5); median APE <10% for >90% of clusters, severe tail 50-100% omitted (§IV p.1278).

### Which papers beat 3.29x @ 4.72% missed (or 1.6x @ <1% missed), and on what system
- None. 0/15. No paper reports a speedup-vs-missed-detection tradeoff; every paper is NOT FOUND / NOT COMPARABLE for this frontier.
- No paper reports any speedup ratio against a screening baseline (fastest absolute solves are MultiCrit-EV ~0.03s and CarbonEdge ~3.3ms placement, neither paired with a miss rate).
- Closest miss-analogue numbers (not speedup-paired):
  - TCL-DRCC: constraint-violation rate eps_hat = 0.0464 (HL-DRCC) / 0.0502 (BCD-DRCC) at target epsilon=0.1, N=500, radius 10%, on a 4-zone building HVAC -- but the methods are SLOWER than the CVaR baseline, not faster (Table IV, Table VI p.1242).
  - SmartCharge-MEF: forecast achieves CO2 reduction in 85.6% of cases, increases emissions in 14.4%, on the German grid; average saving loss vs perfect foresight only 0.42 pp (§5.3.3 p.13).
