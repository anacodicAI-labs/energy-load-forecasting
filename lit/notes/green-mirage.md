# The Green Mirage

## 1. CITATION (verbatim)

- Authors in order: Diptyaroop Maji, Noman Bashir, David Irwin, Prashant Shenoy, Ramesh K. Sitaraman (p. 1)
- Affiliations: Diptyaroop Maji - University of Massachusetts Amherst; Noman Bashir - Massachusetts Institute of Technology; David Irwin - University of Massachusetts Amherst; Prashant Shenoy - University of Massachusetts Amherst; Ramesh K. Sitaraman - University of Massachusetts Amherst (p. 1)
- Title: "The Green Mirage: Impact of Location- and Market-based Carbon Intensity Estimation on Carbon Optimization Efficacy" (p. 1)
- ACM Reference Format (verbatim): "Diptyaroop Maji, Noman Bashir, David Irwin, Prashant Shenoy, and Ramesh K. Sitaraman. 2024. The Green Mirage: Impact of Location- and Market-based Carbon Intensity Estimation on Carbon Optimization Efficacy. In The 15th ACM International Conference on Future and Sustainable Energy Systems (E-Energy '24), June 4-7, 2024, Singapore, Singapore. ACM, New York, NY, USA, 12 pages. https://doi.org/10.1145/3632775.3639587" (p. 1)
- Venue: The 15th ACM International Conference on Future and Sustainable Energy Systems (E-Energy '24), June 4-7, 2024, Singapore, Singapore. ACM, New York, NY, USA (p. 1)
- Pages: 12 pages (p. 1)
- Year: 2024 (p. 1)
- Copyright: "2024 Copyright held by the owner/author(s)." ACM ISBN 979-8-4007-0480-2/24/06 (p. 1)
- DOI: https://doi.org/10.1145/3632775.3639587 (p. 1)
- arXiv ID: arXiv:2402.03550v1 [cs.DC] 5 Feb 2024 (p. 1, left margin)
- VERSION: Preprint (arXiv v1, 5 Feb 2024) of a version published at E-Energy '24; arXiv left-margin stamp reads "arXiv:2402.03550v1 [cs.DC] 5 Feb 2024" (p. 1)
- Keywords: green energy attribution, power purchase agreements, carbon reduction discrepancies, carbon-aware demand response (p. 1)
- CCS Concepts: General and reference -> Estimation; Metrics; Hardware -> Impact on the environment (p. 1)

## 2. PROBLEM

- Quantity estimated: carbon intensity (CI) of electricity, in grams CO2eq per kWh, computed two ways - location-based carbon intensity CI_lb and market-based carbon intensity CI_mb / residual CI_res. Continuous. (Abstract, p. 1; §3, §3.1, §3.2, p. 4)
- Downstream quantity: carbon savings / carbon reduction reported by carbon-optimization techniques (continuous, percent). (Abstract, p. 1; §4, p. 6)
- Decision made with it: carbon-aware optimization decisions - where and when to run flexible electricity loads (which region to route to, which hour to schedule, how many resource instances to allocate). (§2.3, p. 3; §4, p. 6)
- Test systems / regions / workloads: Grid + carbon-intensity data from 123 regions worldwide, from Electricity Maps [9] (§3.3, p. 5; Fig. 3, Fig. 13). Named grids in detail: California (CAISO), Texas (ERCOT), New England (ISO-NE), UK, South Australia (AUS-SA), Norway, Germany, New South Wales (NSW), Ontario. (Figs. 1, 6, 7, 8, 11, 17; Table 1). Three carbon-optimization techniques evaluated: carbon-aware spatial load shifting (load balancer, Maji et al. [25]), carbon-aware temporal load shifting (job scheduler, Wiesner et al. [41]), carbon-aware resource autoscaling (CarbonScaler, Hanafy et al. [18]). (§4, p. 6-7). Simulated for a day in 2022; autoscaling over 5 AWS cloud regions; temporal shifting over 100+ regions using Electricity Maps 2022 data. (§4.1, §4.2, §4.3, p. 6-8)
- Contingency order (N-1/N-2/N-k): NOT FOUND
- Active constraints (voltage/thermal/stability/feasibility): NOT FOUND (only operational constraints mentioned are workload latency constraints and job deadlines/flexibility windows, e.g. 24-hour deadline for a 2-hour job (§2.3, p. 3), +-8 hr / +-12 hr flexibility windows (§4.2, §4.3), latency constraint on load balancer (§4.1, p. 6))

## 3. GUARANTEE

- PER-CASE or POPULATION: Neither. No formal guarantee stated. This is an empirical / data-driven measurement study of discrepancies. (Abstract, p. 1; "we take a data-driven approach", p. 2)
- DETERMINISTIC or STATISTICAL (prob 1-alpha): NOT FOUND (no probabilistic coverage / confidence statement)
- Assumptions (exchangeability/i.i.d./convexity/bounded model/known distribution): No statistical assumptions of that kind. Modeling assumptions stated: all renewables (solar and wind) treated as carbon-free with zero emissions (§3, p. 4; §3.2, p. 4); electricity exchange between grids ignored "for simplicity" (§2.1, p. 3); "we only consider solar and wind energy when we say renewables under contract" (§3.2, p. 4); analysis of PPA effects assumes consumers WITHOUT PPAs (f=0) for main discrepancy claims (§3.3, p. 5; §4, p. 6)
- What EXACTLY is bounded: NOT FOUND (no theorem/proposition/lemma). Paper contains no numbered theorems or propositions. Numbered items are equations only: Eq. (1) Average Carbon Intensity CI_avg = sum(E_i * CEF_i) / sum(E_i) (§2.1, p. 3); Eq. (2) CI_lb = sum(E_i * CEF_i) / E (§3.1, p. 4); Eq. (3) CI_res = sum((E_i - E_i^ppa) * CEF_i) / (E - E_ppa) (§3.2, p. 4); Eq. (4) CI_mb = (1 - f) * CI_res (§3.2, p. 4); Eq. (5) DC = min(0.67 * CI_i + 0.33 * d_i), i = 1...N (spatial load balancer decision rule, §4.1, p. 6)
- Relative to what (true value/surrogate): Discrepancy measured between location-based evaluation and market-based evaluation of the SAME optimization decisions (OPT_lb_EVAL_lb vs OPT_lb_EVAL_mb), and between optimize+evaluate under each method. Market-based CI_mb / CI_res is treated as the more accurate accounting for consumers without PPAs (§2.3, p. 3; §4, p. 6). Approximation: for spatial load balancer they used a "representative implementation" of the algorithm and substituted average carbon intensity for marginal carbon intensity (§4.1, p. 6)
- COST (conservatism/FP rate/coverage loss/restricted architecture): NOT FOUND (no guarantee, so no stated cost of a guarantee)

## 4. HEADLINE NUMBERS

- Speedup: NOT FOUND (paper is not a compute-speedup / screening-acceleration paper; no speedup metric). Autoscaling can "finish faster" qualitatively via extra instances (§2.3, resource autoscaling, p. 4) but no numeric speedup.
- EXACT overestimation formula/procedure: Discrepancy is the difference in reported carbon savings (%) between OPT_lb_EVAL_lb and OPT_lb_EVAL_mb for the same decisions; and difference between OPT_lb_EVAL_lb and OPT_mb_EVAL_mb. Computed empirically per region/day from Electricity Maps data; extreme case assumes all renewables (solar+wind) contracted out via PPA (§4, p. 6; §3.3, p. 5). No closed-form beyond Eqs. (2)-(4).
- Charges for data gen: NOT FOUND (no formal data-generation budget; uses historical Electricity Maps 2022 data) (§3.3, p. 5)
- Charges for training: NOT FOUND (study does not train its own model for the discrepancy metric)
- Charges for calibration: NOT FOUND
- Charges for verification: NOT FOUND
- Baseline: Two baselines used. (a) Carbon-unaware baseline (nearest-region load balancer / single-instance autoscaler / job run at arrival) against which carbon savings are measured. (b) Location-based evaluation (OPT_lb_EVAL_lb) used as the reference the market-based evaluation is compared against. (§4.1-4.3, p. 6-8)
- Error rates + definitions: NOT FOUND (no false-positive / false-negative / miss rate defined; this is not a screening/classification paper)
- Headline overestimation numbers (carbon reduction %):
  - Possible overestimation of up to 55.1% in reported carbon reductions across the three techniques (Abstract, p. 1; §4.3, p. 8; Fig. 13; §8, p. 11)
  - Market-based method can yield up to 28.2% less carbon savings than claimed by location-based method for consumers without PPAs (Abstract, p. 1; §5.3, p. 9; §8, p. 11)
  - CI_res estimates can vary by up to 194% vs CI_lb if all solar and wind in a region contracted out (across 123 regions); highest difference 194% in South Australia (§1 contribution 1, p. 2; §3.3, p. 5; Fig. 3)
  - Median increase in CI_res over CI_lb across 123 regions = 11.9% (§3.3, p. 5; Fig. 3 caption states across 123 regions)
- Spatial load shifting numbers:
  - Carbon-aware load balancer reduces emissions up to 15.4% per kWh vs carbon-unaware baseline under OPT_lb_EVAL_lb (§4.1, p. 6)
  - Up to 3.1% MORE carbon per kWh under OPT_lb_EVAL_mb when all renewables under PPA (ISO-NE case) (§4.1, p. 6-7)
  - Maximum discrepancy observed 17.2% per kWh: location-based shows 14.2% carbon savings, market-based shows 3% carbon emission INCREASE (§4.1, p. 7; Fig. 7c)
  - Maji et al. original reported 21% average carbon reduction vs nearest-region baseline (§4.1, p. 6)
  - Under market-based optimize+evaluate: max 6.7% savings with 50% PPA; only 2.2% savings at 100% PPA (13.2% less than OPT_lb_EVAL_lb) (§5.1, p. 8-9)
- Temporal load shifting numbers:
  - Wiesner et al. reported nightly jobs at 1 a.m. with +-8 hr window: 34.8% carbon reduction in California under location-based (§4.2, p. 7)
  - Same job under OPT_lb_EVAL_mb (all renewables under PPA): only 10.3% savings in California -> 24.5% discrepancy (§4.2, p. 7)
  - Germany: 13.7% reduction under location-based; up to 2.5% emission INCREASE under OPT_lb_EVAL_mb; 16.2% discrepancy (§4.2, p. 7-8; Fig. 8, Germany 2.9% more emissions vs carbon-unaware scheduler per Fig. 8 caption)
  - Over 100+ regions (Wiesner et al. algorithm, 2022 data): average discrepancy 13.7%, maximum potential discrepancy 50.8% (§4.2, p. 8; Fig. 10)
  - Market-based optimize+evaluate (OPT_mb_EVAL_mb): only 10.8% (California) / 2.9% (Germany) savings with +-8 hr window; up to 24% (Calif.) / 10.8% (Ger.) less savings vs OPT_lb_EVAL_lb (§5.2, p. 9-10)
- Resource autoscaling numbers:
  - CarbonScaler location-based (OPT_lb_EVAL_lb): average 29.2% savings across 5 regions vs single-instance baseline; max instances = 8 (§4.3, p. 8)
  - Market-based evaluation (OPT_lb_EVAL_mb): reduced to 9.9% average across those regions; average discrepancy 19.2%; maximum potential discrepancy 32.2% in California (§4.3, p. 8)
  - Over 100+ regions: average discrepancy 11.9%, maximum discrepancy 55.1% (§4.3, p. 8; Fig. 13)
  - ML job = 24-hour ResNet18 [19] training, interruptible, must finish within 24 hr (§4.3, p. 8)
  - Market-based optimize+evaluate (OPT_mb_EVAL_mb): up to 28.2% less savings than location-based across regions; Ontario only exception (§5.3, p. 9)
  - Table 1 carbon savings by region (loc-based vs market-based at 25/50/75/100% PPA): Texas 11.3 | 9.2 6.8 3.9 0.8; New South Wales 18.2 | 14.2 9.6 5.2 3.5; Germany 24.7 | 20.7 15.6 9.4 1.0; California 35.7 | 31.0 25.2 16.8 7.5; Ontario 55.9 | 55.7 55.7 55.5 55.3 (Table 1, p. 10)
  - Even at 100% PPA CarbonScaler achieves 3.5% savings in NSW; never increases emissions vs baseline when optimizing market-based (§5.3, p. 10)
- Accuracy / estimation error / MAE / RMSE: NOT FOUND (no MAE/RMSE reported; the paper measures CI values and savings percentages, not point forecast error of a predictor)
- Reproducibility (seeds, n runs, error bars, single run): NOT FOUND (no random seeds, no number of runs, no error bars reported; simulations described as "for a day in 2022" and over regions, results shown as single traces/CDFs). CDF plots (Figs. 10, 13) aggregate over 100+ regions but no confidence intervals reported.

## 5. THRESHOLDS AND LIMITS

- Numeric limits (physical/grid): NOT FOUND (no voltage/thermal/stability limits; no security limit)
- Operational thresholds used in the optimizers studied:
  - Load balancer decision weight: DC = min(0.67 * CI_i + 0.33 * d_i) - 0.67 carbon weight, 0.33 distance weight (Eq. 5, §4.1, p. 6)
  - Job flexibility windows swept: +-8 hr (Wiesner original), swept +-0, +-2, +-4, +-6, +-8 hr (Fig. 9), and +-12 hr / 24-hour window (§4.2, p. 8; Fig. 9, Fig. 10)
  - Autoscaling max instances = 8; job deadline 24 hr (§4.3, p. 8)
  - CEF example values: coal 760 g/kWh, natural gas 370 g/kWh, all renewables 0 CEF (§2.1, p. 3)
- Justification/source each: CEF values stated as examples (§2.1). 0.67/0.33 weights are from the original Maji et al. [25] load balancer (§4.1). Flexibility windows from Wiesner et al. [41] and swept by the authors (§4.2)
- Sweeps + results: PPA percentage swept 0/25/50/75/100% (Figs. 6, 14, 15, 16, 17; Table 1); flexibility window swept +-0 to +-8 hr (Fig. 9) and to +-12 hr (Fig. 10 basis); results all show discrepancy grows with PPA % and (for temporal) with flexibility window. (§5.1-5.3, p. 8-10)

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]

- Histogram of percent increase in CI_res over CI_lb across 123 regions when all renewables contracted out: most regions cluster at low increase; long tail to ~194%; median 11.9% (Fig. 3, §3.3, p. 5)
- CDF of temporal-shifting discrepancy (OPT_lb_EVAL_lb vs OPT_lb_EVAL_mb) over 100+ regions: average 13.7%, up to 50.8% (Fig. 10, §4.2, p. 8)
- CDF of autoscaling discrepancy over 100+ regions: average 11.9%, up to 55.1% (Fig. 13, §4.3, p. 8)
- Seasonal distribution: difference between CI_res and CI_lb varies seasonally, larger in spring/summer (more solar); Fig. 5 shows monthly CAISO 2022 (§3.3, p. 5; Fig. 5)
- Diurnal distribution: difference higher during day than night (§3.3, p. 5; Fig. 16 shows temporal variation of CI decrease as residual mix gets browner)
- Which regions/methods most divergent: Regions with high solar+wind penetration most divergent (South Australia 194% max, California large). Regions with little/no solar+wind (Ontario, Texas) show negligible discrepancy - "regions with no solar and wind show no discrepancy" (§4.3, p. 8; §5.3 Ontario exception, p. 9). Fig. 6: with rising PPA%, AUS-SA and CAISO CI_res overtake ISO-NE (§3.3, p. 5)
- Where estimation errors fall relative to a decision (shallow/severe): Discrepancies can flip the sign of the outcome - reported savings become actual emission increases: spatial 3% increase / ISO-NE (§4.1); temporal Germany 2.5-2.9% increase (§4.2, Fig. 8); autoscaling "sometimes increased carbon emissions" (Fig. 12; §4.3). So some errors are severe enough to reverse the decision's benefit.
- Cross-region CI_res ranking can reorder: a region with lower CI_lb can end up with higher CI_res than another once PPAs applied (AUS-SA vs ISO-NE) - optimizer may route to a seemingly-green region that is actually browner (§3.3, p. 5; §7 discussion, p. 11)

## 7. SAMPLING / DATA GENERATION

- How sampled: Historical real-world data, not synthetic. Grid generation-mix and carbon-intensity data from Electricity Maps [9], 2022, for 123 regions worldwide (§3.3, p. 5; §4.2, §4.3). Norway residual-mix example from [2] (15% renewables in residual mix) (§3.4, p. 5)
- Oversample near a boundary: NOT FOUND (no importance sampling / boundary oversampling)
- How many points/regions/solves: 123 regions for CI-estimation analysis (Fig. 3, Fig. 13); 100+ regions for temporal-shifting and autoscaling discrepancy CDFs (§4.2, §4.3); 5 AWS cloud regions for CarbonScaler detailed (Texas, NSW, Germany, California, Ontario) (§4.3, p. 8); 3 named data-center regions for spatial (CAISO, ISO-NE, UK) (§4.1, p. 6); simulated "for a day in 2022" for the day-level analyses; PPA% swept 0-100% (§5)
- Convergence/filtering, acceptance rate: Some regions excluded from temporal analysis "due to data inconsistencies or because those regions are powered entirely by renewables" (§4.2, p. 8). Regions with no solar/wind naturally show zero discrepancy (CI_res = CI_lb) (§4.2, §4.3). No numeric acceptance rate reported. (§4.2, p. 8)

## 8. WHAT THEY CITE THAT MATTERS

- Selective prediction / reject / abstention: NOT FOUND (no such citations)
- Conformal prediction: NOT FOUND (no conformal-prediction citations)
- Carbon intensity estimation (location/market/marginal):
  - [9] Electricity Maps. 2018. Electricity Maps. Retrieved July 18, 2023 from https://www.electricitymaps.com/ (also [29] Electricity Maps 2022 granular data; [30] Electricity Maps 2022 CAISO/NO-NO3 data)
  - [40] Watttime. 2022. Watttime: The Power to Choose Clean Energy. https://www.watttime.org/
  - [39] United Sates [sic] Environmental Protection Agency. 2021. Greenhouse Gas Protocol: Scope 2 Guidance. https://ghgprotocol.org/sites/default/files/standards/Scope%202%20Guidance_Final_Sept26.pdf
  - [26] Diptyaroop Maji, Prashant Shenoy, and Ramesh K Sitaraman. 2022. CarbonCast: multi-day forecasting of grid carbon intensity. In Proceedings of the 9th ACM International Conference on Systems for Energy-Efficient Buildings, Cities, and Transportation. 198-207
  - [27] Diptyaroop Maji, Ramesh K Sitaraman, and Prashant Shenoy. 2022. DACF: day-ahead carbon intensity forecasting of power grids using machine learning. In Proceedings of the Thirteenth ACM International Conference on Future Energy Systems. 188-192
  - [35] Bo Tranberg, Olivier Corradi, Bruno Lajoie, Thomas Gibon, Iain Staffell, and Gorm Bruun Andresen. 2019. Real-time carbon accounting method for the European electricity markets. Energy Strategy Reviews 26 (2019), 100367
  - [2] AIB. 2023. European Residual Mixes. Retrieved July 19, 2023 ... AIB_2022_Residual_Mix_Results_.pdf
  - [17] Green-e. 2019. 2019 Green-e Residual Mix Emissions Rates (2017 Data). Retrieved July 14, 2023 from https://www.green-e.org/2019-residual-mix
  - [13] FlexiDAO. 2023. The Energy and Emissions Data Management Platform. ... ; [14] FlexiDAO and Electricity Maps. 2023. Granular Matters: Filling the data gap for granular carbon accounting
  - [39] listed twice for GHG protocol; also [37] United Nations 2020 carbon neutrality by 2050; [38] UN Net-zero
- Security boundary proximity / loadability margin: NOT FOUND
- Contingency screening with ML: NOT FOUND
- Deferral/abstention rate vs threshold/margin: NOT FOUND
- Carbon optimization / spatial-temporal shifting / autoscaling cited (relevant methods studied):
  - [25] Diptyaroop Maji [and others as listed] - spatial load balancer prototype (WattTime marginal data) - full field: [25] appears in refs as "Diptyaroop Maji, ..." (spatial load balancing; §4.1)
  - [41] Philipp Wiesner, Ilja Behnke, Dominik Scheinert, Kordian Gontarska, and Lauritz Thamsen. 2021. Let's wait awhile: How temporal workload shifting can reduce carbon emissions in the cloud. In Proceedings of the 22nd International Middleware Conference. 260-272
  - [18] Walid A Hanafy, Qianlin Liang, Noman Bashir, David Irwin, and Prashant Shenoy. 2023. CarbonScaler: Leveraging Cloud Workload Elasticity for Optimizing Carbon-Efficiency. Proc. ACM Meas. Anal. Comput. Syst. 7, 3, Article 57 (dec 2023), 28 pages. https://doi.org/10.1145/3626788
  - [7] Kai-Wen Cheng, Yuexin Bian, Yuanyuan Shi, and Yize Chen. 2022. Carbon-Aware EV Charging. In 2022 IEEE International Conference on Communications, Control, and Computing Technologies for Smart Grids (SmartGridComm). 186-192
  - [19] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2016. Deep residual learning for image recognition (ResNet, job used in autoscaling)
- Green-energy attribution / PPA / REC accounting (related work):
  - [20] Peter Holzapfel, Vanessa Bach, and Matthias Finkbeiner. 2023. Electricity accounting in life cycle assessment: the challenge of double counting. The International Journal of Life Cycle Assessment (2023), 1-17
  - [16] Google. 2021. 24x7 Carbon-Free Energy: Methodologies and Metrics
  - [5] Anders Bjorn, Shannon M Lloyd, Matthew Brander, and H Damon Matthews. 2022. Renewable energy certificates threaten the integrity of corporate science-based targets. Nature Climate Change 12, 6 (2022), 539-546
  - [6] Matthew Brander, Michael Gillenwater, and Francisco Ascui. 2018. Creative accounting: A critical perspective on the market-based method for reporting purchased electricity (scope 2) emissions. Energy Policy 112 (2018), 29-33
  - [28] Electricity Maps 2022 blog "green-electricity-contracts"
  - Power-flow / flow-tracing citations: [1] Sobhy M Abdelkader 2007 (transmission loss allocation, IEEE Trans. Power Systems 22, 4 (2007), 2240-2248); [4] Janusz Bialek 1996 (tracing the flow of electricity, IEE Proc. 143, 4 (1996), 313-320); [23] Daniel Kirschen and Goran Strbac 1999 (IEEE Trans. Power Systems 14, 4 (1999), 1312-1319); [24] Baowei Li, Yonghua Song, Zechun Hu 2013 (carbon flow tracing, IEEE Trans. Sustainable Energy 4, 4 (2013), 1100-1107); [34] Mirko Schafer et al. 2019; [36] Bo Tranberg et al. 2015 New J. Physics 17

## 9. RED FLAGS (yes/no + anchor)

- PER-CASE guarantee for contingency screening? No. No guarantee of any kind and no contingency screening in the paper. (whole paper)
- Screens UNDER-VOLTAGE? No. No voltage analysis. (NOT FOUND)
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically? N/A - no screening/deferral rate. Mechanistic explanation given instead for WHY discrepancy exists: CI_res = sum((E_i - E_i^ppa)*CEF_i)/(E - E_ppa) so removing zero-CEF renewables raises residual CI; discrepancy floor is 0 for regions with no solar/wind (CI_res = CI_lb). (Yes, for the discrepancy, §3.2, §4.3, p. 4, p. 8)
- Relates abstention/deferral rate to DENSITY/MASS near a threshold? No. No abstention/deferral mechanism. Discrepancy magnitude is related to solar+wind penetration mass, not to density near a decision threshold. (NOT FOUND for the specific abstention-vs-threshold framing)
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed? No such tradeoff exists in this paper - no speedup-vs-miss-rate curve, no missed-detection metric. (NOT FOUND)

## 10. UNCERTAIN

- Reference [25] (Maji et al. spatial load balancer): the full author list / title in the reference list was not fully legible in the extraction; text attributes the spatial load balancer prototype to "Maji et al. [25]" (§4.1, p. 6). Exact ref-[25] fields UNCERTAIN.
- "100+ regions" vs "123 regions": paper uses "123 regions" for CI-estimation (Fig. 3) and "over 100 regions" / "over 100+ regions" for temporal-shifting and autoscaling discrepancy CDFs (§4.2, §4.3). Whether these are the same 123 minus exclusions is stated as exclusions "due to data inconsistencies or ... entirely renewable" but exact count after filtering is not given. (§4.2, p. 8)
- Fig. 3 caption "123 regions" vs §3.3 text median 11.9% - the 11.9% median is stated in §3.3 text; tie to Fig. 3 is inferred from adjacency but both appear on p. 5.
- Reference [39] "United Sates" appears to be a typo for "United States" in the PDF reference list (transcribed as printed). (Refs, p. 12)
- CEF value 760 g/kWh is labeled "coal and natural gas have CEFs of 760 g/kWh and 370 g/kWh" (§2.1, p. 3) - mapping 760->coal, 370->natural gas inferred from order.
