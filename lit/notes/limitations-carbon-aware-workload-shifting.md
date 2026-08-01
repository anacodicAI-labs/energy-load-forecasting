# Notes: On the Limitations of Carbon-Aware Temporal and Spatial Workload Shifting in the Cloud

## 1. CITATION (verbatim)

- Authors (in order): Thanathorn Sukprasert, Abel Souza, Noman Bashir, David Irwin, Prashant Shenoy (p. 1).
- Affiliations: Sukprasert (University of Massachusetts Amherst, USA); Souza (University of Massachusetts Amherst, USA); Bashir (Massachusetts Institute of Technology, USA); Irwin (University of Massachusetts Amherst, USA); Shenoy (University of Massachusetts Amherst, USA) (p. 1).
- Title: "On the Limitations of Carbon-Aware Temporal and Spatial Workload Shifting in the Cloud" (p. 1).
- Venue (ACM Reference Format): "In Nineteenth European Conference on Computer Systems (EuroSys '24), April 22-25, 2024, Athens, Greece. ACM, New York, NY, USA, 18 pages." (p. 1).
- Year: 2024 (p. 1).
- DOI: https://doi.org/10.1145/3627703.3650079 (p. 1).
- ACM ISBN: 979-8-4007-0437-6/24/04 (p. 1).
- Copyright: "This work is licensed under a Creative Commons Attribution International 4.0 License." "(c) 2024 Copyright held by the owner/author(s)." (p. 1).
- arXiv ID: NOT FOUND.
- VERSION: Published (EuroSys '24 conference proceedings, page numbers 924-941, badges shown: Artifacts Available / Functional / Reusable, Results Reproduced) (p. 1). Preprint header/footer/comments: NOT FOUND.

## 2. PROBLEM

- This is a carbon-aware cloud computing / workload scheduling paper, NOT power-system contingency screening.
- Quantity predicted/classified: Not a prediction task in the contingency-screening sense. The paper quantifies an upper bound on carbon reduction (continuous, in g.CO2eq) achievable from spatiotemporal workload shifting (Abstract, p. 1; §3, p. 4).
- Decision made with it: When (temporal shifting: defer/interrupt job start) and where (spatial migration: which region to run/migrate a job to) to run cloud workloads to reduce carbon emissions (§2.2, p. 3; §3.2, p. 5).
- Test systems, bus/branch counts: NOT FOUND (no power-flow buses/branches). Analysis uses 123 geographical regions worldwide of carbon-intensity data; 99 known datacenter locations (35 GCP, 24 Azure, 23 AWS, 7 IBM, 10 Alibaba) (§3.1.1, p. 4).
- Contingency order (N-1/N-2/N-k): NOT FOUND.
- Active constraints (voltage/thermal/stability/feasibility): NOT FOUND (power-system sense). Practical constraints considered instead: datacenter capacity, latency/response-time SLOs, regional privacy regulations (GDPR/HIPPA), job slack, migration overhead (§1, p. 2; §2.2.1, p. 4; §5.1, p. 8).

## 3. GUARANTEE

- PER-CASE or POPULATION: NOT FOUND (no formal statistical guarantee). Results are empirical averages/upper bounds over 8760 potential start times per year across 123 regions; means and standard deviations / confidence intervals reported (§3.1.2 item 2, p. 5; §3.2.1, p. 5).
- DETERMINISTIC or STATISTICAL (prob 1-alpha): NOT FOUND (no 1-alpha coverage claim). Upper bounds are computed under idealized assumptions (perfect future knowledge, infinite capacity, zero overhead) (§3.2, p. 5; §5, p. 8).
- Assumptions: "we assume perfect knowledge of the future carbon-intensity and job length" (temporal, §3.2.1, p. 5); "we assume we know the job length and carbon-intensity across all the regions in the world" (spatial, §3.2.2, p. 5); migration/interruption/suspend-resume overheads ignored to give an optimistic upper bound (§2.2.1, p. 4; Table 1 rows Interruptibility/Spatial Migration = "Zero overhead", p. 6).
- What EXACTLY is bounded: An upper bound on carbon reduction (g.CO2eq and % of global average carbon-intensity) from spatiotemporal workload shifting. No theorem/proposition/lemma is stated. Verbatim theorem/proposition + number: NOT FOUND.
- Relative to what: Carbon reduction measured relative to a carbon-agnostic baseline (job runs immediately at arrival time/region). "Absolute Carbon Reduction is the difference between carbon emissions after any spatiotemporal workload shifting and the carbon-agnostic baseline" (§3.1.3 a, p. 6). "Global Average Reduction ... as a percentage of the global average carbon-intensity of 368.39 g.CO2eq/kWh" (§3.1.3 b, p. 6). Note it is an approximation/upper bound, not a true optimum under real constraints.
- COST (conservatism/FP rate/coverage loss/restricted architecture): The bound is optimistic (best-case), so real-world reductions are lower; costs of shifting noted qualitatively: idle capacity/over-provisioning increases embodied carbon and operational cost; underutilized originating datacenters (§5.1.2, p. 8; §5.3.1, p. 15). Formal FP/coverage cost: NOT FOUND.

## 4. HEADLINE NUMBERS

- Speedup: NOT FOUND (not a solver-acceleration paper). Reported quantities are carbon reductions, not speedups.
- Spatial, infinite capacity: global average carbon-intensity drops by 352 g.CO2eq, a 96% reduction vs global average, when all jobs migrate to Sweden (lowest annual avg CI ~16 g.CO2eq/kWh) (§5.1.1, p. 8; Fig 5a; Key Takeaway p. 8).
- Spatial, 50% idle capacity: reduction drops to 190 g.CO2eq (52% of global average emission); a 1.9x decrease vs ideal (§5.1.2, p. 8; Fig 5b; Key Takeaway p. 9).
- Spatial idle-capacity relation: 99% idle capacity -> ~16 g.CO2eq emission rate, 95.68% reduction; 50% idle -> 51.5% reduction; 0% idle -> 368.39 g.CO2eq (no reduction) (§5.1.2, p. 9). "for every 1% increase in global idle capacity, there is a corresponding ~1% reduction in global average emissions, equivalent to around 3.68 g.CO2eq" (§5.3.1, p. 15).
- Spatial + latency: adding 50ms latency constraint on top of 50% utilization drops average global reduction from 52% to 31% (§5.1.3 Key Takeaway, p. 9). With latency >=250ms all regions can migrate to greenest; infinite capacity -> emission reduced 92.5%; at 50% utilization -> reduced 45.7% (§5.1.3, p. 9; Fig 6a).
- Smart region-hopping: infinite-migrations yields <10 g.CO2eq more than 1-migration; difference <10 g.CO2eq; one migration captures majority of benefit (§5.1.4, p. 9-10; Fig 6b; Key Takeaway p. 10).
- Temporal deferrability (one-year slack): carbon reduction per unit job decreases from 154 to 70 g.CO2eq as job length rises from 1 hour to 168 hours (41.8% and 19% relative to average global emissions) (§5.2.1, p. 10; Fig 7a).
- Temporal interruptibility: reductions increase from 0 to 43 g.CO2eq per job as job length increases (ideal, one-year slack); 0 for 1-hour job (§5.2.2, p. 10; Fig 8a). 24H slack: peaks at 24-hour job length at 18.4 g.CO2eq (§5.2.2, p. 10; Fig 8b).
- Combined deferrability + interruptibility (ideal): 168-hour job with just deferrability = 19.0% saving; interruptibility adds another 11% (§5.2.3, p. 11). Short jobs: up to 154 g.CO2eq per unit job length, 42% reduction vs global average (§5.2.3 Key Takeaways, p. 11). Practical (24H slack): 168-hour job gains only 3% even if deferrable and interruptible (§5.2.3, p. 11; Fig 9b).
- Temporal equal distribution (one-year slack): global grouping 135 g.CO2eq, 37% vs average; ranges 60 g.CO2eq (Asia, 16%) to 189 g.CO2eq (Oceania, 51%) (§5.2.4, p. 11; Fig 10a).
- Temporal, real cloud workload distributions: Azure avg 100 g.CO2eq (27%), Google avg 112 g.CO2eq (30%) relative to global emissions (§5.2.5, p. 11). Regional ranges: Oceania 246->189 g.CO2eq (67% and 51%); Asia 43->60 g.CO2eq (§5.2.5, p. 11). Practical temporal shifting limited to 112 g.CO2eq (Key Takeaway p. 12).
- Temporal varying slacks: from 24h to one year, reductions vary 31 g.CO2eq to 127 g.CO2eq (8.4% and 34% relative to average). From 24h to 1yr, slack increases 365x while carbon reductions only increase 3.1x (§5.2.6, p. 11-12).
- 1% of very long-running jobs (>1 week) account for 90% of resource utilization and energy consumption in the Google trace (§5.2.5, p. 12).
- Charges for data gen: NOT FOUND (no data-generation solves; uses collected traces).
- Charges for training: NOT FOUND (no ML model trained in this paper).
- Charges for calibration: NOT FOUND (no calibration step).
- Charges for verification solves: NOT FOUND.
- Baseline: carbon-agnostic scheduling (run immediately at arrival time/region) (§3.1.3 a, p. 6; §6.3, p. 16).
- Error rates (FN/FP/missed/recall/precision/coverage): NOT FOUND (no classifier). Prediction/forecast error analyzed as an input perturbation, not an error-rate metric: uniformly random forecast error added; at 50% prediction error the carbon increase from temporal+spatial scheduling is ~10-12% (§6.2, p. 16; Fig 11b).
- Accuracy (MAE/RMSE/R^2/MAPE): No accuracy metric for this paper's own method (it assumes perfect knowledge). MAPE cited for prior work CarbonCast: "up to 14%" (§6.2, p. 16) and "4.80-13.93% across six regions" (§7, p. 17).
- Reproducibility: 8760 potential start times over a year; results reported as mean and standard deviation / confidence intervals (§3.1.2 item 2, p. 5; §3.2.1, p. 5). Error bars shown in Figures 10, 11a (p. 12-13). Seeds / number of runs / single-run: NOT FOUND. Artifact available (Zenodo https://zenodo.org/records/10790855, GitHub https://github.com/umassos/decarbonization-potential) (§A.2.1, p. 16).

## 5. THRESHOLDS AND LIMITS

- Numeric limits used as sweep parameters (not power-system limits):
  - Latency SLO swept: up to ~300ms; 50ms and 250ms called out (§5.1.3, p. 9; Fig 6a). Source of latency data: Google Cloud Inter-Region latency (GCP) [17] (§5.1.3, p. 9).
  - Idle/global capacity swept 0-100% (Fig 5c); 50% and 99% called out (§5.1.2, p. 8-9).
  - Slack swept 24 hours to one year (24H, 7D, 24D, 30D, 1Y, 10x per Table 1; Fig 10d) (§3.1.2 item 4, p. 6; Table 1 p. 6; §5.2.6, p. 11).
  - Job length swept 0.01, 1, 6, 12, 24, 48, 96, 168 hours (Table 1 p. 6; Figs 7-10).
  - Prediction error swept 0-100% (Fig 11b) (§6.2, p. 16).
  - Migratable workload fraction swept 20-100% (Fig 11a); ~30% of VMs interactive/non-migratable (§6.1, p. 15-16).
  - Added renewables swept 0-100% (Fig 11c-d) (§6.3, p. 16).
- Justification/source: slack range "based on version 3 of Google's Borg cluster trace [7, 47]" and practical waiting times [3, 40] (§3.1.2 items 1,4, p. 6); low daily variation defined as coefficient of variation < 0.1 (footnote 1, p. 2); "greener" insignificant-change band +-25 g.CO2e/kWh (§4.2, p. 7).
- Vary/sweep + results: Yes, extensively swept as listed above with reported carbon reductions (§5, §6, Figs 5-11).

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]

- Distribution of outcomes relative to a limit (power-system sense): NOT FOUND. No histograms of margins to a security/thermal/voltage limit.
- Carbon-intensity distribution across regions (analogue): 46% of regions have above-average CI (>400 g.CO2e/kWh) due to reliance on brown sources; 54% below average (<400 g.CO2e/kWh); 40x difference in average CI between highest and lowest regions; majority of regions below-average CV (§4.1, p. 6-7; Fig 3a). Global average CV 0.12; global average intensity 368.39 g.CO2eq/kWh (Fig 3a).
- Change over time (2020-2022): ~23% of regions lowered CI; ~20% increased CI; ~57% insignificant change (within +-25 g.CO2e/kWh) (§4.2, p. 7; Fig 3b).
- Which regions most critical: highest-CI regions in "high-high" quadrant see highest absolute reductions; Asia highest avg CI ~540 g.CO2eq/kWh; Europe greenest ~280 g.CO2eq/kWh; Sweden lowest ~16 g.CO2eq/kWh; Oceania higher renewable share/higher reductions (§4.1, p. 6-7; §5.1.1, p. 8). Destination regions jobs migrate to shown in Fig 12 (SE, CA-ON, BE greenest destinations) (§6.4, p. 16).
- Periodicity: 35 of 40 datacenter regions (87%) show 24-hour periodicity score >=0.5; most also show 168-hour (weekly); Hong Kong (HK) and Indonesia (ID) show no periodicity (score 0) (§4.3, p. 7; Fig 4).
- Where errors fall relative to a limit (shallow/severe): NOT FOUND (no limit-margin framing).
- Negative-gain regions: migrating to Netherlands (NL), South Korea (KR), Utah (US-UT) yields negative net carbon gains even with high temporal reductions (§6.4, p. 16). California (US-CA) and Virginia (US-VA) low spatial gains but relatively high net reductions (p. 17).

## 7. SAMPLING / DATA GENERATION

- How sampled: Historical time-series traces, not synthetic sampling. Carbon-intensity traces for 123 regions worldwide, 2020-2022, hourly granularity, collected via Electricity Maps web API [29] (§3.1.1, p. 4; §2.1, p. 3). Focus is average carbon-intensity, Scope 2 emissions (§2.1, p. 3). Latency from Google Cloud Inter-Region data [17]; workload traces from Azure [5] and Google [18] (§3.1.1 / §5.2.5, p. 4, 11).
- LHS/uniform/importance/OPF sampling: NOT FOUND. Job start times: all 8760 hourly start times over a year evaluated exhaustively (not sampled) (§3.1.2 item 2, p. 5). Prediction error injected from a "uniformly random distribution" (§6.2, p. 16).
- Oversample near a boundary: NOT FOUND.
- How many points/solves: 8760 start times per year per configuration; 123 regions; 40 regions for periodicity (Fig 4); 99 datacenter locations (§3.1.1-3.1.2, p. 4-5). Convergence/filtering/acceptance rate: NOT FOUND.

## 8. WHAT THEY CITE THAT MATTERS

- Selective prediction / reject / abstention: NOT FOUND.
- Conformal prediction: NOT FOUND.
- Security boundary proximity / loadability margin / security regions / distance: NOT FOUND.
- Contingency screening with ML: NOT FOUND.
- Deferral / abstention rate vs threshold/margin: NOT FOUND.
- Carbon-intensity forecasting (ML) [closest relevant bucket]:
  - [28] Diptyaroop Maji, Prashant Shenoy, and Ramesh K Sitaraman. 2022. CarbonCast: multi-day forecasting of grid carbon intensity. In Proceedings of the 9th ACM International Conference on Systems for Energy-Efficient Buildings, Cities, and Transportation. ACM, New York, NY, USA, 198-207. (cited §6.2, §7 for MAPE 4.80-13.93%).
  - [29] Electricity Maps. 2022. Electricity Map. https://www.electricitymap.org/map. (data source).
  - [48] WattTime. 2022. WattTime. https://www.watttime.org/. (marginal carbon-intensity service).
- Prior carbon-aware temporal shifting:
  - [49] Philipp Wiesner, Ilja Behnke, Dominik Scheinert, Kordian Gontarska, and Lauritz Thamsen. 2021. Let's Wait Awhile: How Temporal Workload Shifting Can Reduce Carbon Emissions in the Cloud. In Proceedings of the 22nd International Middleware Conference (Middleware). ACM, New York, NY, USA, 260-272.
  - [39] Ana Radovanovic, Ross Koningstein, Ian Schneider, Bokan Chen, Alexandre Duarte, Binz Roy, Diyue Xiao, Maya Haridasan, Patrick Hung, Nick Care, Saurav Talukdar, Eric Mullen, Kendal Smith, MariEllen Cottman, and Walfredo Cirne. 2023. Carbon-Aware Computing for Datacenters. IEEE Transactions on Power Systems 38, 2 (2023), 1270-1280.
- Prior carbon-aware spatial shifting / load balancing:
  - [51] Zhi Zhou, Fangming Liu, Yong Xu, Ruolan Zou, Hong Xu, John CS Lui, and Hai Jin. 2013. Carbon-aware load balancing for geo-distributed cloud services. In 2013 IEEE 21st International Symposium on Modelling, Analysis and Simulation of Computer and Telecommunication Systems. IEEE, 232-241.
  - [45] Abel Souza, Shruti Jasoria, Basundhara Chakrabarty, Alexander Bridgwater, Axel Lundberg, Filip Skogh, Ahmed Ali-Eldin, David Irwin, and Prashant Shenoy. 2023. CASPER: Carbon-Aware Scheduling and Provisioning for Distributed Web Services. In Proceedings of the 14th International Green and Sustainable Computing Conference (IGSC), Toronto, ON, Canada. IEEE, New York, NY, USA.
  - [44] Abel Souza, Noman Bashir, Jorge Murillo, Walid Hanafy, Qianlin Liang, David Irwin, and Prashant Shenoy. 2023. Ecovisor: A Virtual Energy System for Carbon-Efficient Applications. In ASPLOS. ACM, New York, NY, USA, 252-265.
- Slack / waiting-time justification: [3] Pradeep Ambati, Noman Bashir, David Irwin, and Prashant Shenoy. 2020. Waiting Game: Optimally Provisioning Fixed Resources for Cloud-enabled Schedulers. In SC. IEEE; [40] Gonzalo P Rodrigo et al. 2018. Towards Understanding HPC Users and Systems: A NERSC Case Study. J. Parallel and Distrib. Comput. 111 (2018), 206-221.
- Algorithmic basis (k-element minimum-sum subarray): [9] Jon Bentley. 1984. Programming Pearls: Algorithm Design Techniques. Commun. ACM 27, 9 (1984), 865-873 (§3.2.1, p. 5).

## 9. RED FLAGS (yes/no + anchor)

- PER-CASE guarantee for contingency screening? No. Not a contingency-screening paper; no per-case guarantee (whole paper; §3, p. 4).
- Screens UNDER-VOLTAGE? No. No voltage screening (NOT FOUND).
- Explains WHY screening/deferral rate has a floor/ceiling mechanistically? Partial analogue, not screening: explains mechanistically why temporal shifting benefit has a ceiling. Benefit limited by low carbon-intensity variability (CV); >70% of regions have low daily CI variation (CV<0.1); long jobs must occupy "peaks" so deferrability benefit falls with job length; temporal savings sub-linear in slack (365x slack -> 3.1x reduction) (§1 p. 2; §5.2.1 p. 10; §5.2.6 p. 11-12). Deferral RATE floor/ceiling as a screening metric: NOT FOUND.
- Relates abstention/deferral rate to DENSITY/MASS near a threshold? No / NOT FOUND (no threshold-density framing). Closest: benefit tied to carbon-intensity variability (CV) and presence of low-carbon "valleys", not to mass near a decision threshold (§5.2, p. 10-11).
- Better than 3.29x at 4.72% missed, or 1.6x at <1% missed? NOT FOUND (no missed-rate / speedup tradeoff exists in this paper; these are not the paper's metrics).

## 10. UNCERTAIN

- Some numeric values in Figures 5-12 are read from plotted markers/axes in the rendered PDF images (e.g., Fig 5c idle-capacity points, Fig 6a latency curve, Fig 10d slack points); text-quoted numbers were preferred where available. Exact per-marker values not stated in text are approximate.
- The exact CI values "~540 g.CO2eq/kWh" (Asia) and "~280 g.CO2eq/kWh" (Europe) are the paper's own approximations ("~") (§5.1.1, p. 8).
- Whether the 46%/54% split (Fig 3a, §4.1) uses the 400 g.CO2e/kWh line exactly vs the 368.39 global-average line: text uses "> 400" and "< 400" for the split but labels it "above/below average"; slight inconsistency in the paper (§4.1, p. 6-7).
- No arXiv/preprint version located in the rendered pages; absence recorded as NOT FOUND rather than confirmed nonexistent.
