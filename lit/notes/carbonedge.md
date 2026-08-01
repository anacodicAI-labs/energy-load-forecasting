# CarbonEdge

## 1. CITATION (verbatim)
- Authors (in order): Li Wu, Walid A. Hanafy, Abel Souza, Khai Nguyen, Jan Harkes, David Irwin, Mahadev Satyanarayanan, Prashant Shenoy (p. 1)
- Affiliations: Li Wu, Walid A. Hanafy, Khai Nguyen, David Irwin, Prashant Shenoy - University of Massachusetts Amherst, USA; Abel Souza - University of California, Santa Cruz, USA; Jan Harkes, Mahadev Satyanarayanan - Carnegie Mellon University, USA (p. 1)
- Title: "CarbonEdge: Leveraging Mesoscale Spatial Carbon-Intensity Variations for Low Carbon Edge Computing" (p. 1)
- Venue: "The 34th International Symposium on High-Performance Parallel and Distributed Computing (HPDC '25), July 20-23, 2025, Notre Dame, IN, USA. ACM, New York, NY, USA, 13 pages." (p. 1, ACM Reference Format)
- Year: 2025 (p. 1)
- DOI: https://doi.org/10.1145/3731545.3731576 (p. 1)
- ACM ISBN: 979-8-4007-1869-4/2025/07 (p. 1)
- License: Creative Commons Attribution 4.0 International License (p. 1)
- arXiv ID: 2502.14076v2 (arXiv header, left margin p. 1)
- arXiv category/date: [cs.DC] 23 Nov 2025 (arXiv header, left margin p. 1)
- VERSION: Both. Published in HPDC '25 proceedings (ACM Reference Format, p. 1) AND arXiv preprint v2 dated 23 Nov 2025 (arXiv header, p. 1). arXiv v2 carries the published ACM reference block.

## 2. PROBLEM
- Quantity optimized: total carbon footprint `f` of edge workload placement (continuous, g-CO2eq); minimized as an optimization objective (§4.2, Eq. 6-7, p. 6)
- Decision made with it: placement of edge applications onto edge servers (binary decision var `x_ij`) and server power state / power-on decisions (binary `y_j`) (§4.2, Table 2, p. 6)
- Test systems / regions: Real edge testbed = 11 servers emulating a mesoscale network across 5 Florida cities (Tallahassee, Jacksonville, Miami, Orlando, Tampa) (§6.1.2, p. 8); mesoscale deployments in Florida and Central Europe (§6.2, p. 9); CDN-scale simulation over 496 Akamai edge data centers in US and Europe (§3.2 p. 4; §6.3, p. 9); measurement study of 148 carbon zones worldwide, 54 US + 45 Europe (§3.1, p. 3; §6.1.1, p. 8). Four mesoscale regions analyzed: Florida, West US, Italy, Central EU (§3.1, Figure 2, p. 4)
- Contingency order (N-1/N-2/N-k): NOT FOUND
- Active constraints: latency constraint (`L_ij <= t_i`, Eq. 2), multi-dimensional resource/capacity constraint (Eq. 1), placement constraint (each app to exactly one server, Eq. 3), power-state consistency (Eq. 4), active-server requirement (Eq. 5) (§4.2, p. 6). Voltage/thermal/stability/feasibility power-system constraints: NOT FOUND

## 3. GUARANTEE
- PER-CASE or POPULATION: NOT FOUND (no formal statistical/coverage guarantee; latency is enforced as a hard constraint per placement `x_ij * L_ij <= t_i`, §4.2 Eq. 2, p. 6)
- DETERMINISTIC or STATISTICAL: Deterministic optimization constraint satisfaction (Google OR-Tools solves Eq. 7); no probabilistic 1-alpha guarantee (§4.3 p. 6, §5.1 p. 7)
- Assumptions: Paper assumes availability of real-time and forecast carbon intensity data from carbon information services (§2.2, p. 3; §2.3, p. 3). Carbon intensity forecast `l_j` is the average of forecast carbon intensity values of server j (§4.2, p. 6). Exchangeability/i.i.d./convexity/bounded-model/known-distribution assumptions: NOT FOUND
- What EXACTLY is bounded: Latency per application: "The latency from the application's source to the hosting server L_ij must remain below this limit" `x_ij * L_ij <= t_i, forall i,j` (§4.2, Eq. 2, p. 6). No theorem/proposition; formulation is an optimization problem, not a bounded-guarantee theorem
- Relative to what: latency constraint relative to per-application limit `t_i`; carbon minimized relative to forecast carbon intensity `l_j` (approximation - uses forecast/average carbon intensity) (§4.2, p. 6)
- COST (conservatism/FP/coverage loss/restricted architecture): Carbon savings come at cost of increased latency (round-trip latency increase <5.5 ms testbed / up to 14.3 ms at 1000 km sim) (§1 p. 2; §3.1 p. 4); carbon-aware placement increases energy consumption vs energy-aware (12x and 5.5x more energy, §6.3.5, p. 11); some edge DCs get no load shifted if too far from green zones (e.g. Salt Lake City, §6.3.1, p. 9)

## 4. HEADLINE NUMBERS
- Speedup: NOT FOUND (no ML-surrogate speedup; this is a placement/optimization system, not a screening accelerator). System runtime: incremental placement of 50 newly arriving apps across 400 servers completes in 3 seconds (§4.3 p. 6-7, Fig 17); ~3.3 ms to determine placement + 1.01 s to initiate deployment when a workload arrives (§6.5, p. 11)
- Charges for data gen: NOT FOUND (uses historical 2023 traces; no data-generation cost reported)
- Charges for training: NOT FOUND (no ML model trained in the method; ML workloads are the served applications, not the placement method)
- Charges for calibration: NOT FOUND (no calibration step)
- Charges for verification: NOT FOUND
- Baseline(s): Latency-aware (nearest DC), Energy-aware (energy-efficient DC), Intensity-aware (greenest DC) (§6.1.3, p. 8). Headline carbon-savings % reported relative to Latency-aware baseline (§6.1.4, p. 8)
- Error rates: NOT FOUND (no false-positive/miss-rate metric; no screening classification)
- Accuracy/objective - carbon reduction:
  - Emissions reduced by up to 78.7% in mesoscale regional edge deployment (central Europe) (Abstract p. 1; §1 p. 2)
  - CDN-scale potential savings: 49.5% (US) and 67.8% (Europe) (Abstract p. 1; §6.3.1 p. 9)
  - Mesoscale testbed: CarbonEdge lowers carbon emissions by 39.4% in Florida and 78.7% in Central EU (§6.2, p. 9)
  - Central EU total emissions reduced up to 2.6x (CPU app) and 10.3x (ResNet50) vs Florida (§6.2, p. 9)
  - GPU-based application emits 54.7% less carbon than CPU-based (§6.2, p. 9)
  - Latency limit 10 ms yields 28% (US) and 44.8% (EU) carbon savings; raising to 20 ms adds 23% and 23.4% (§6.3.2, p. 9-10)
  - At 200g-CO2eq, CarbonEdge increases application execution by 40% (US) and 33.9% (EU) vs Latency-aware (§6.3.1, p. 9)
  - Heterogeneous resources: CarbonEdge reduces emissions by 98%, 79%, 63% vs Latency-aware, Intensity-aware, Energy-aware baselines respectively (§6.3.5, p. 10-11); 53% (Orion Nano) and 62% (GTX 1080) carbon reductions (§6.3.5, p. 10)
- Accuracy/objective - latency:
  - One-way latency increase <5.5 ms (mesoscale) (Abstract p. 1; §1 p. 2); response time <10.1 ms testbed, avg increase 6.61 ms (§6.2, p. 9); 6.6 ms Florida / 10.5 ms Central EU (Figure 10b, §6.2 p. 9)
  - CDN year-long: round-trip latency increase <11 ms while saving 49.5%/67.8% (§6.3.1, p. 9)
  - Median latency increase 5.3 ms (D=200 km) to 14.3 ms (D=1000 km) (§3.1, p. 5, Figure 5d)
  - US testbed one-way latency: 0.93-184.67 ms, avg 43.17 ms; Europe 1.12-156.74 ms, avg 36.94 ms (§6.1.1, p. 8)
- Reproducibility: seeds NOT FOUND; number of runs NOT FOUND; error bars shown as boxplots/whiskers in Figures 3, 5d, 7, 11a/b, 12, 14 (§3.1, §6.3) but no explicit statistical replication count stated. Single run vs multi-run: NOT FOUND

## 5. THRESHOLDS AND LIMITS
- Latency SLA: default round-trip network latency constraint 20 ms (~500km) unless otherwise stated (§6.1.1, p. 8). Justification: "~500km" geographic proxy (§6.1.1, p. 8). Swept: yes - latency limit varied 5-30 ms, results in Figure 12 (§6.3.2, p. 9-10); year-long CDN evaluated at 20 ms limit (§6.3.1, p. 9)
- Threshold radius D swept: D = 200 km, 500 km, 1000 km for spatial carbon-difference CDF analysis (§3.1, p. 4-5, Figure 5). Justification: radius over which workload can be shifted (§3.2 p. 4). Results: at 200 km 32% of edge DCs have a neighbor with >20% carbon difference, 12% >40%; at 500 km 57% >20%, 27% >40%; at 1000 km 78% >20%, 45% >40% (§3.1, p. 5)
- Latency sweep results: latency limit 10 ms -> 28%/44.8% savings; increasing US 5->10 ms; EU 5->10 ms adds 43.8%, 10->25 ms adds only 4% more (diminishing returns); 10 ms increase yields 74.7% savings at cost of 17.2 ms round-trip increase (§6.3.2, p. 10)
- Carbon-energy weighting factor alpha: swept 0.0-1.0; alpha=0 = vanilla CarbonEdge, alpha=1 = Energy-aware; alpha=0.1 retains 97.5% of carbon savings while cutting energy 67% (low util); alpha=0.5 retains 83.7% carbon savings while +15% energy (high util) (§6.4 Eq. 8 p. 11; §6.4 p. 11)

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]
- Distribution of outcomes vs a limit: CDF of pairwise carbon-intensity differences across radii (Figure 5a-c): D=200 km "Saving > 40% Value = 0.12", "Saving < 20% Value = 0.68"; D=500 km "Saving > 40% Value = 0.27", "Saving < 20% Value = 0.43"; D=1000 km "Saving > 40% Value = 0.45", "Saving < 20% Value = 0.22" (§3.1, Figure 5, p. 5)
- Spatial variation stats (inter-zone max/min ratio within region): 2.5x Florida, 7.9x West US, 2.2x Italy, 19.5x Central Europe (single-hour snapshot, §3.1, Figure 2, p. 4); yearly mean: 2.7x West US, 10.8x Central EU (§3.1, Figure 3, p. 4)
- Region extents: Florida 807km x 712km, West US 963km x 890km, Italy 1349km x 1335km, Central EU 1238km x 1335km (§3.1, Figure 2, p. 4)
- Temporal/proximity margins: Flagstaff AZ daily difference ~300 g-CO2eq/kWh (Figure 4b); Kingman AZ ~200 g-CO2eq/kWh change March-November (§3.1, p. 4)
- Which regions most critical / highest carbon variation: Central Europe highest inter-zone variation (19.5x snapshot, 10.8x yearly) (§3.1, Figure 2-3, p. 4); Europe sees higher carbon savings than US because European DCs reside in greener zones and carbon-intensity variations are larger (§6.3.1, p. 9)
- Seasonal distributional detail: US carbon savings minimal seasonal change, max difference 3.3% (July vs April); Europe varies 9.9% (February vs June) (§6.3.3, p. 10); Zagreb HR 102 g-CO2eq/kWh April-May difference vs Oslo NO 2.4 g-CO2eq/kWh (§6.3.3, p. 10); apps to Paris vary 1.3x (Jul vs Nov), Oslo 3x (Dec vs Nov) (§6.3.3, p. 10)
- Where errors fall relative to a decision (shallow/severe): NOT FOUND (no screening error concept)

## 7. SAMPLING / DATA GENERATION
- How sampled: historical real-world traces, not synthetic sampling. Carbon intensity = Electricity Maps hourly traces for 2023, 148 carbon zones (§6.1.1, p. 8). Latency = WonderNetwork round-trip ping traces, 246 major cities worldwide (§6.1.1 p. 8; §3.1 p. 3). Edge DC locations = Akamai CDN traces (§6.1.1, p. 8)
- Spatial grid: carbon zones defined by grid operators; area varies from a city to a small country; can be as small as 123.73 km^2 (Tallahassee, FL) (§6.1.1, p. 8; §3.1, p. 3)
- Oversample near a boundary: NOT FOUND (no boundary oversampling; analysis uses threshold radius D to find max-carbon-difference neighbor within radius, §3.2 p. 4)
- How many points/solves: measurement over 148 carbon zones (§3.1 p. 3); CDN sim over 496 Akamai edge DCs US+Europe (§3.2 p. 4) / "496 Akamai edge data centers" (§3.2, p. 4); mesoscale testbed 11 servers / 5 DCs (§6.1.2 p. 8); scalability tested to 400 servers and 140 applications (§4.3 p. 6-7; Figure 17, p. 12); incremental batch of 50 apps across 400 servers (§4.3, p. 7)
- Convergence/filtering/acceptance rate: Algorithm 1 filters feasible servers via FilterFeasibleServers on latency limits, retaining feasible candidate set S' (§4.3, Algorithm 1 lines 7-8, p. 6); no acceptance-rate statistic reported
- Workload generator: Locust + Linux traffic control (tc) to emulate network latency (§6.1.1, p. 8); deployment batched every ~5 minutes (§4.3/§5.1, p. 7)

## 8. WHAT THEY CITE THAT MATTERS
- Selective prediction / reject / abstention: NOT FOUND
- Conformal prediction: NOT FOUND
- Deferral / abstention rate vs threshold/margin: NOT FOUND
- Security boundary proximity / loadability margin: NOT FOUND
- Contingency screening with ML: NOT FOUND
- Carbon intensity forecasting / estimation:
  - [26] Electricity Maps. 2024. Electricity Maps. https://www.electricitymap.org/map. (References, p. 12)
  - [1] 2024. WattTime. https://www.watttime.org/. (References, p. 12)
- Spatial workload shifting / carbon-aware placement (nearest-neighbor to problem, no security relevance):
  - [9] Walid A. Hanafy, Qianlin Liang, Noman Bashir, David Irwin, and Prashant Shenoy. 2023. CarbonScaler: Leveraging Cloud Workload Elasticity for Optimizing Carbon-Efficiency. Proceedings of the ACM on Measurement and Analysis of Computing Systems 7, 3, Article 57 (December 2023), 28 pages. https://doi.org/10.1145/3626788 (References, p. 12) [NOTE: text ref numbering: CarbonScaler is [16] in the reference list]
  - [13] Viktor Urban Gsteiger, Pin Hong (Daniel) Long, Yiran (Jerry) Sun, Parshan Javanrood, and Mohammad Shahrad. 2024. Caribou: Fine-Grained Geospatial Shifting of Serverless Applications for Sustainability. In Proceedings of the ACM SIGOPS 30th Symposium on Operating Systems Principles (Austin, TX, USA) (SOSP '24). 403-420. https://doi.org/10.1145/3694715.3695954 (References, p. 12)
  - [27] Jorge Murillo, Walid A. Hanafy, David Irwin, Ramesh Sitaraman, and Prashant Shenoy. 2024. CDN-Shifter: Leveraging Spatial Workload Shifting to Decarbonize Content Delivery Networks. In Proceedings of the 2024 ACM Symposium on Cloud Computing (Redmond, WA, USA) (SoCC '24). (References, p. 12)
  - [38] Thanathorn Sukprasert, Abel Souza, Noman Bashir, David Irwin, and Prashant Shenoy. 2024. On the Limitations of Carbon-Aware Temporal and Spatial Workload Shifting in the Cloud. In Proceedings of the Nineteenth European Conference on Computer Systems (EuroSys '24). 924-941. https://doi.org/10.1145/3627703.3650079 (References, p. 12)
  - [21] Baolin Li, Siddharth Samsi, Vijay Gadepally, and Devesh Tiwari. 2023. Clover: Toward Sustainable AI with Carbon-Aware Machine Learning Inference Service. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (Denver, CO, USA) (SC '23). Article 20, 15 pages. https://doi.org/10.1145/3581784.3607034 (References, p. 12)
  - [8] Jesse Dodge, Taylor Prewitt, Remi Tachet des Combes, Erika Odmark, Roy Schwartz, Emma Strubell, Alexandra Sasha Luccioni, Noah A. Smith, Nicole DeCario, and Will Buchanan. 2022. Measuring the Carbon Intensity of AI in Cloud Instances. In 2022 ACM Conference on Fairness, Accountability, and Transparency (FAccT '22). 1877-1894. (References, p. 12)
  - [2] Bilge Acun, Benjamin Lee, Fiodar Kazhamiaka, Kiwan Maeng, Udit Gupta, Manoj Chakkaravarthy, David Brooks, and Carole-Jean Wu. 2023. Carbon Explorer: A Holistic Framework for Designing Carbon Aware Datacenters. In ASPLOS. 118-132. (References, p. 12)

## 9. RED FLAGS (yes/no + anchor)
- PER-CASE guarantee for contingency screening: No - not a contingency-screening paper; latency handled as hard optimization constraint, no per-case statistical guarantee (§4.2, Eq. 2, p. 6)
- Screens UNDER-VOLTAGE: No - NOT FOUND (edge computing placement paper, no power-system voltage screening)
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically: No deferral rate exists. Does mechanistically explain diminishing-returns ceiling on carbon savings vs latency limit: savings from workload shifting to greener regions within latency limit saturate (§6.3.2, p. 10) and demand/capacity concentration in high-carbon regions floors savings (e.g. FL has no nearby green regions; capacity change reduces US savings by 6%) (§6.3.4, p. 10)
- Relates abstention/deferral rate to DENSITY/MASS near a threshold: No abstention/deferral rate. Closest analog: relates fraction of edge DCs with significant carbon savings to distribution (CDF mass) of pairwise carbon differences vs radius D - 32%/57%/78% of DCs exceed 20% carbon difference at D=200/500/1000 km (§3.1, Figure 5, p. 5). This is spatial-opportunity mass, not decision-threshold density
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed: NOT FOUND - paper reports no speedup-vs-miss-rate tradeoff (no missed-case/false-negative metric exists). Carbon-vs-latency tradeoffs reported instead (e.g. 74.7% carbon savings for 17.2 ms latency increase, §6.3.2 p. 10); no comparable x-speedup/%-missed numbers

## 10. UNCERTAIN
- Reference numbering discrepancy: in-text citations and the printed reference list use different numbers for the same works (e.g. CarbonScaler cited as [9] in §2/§8 text but printed as [16] in the reference list; Sukprasert 2024 cited as [38] and matches list [38]). Transcribed above from the printed reference list (p. 12) where possible; the in-text bracket numbers on p. 2-11 do not consistently map to the p. 12 list.
- Exact count of "496 Akamai edge data centers": §3.2 (p. 4) states 496; §6 uses "large network of edge locations" - consistent but the CDN sim node count vs 148 measurement zones vs 246 latency cities are three different trace scopes; confirm which applies to a given figure before quoting.
- Number of independent runs / seeds behind boxplot whiskers (Figures 3, 5d, 7, 11, 12, 14, 15) not stated in text; whiskers present but replication protocol unreadable/unspecified.
- Figure 8/9/10 numeric axis values (per-city response times, per-app emissions) are readable only as plotted curves/bars, not transcribable to exact figures beyond those the text calls out.
