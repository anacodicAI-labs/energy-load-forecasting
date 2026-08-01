# Measuring the Carbon Intensity of AI in Cloud Instances

## 1. CITATION (verbatim)

- Authors in order: Jesse Dodge; Taylor Prewitt; Remi Tachet Des Combes; Erika Odmark; Roy Schwartz; Emma Strubell; Alexandra Sasha Luccioni; Noah A. Smith; Nicole DeCario; Will Buchanan (p. 1)
- Affiliations: Jesse Dodge (Allen Institute for AI, USA); Taylor Prewitt (University of Washington, USA); Remi Tachet Des Combes (Microsoft Research Montreal, USA); Erika Odmark (Microsoft, USA); Roy Schwartz (Hebrew University of Jerusalem, Israel); Emma Strubell (Carnegie Mellon University, USA); Alexandra Sasha Luccioni (Hugging Face, USA); Noah A. Smith (Allen Institute for AI and University of Washington, USA); Nicole DeCario (Allen Institute for AI, USA); Will Buchanan (Microsoft, USA) (p. 1)
- Title: "Measuring the Carbon Intensity of AI in Cloud Instances" (p. 1)
- Venue: 2022 ACM Conference on Fairness, Accountability, and Transparency (FAccT '22), June 21-24, 2022, Seoul, Republic of Korea (p. 1, ACM Reference Format)
- Proceedings/pages: ACM, New York, NY, USA, 18 pages (ACM Reference Format, p. 1); PDF page footers run 1877-1894
- Year: 2022 (ACM Reference Format, p. 1)
- DOI: https://doi.org/10.1145/3531146.3533234 (p. 1)
- ACM ISBN: 978-1-4503-9352-2/22/06 (p. 1, copyright block)
- arXiv ID: NOT FOUND
- VERSION: Published (ACM conference proceedings, FAccT '22; carries ACM ISBN, DOI, copyright block "(c) 2022 Copyright held by the owner/author(s)", CC-BY 4.0 license) (p. 1)

## 2. PROBLEM

- Quantity measured: operational software carbon intensity / CO2 emissions of AI cloud workloads; continuous (gCO2eq, kWh) (Abstract, p. 1; §3.1, p. 3)
- Software Carbon Intensity (SCI) defined as a rate: emissions per functional unit R, where R = one machine learning training job (§3, Eq. 1-3, p. 3)
- Operational emissions computed as O = E * I, where E = GPU energy consumption (kWh) and I = location-based, time-specific marginal carbon intensity (gCO2eq/kWh) from WattTime (§3.1, p. 3)
- Decision made with it: which cloud region to run in; what time of day to run; whether to pause/resume the job when marginal carbon intensity crosses a threshold (Abstract, p. 1; §6, p. 6)
- Test systems / regions / models measured: 11 models across NLP and computer vision (Table 2, p. 5); 16 Azure regions (nine North America, six Europe, one Australia) (§6, p. 6); Figure 1 uses 16 regions for BERT
- Models measured (Table 2, p. 5): BERT finetune, BERT pretrain (BERT LM), 6 Billion parameter Transformer, DenseNet 121, DenseNet 169, DenseNet 201, ViT Tiny, ViT Small, ViT Base, ViT Large, ViT Huge
- Contingency order (N-1/N-2/N-k): NOT FOUND (not a power-system contingency paper)
- Active constraints (voltage/thermal/stability/feasibility): NOT FOUND

## 3. GUARANTEE

- PER-CASE or POPULATION: NOT FOUND (no formal statistical guarantee framing; measurement/reporting framework)
- DETERMINISTIC or STATISTICAL: NOT FOUND (no probabilistic 1-alpha guarantee stated)
- Assumptions: paper notes optimization results use historical data and represent "the best achievable, assuming access to an oracle predicting carbon intensity perfectly" (§6.1.2, p. 5); WattTime provides marginal emission rate estimates and forecasts for up to 24 hours (§6.1.2, p. 5)
- Assumes pausing/restarting is immediate and consumes no additional energy (§6, p. 5): "we assume pausing and restarting the job is immediate and does not consume additional energy"
- What EXACTLY is bounded (theorem/proposition): NOT FOUND (no theorems or propositions in paper)
- Relative to what (true value/surrogate): estimates are explicitly stated to be underestimates because only single-instance GPU electricity is measured, not whole datacenter (footnote 1, p. 3): "a reader should understand that our estimates of the electricity consumption and emissions are underestimates"
- Approximation acknowledged: only GPU electricity measured; CPU, RAM, storage, networking, PUE, cooling not included in the tool's core estimate (§3.2, §4, p. 3-4)
- COST (conservatism/FP rate/coverage loss/restricted architecture): NOT FOUND (no such framing)

## 4. HEADLINE NUMBERS

- Speedup: NOT FOUND (no computational speedup; this is a measurement paper, not an acceleration method)
- Emissions reduction (analogous "gain") formulas:
  - Flexible Start: start workload at the time in next N hours minimizing emissions; consider all possible start times in 5-minute increments, compute each start's emissions, pick lowest (§6, p. 6)
  - Pause and Resume: run over next (N + job duration) hours minimizing total emissions; find the 5-minute intervals with lowest marginal emissions during (N + job duration) window, select enough to cover job duration, simulate running during those intervals (§6, p. 6)
- Charges (measurements taken) for:
  - Data generation: NOT FOUND (no synthetic data generation)
  - Training: YES - energy measured for 11 training experiments (§4, Table 2, p. 4-5)
  - Calibration: NOT FOUND
  - Verification: NOT FOUND
- Baseline: unoptimized run (no time/region shifting); e.g., BERT small on 8 V100s ran ~36 hours, 37.3 kWh with no optimization (Fig. 5, p. 11; Table 2, p. 5)
- Comparison to prior work (kWh per GPU hour, CO2 grams per GPU hour, CO2 grams per kWh) against Patterson et al. [34] and [33] (§5.1, p. 6):
  - kWh per GPU hour: authors find 0.07 to 0.28; Patterson et al. [34] 0.22 to 0.47; Patterson et al. [33] 0.36 (§5.1, p. 6)
  - CO2 grams per GPU hour: most efficient region average 34, least efficient average 128; Patterson et al. [34] range 63 to 202; Patterson et al. [33] found 32 (§5.1, p. 6)
  - CO2 grams per kWh: most efficient region average 200, least efficient average 755; Patterson et al. [34] range 427 to 545 (except GShard 600B with 200); Patterson et al. [33] found 88 (§5.1, p. 6)
- Error rates: NOT FOUND (no classification error rates)
- Energy (kWh) per model (Table 2, p. 5): BERT finetune 3.1; BERT pretrain 37.3; 6B Transformer 13,812.4; DenseNet 121 0.02; DenseNet 169 0.03; DenseNet 201 0.04; ViT Tiny 1.7; ViT Small 2.2; ViT Base 4.7; ViT Large 93.3; ViT Huge 237.6
- Hours per model (Table 2, p. 5): BERT finetune 6; BERT pretrain 36; 6B Transformer 192; DenseNet 121/169/201 not given in hours row (Hours row: 6, 36, 192, then 0.3/0.3/0.4 for DenseNets appear as GPU-count-hours entries; ViT Tiny 19, Small 19, Base 21, Large 90, Huge 216)
- GPU config per model (Table 2, p. 5): BERT finetune 4xV100; BERT pretrain 8xV100; 6B Transf. 256xA100; DenseNet 121/169/201 1xP40 each; ViT Tiny/Small/Base 1xV100; ViT Large/Huge 4xV100
- 6B Transformer only trained ~13% of full run; full run estimated ~103,593 kWh (Table 2 caption, p. 5); restated as ~103.5 MWh, ~60 days full, ~2800x more than training BERT-small (§4.1, p. 5)
- Table 1 GPU power measurement (12h BERT-base pretrain on 1 TITAN X): GPU 187.1 W (74%), CPU0 22.9 W (9%), CPU1 9.3 W (4%), DRAM0 23.0 W (9%), DRAM1 9.3 W (4%), Total 251.6 W (100%) (Table 1, p. 4)
- EPA equivalents used (Fig. 2, p. 5): one phone charge 8.22e-6 metric tons; one mile driven 3.98e-4 metric tons (avg US passenger vehicle, 22.5 mpg); one gallon gasoline 8.887e-3 metric tons; one barrel crude oil 0.43 metric tons; one avg US home yearly energy 8.30 metric tons; one rail car of coal 181.29 metric tons
- Reproducibility: seeds NOT FOUND; number of runs NOT FOUND for the 11 core experiments (single training run each); optimization results averaged over 5 different start times each month = 60 data points (§6.1, p. 4); error bars NOT FOUND (Fig. 2 shows min/max/quartiles/average across regions and time of year, not run-to-run variance)

## 5. THRESHOLDS AND LIMITS

- Pause and Resume uses a carbon-intensity threshold: pause when emissions above a threshold, resume when below; threshold set such that total run time is increased by, e.g., 24 hours (§6.1.2, p. 4-5). Justification: mimics spot instances / price-threshold auto-pause on existing cloud platforms (§6, p. 4)
- N (allowed increase in job duration) swept: absolute set {6, 12, 18, 24} hours; relative set {25%, 50%, 75%, 100%} (§6, p. 5-6)
- Results of sweep reported in Tables 4-5 (main, 24h and 100%) and Tables 6-13 (appendix, all N values), and Figures 3-15 (§6.1, Appendix A/B, p. 4-5, 11-14)
- Diurnal threshold example: for BERT finetuning, starting at midnight instead of 6:00 can increase emissions by up to 8% (§5.2, p. 6)
- No physical/engineering numeric limit (e.g., voltage/thermal) - not a power-system paper (NOT FOUND)

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]

- Distribution of emissions across regions/time: Fig. 1 shows BERT LM emissions across 16 regions over 12 months; lines relatively flat within a region; large variation between least and most carbon-intensive regions (~7k grams vs ~26k grams for most efficient vs least efficient) (Fig. 1 caption, p. 6)
- Fig. 2: for each of 11 models, vertical bar shows max (top), min (bottom), average (black line), and 1st/4th quartiles (light blue) of emissions across regions and time of year (Fig. 2 caption, p. 5)
- Most carbon-intensive vs least: West US flagged as varying frequently between high and low emissions (large variance, confirmed correct with WattTime); other regions show less variance (§6, p. 5; Fig. 3 note, p. 4)
- Region choice can have "largest operational emissions reduction impact" of the levers studied (Abstract, p. 1)
- Time of day: diurnal variation significant; midnight vs 6:00 can raise emissions up to 8%; amount of variation varies by region and time of year (§5.2, p. 6)
- Table 3: BERT finetune in Central US, emissions by hour (0:00-21:00 in 3h steps) over 3 days; values range ~2,204 to 2,430 gCO2 (Table 3, p. 8)
- Where reductions concentrate by job length: short jobs (e.g., DenseNet 201, <30 min) get large Flexible Start reductions (>30% in multiple regions, up to 80% in West US); very long jobs (6B LM, 8 days) get <1.5% Flexible Start reduction at best (Fig. 3 caption, p. 4)
- Pause and Resume opposite pattern: short jobs (DenseNet) see <10% reduction; longest job (6B Transformer) sees largest decrease, up to ~25% when doubling duration (§6.1.1, Fig. 4 caption, p. 4-5)
- Where measurement errors fall (shallow/severe): NOT FOUND (no error-magnitude distribution analysis)

## 7. SAMPLING / DATA GENERATION

- How sampled: real experimental training runs on Microsoft Azure; actual GPU energy measured via nvidia-smi (GPU) and Intel RAPL (CPU/DRAM) (§4, §3.2, p. 3-4)
- Marginal carbon emissions obtained from WattTime, historical for year 2020 at 5-minute granularity for 16 Azure regions (§6, p. 6); Fig. 1 uses 2021 data
- Optimization evaluation: average emissions reductions computed over 5 different start times in each month = 60 data points per experiment (§6.1, p. 4)
- Oversampling near a boundary: NOT FOUND
- How many points/runs/models: 11 models/experiments (Table 2, p. 5); 16 regions; 5 start times per month over 12 months
- Convergence/filtering/acceptance rate: NOT FOUND
- 6B Transformer trained only ~13% of full convergence (Table 2 caption, §4.1, p. 5); ViT and others trained to completion (§4.2, p. 5)

## 8. WHAT THEY CITE THAT MATTERS

- Selective prediction / reject / abstention: NOT FOUND
- Conformal prediction: NOT FOUND
- Carbon intensity estimation / marginal emission factors:
  - [1] Lasse F. Wolff Anthony, Benjamin Kanding, and Raghavendra Selvan. 2020. Carbontracker: Tracking and Predicting the Carbon Footprint of Training Deep Learning Models. arXiv preprint arXiv:2007.03051 [cs.CY].
  - [38] Victor Schmidt, Kamal Goyal, Aditya Joshi, Boris Feld, Liam Conell, Nikolas Laskaris, Doug Blank, Jonathan Wilson, Sorelle Friedler, and Sasha Luccioni. 2021. CodeCarbon: Estimate and Track Carbon Emissions from Machine Learning Computing.
  - [23] Eric Masanet, Arman Shehabi, Nuoa Lei, Sarah Smith, and Jonathan Koomey. 2020. Recalibrating global data center energy-use estimates. Science 367, 6481 (2020), 984-986.
  - [13] Google. 2021. Helping you pick the greenest region for your Google Cloud resources. https://cloud.google.com/blog/topics/sustainability/pick-the-google-cloud-region-with-the-lowest-co2
  - [17] Kees Hertogh. 2021. Empowering cloud sustainability with the Microsoft Emissions Impact Dashboard.
- WattTime: cited as data source in text (§3.1, §6) but no numbered reference entry located; NOT FOUND as a numbered citation
- Security boundary proximity / loadability margin: NOT FOUND
- Contingency screening with ML: NOT FOUND
- Deferral/abstention rate vs threshold/margin: NOT FOUND
- Related emissions-of-ML work cited:
  - [42] Emma Strubell, Ananya Ganesh, and Andrew McCallum. 2019. Energy and policy considerations for deep learning in NLP. arXiv preprint arXiv:1906.02243 (2019).
  - [34] David Patterson, Joseph Gonzalez, Urs Holzle, Quoc Le, Chen Liang, Lluis-Miquel Munguia, Daniel Rothchild, David So, Maud Texier, and Jeff Dean. 2022. The Carbon Footprint of Machine Learning Training Will Plateau, Then Shrink. TexRxiv (2022).
  - [33] David Patterson, Joseph Gonzalez, Quoc Le, Chen Liang, Lluis-Miquel Munguia, Daniel Rothchild, David So, Maud Texier, and Jeff Dean. 2021. Carbon emissions and large neural network training. arXiv preprint arXiv:2104.10350 (2021).
  - [39] Roy Schwartz, Jesse Dodge, Noah A Smith, and Oren Etzioni. 2020. Green AI. Commun. ACM 63, 12 (2020), 54-63.
  - [41] Omar Shaikh, Jon Saad-Falcon, Austin P Wright, Nilaksh Das, Scott Freitas, Omar Asensio, and Duen Horng Chau. 2021. EnergyVis: Interactively Tracking and Exploring Energy Consumption for ML Models.
  - [15] Udit Gupta, Young Geun Kim, Sylvia Lee, Jordan Tse, Hsien-Hsin S Lee, Gu-Yeon Wei, David Brooks, and Carole-Jean Wu. 2021. Chasing Carbon: The Elusive Environmental Footprint of Computing. In 2021 IEEE International Symposium on High-Performance Computer Architecture (HPCA). IEEE, 854-867.
  - [22] Young Geun Kim and Carole-Jean Wu. 2021. AutoFL: Enabling Heterogeneity-Aware Energy Efficient Federated Learning. In MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture, 183-198.

## 9. RED FLAGS (yes/no + anchor)

- PER-CASE guarantee for contingency screening: NO (no contingency screening in paper) (whole paper)
- Screens UNDER-VOLTAGE: NO (not a power-system paper) (NOT FOUND)
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically: PARTIAL/analogous - explains why emissions-reduction gains have a floor/ceiling by job length: short jobs benefit from Flexible Start because they can be run when emissions are lowest within a day; long jobs cannot because they average over multiple days (§6.1.1, p. 4; Fig. 3 caption, p. 4). Pause and Resume benefits long jobs because they span more high/low emission periods (§6.1.1, p. 4). Not a deferral-rate mechanism per se.
- Relates abstention/deferral rate to DENSITY/MASS near a threshold: NO - number of pauses per hour (P&R) reported (Tables 4-13) and interpreted as "the number of times the carbon intensity crosses above the threshold minimizing total emissions being small" (§6.1.2, p. 5), but not related to probability density/mass near a threshold (NOT FOUND as density argument)
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed: NOT FOUND (no such speedup/miss-rate tradeoff; paper reports emissions-reduction percentages, not accuracy-miss tradeoffs). Largest reductions: Flexible Start up to ~80% (West US, short DenseNet, Fig. 3); Pause and Resume up to ~25% (6B Transformer, doubled duration, Fig. 4). No accuracy cost is traded (jobs run to same completion).

## 10. UNCERTAIN

- Table 2 "Hours" row: entries for DenseNets appear as 0.3/0.3/0.4 which are inconsistent with the §4.2 text ("20 to 25 minutes"); the row may encode GPU-count times hours or a different unit for the DenseNet columns. Exact interpretation of that row's DenseNet cells is ambiguous from the extracted table. (Table 2, p. 5)
- Figures 1-15 are chart images; numeric bar values are read approximately from axes, not exact tabulated numbers, except where the paper states them in captions or Tables 3-13.
- WattTime reference number: cited in prose as a data provider but no matching numbered entry was located in References; whether it has a formal citation is uncertain.
- Fig. 1 caption states 2021 x-axis while §6 states WattTime historical data for year 2020; both appear in the paper for different figures; not a contradiction but the exact year per figure should be checked against each caption.
