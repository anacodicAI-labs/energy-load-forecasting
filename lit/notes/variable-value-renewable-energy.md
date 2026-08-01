# Notes: Location, Location, Location: The Variable Value of Renewable Energy and Demand-Side Efficiency Resources

## 1. CITATION (verbatim)
- Authors in paper order: Duncan S. Callaway, Meredith Fowlie, Gavin McCormick (title block, p. 39)
- Exact title: "Location, Location, Location: The Variable Value of Renewable Energy and Demand-Side Efficiency Resources" (p. 39)
- Venue: Journal of the Association of Environmental and Resource Economists (JAERE), volume 5, number 1, pp. 39-75 (p. 39; page footer runs 39-75)
- Year: 2018. Copyright "2018 by the Association of Environmental and Resource Economists" (p. 39)
- DOI: http://dx.doi.org/10.1086/694179 (p. 39)
- ISSN: 2333-5955/2018/0501-0002$10.00 (p. 39)
- Received September 22, 2015; Accepted June 20, 2017; Published online November 6, 2017 (p. 39)
- arXiv ID: NOT FOUND
- VERSION: Published (peer-reviewed journal article; received/accepted/published-online dates and JAERE volume/issue present). Not a preprint. (p. 39)
- JEL Codes: Q28, Q40, Q42 (p. 39)
- Keywords: Pollution externalities, Renewable energy policy (p. 39)
- Author affiliations: Callaway - Energy and Resources Group, 310 Barrows Hall, Berkeley, CA 94720 (dcal@berkeley.edu); Fowlie (corresponding author) - Dept. of Agricultural and Resource Economics, University of California, Berkeley, CA 94720 (fowlie@berkeley.edu); McCormick - Dept. of Agricultural and Resource Economics, University of California, Berkeley, CA 94720 (p. 39)

## 2. PROBLEM
- Quantity predicted/estimated: Continuous monetary and physical quantities. Marginal operating emissions rate (MOER, lb CO2/MWh), marginal emissions displacement rate (MEDR, lb/MWh), marginal economic value (MEV, $/MWh), and marginal abatement cost (MAC, $/ton CO2), all estimated per region and per technology. (Abstract p. 39; §1.1-1.4 pp. 43-48)
- Decision made with it: Informing design of policy incentives (subsidies, RPS, production tax credits) for renewable energy (RE) and energy efficiency (EE) investments; whether/how to regionally and technologically differentiate production-based incentives. (§1 p. 43; §4.2 p. 61; §7 pp. 69-72)
- Test systems: Six major independent system operators (ISOs) in the US: CAISO (California ISO), ERCOT, ISO New England (ISONE), MISO (Midcontinent ISO), NYISO (New York ISO), PJM (Pennsylvania, New Jersey, Maryland). (footnote 17, p. 49; Table 1 p. 53)
- Bus/branch counts: NOT FOUND (regions are ISO territories, not modeled as bus/branch networks)
- Contingency order (N-1/N-2/N-k): NOT FOUND (not a contingency-screening paper)
- Active constraints (voltage/thermal/stability/feasibility): NOT FOUND. Paper mentions transmission and minimum generation constraints preventing least-cost dispatch as exceptions (footnote 12, p. 45) but does not model power-system security constraints.

## 3. GUARANTEE
- PER-CASE or POPULATION: POPULATION. Estimates are averages/expected values over hours in a study period (2010-12), with statistical inference via block bootstrap. (§2 p. 48; eqs. 2-4 p. 45; eq. 9 p. 59)
- DETERMINISTIC or STATISTICAL: STATISTICAL. Confidence intervals estimated by block bootstrap; "confidence limits ... well approximated by the 2.5th and 97.5th percentiles of the sampling distribution" (footnote 16, p. 48). 95% confidence intervals reported (Fig. 1 p. 44; Table 2 p. 58).
- Assumptions: (a) incremental changes in RE/EE do not dramatically impact generation profiles / are marginal (§2.1 p. 55; limitations §"contributions notwithstanding" p. 43); (b) only fossil generators respond at the margin; nuclear inframarginal, hydro temporal pattern unchanged (§2.1 pp. 49-50); (c) block bootstrap resampling of daily blocks with replacement within season, preserving weekday/weekend ratio, treating daily blocks as the dependency unit because dispatch is day-ahead optimized (§2 p. 48); (d) constant marginal (social cost of carbon) damage value assumed valid because scale of CO2 reductions is small relative to global emissions (footnote 14, p. 47). No exchangeability/i.i.d./convexity theorem stated.
- What EXACTLY is bounded: No formal theorem or proposition. Bootstrap confidence intervals bound the sampling uncertainty of the estimated MOER, MEDR, and avoided-cost point estimates. No theorem/proposition number exists in the paper. (§2 p. 48; footnote 16 p. 48)
- Relative to what: Estimates are relative to observed historical dispatch behavior of fossil generators (regression of system-wide fossil CO2 emissions on fossil generation using deviations from region-hour-cluster-season fixed effects). Not relative to an AC solution or optimization relaxation. (eq. 8 p. 55) MAC calculations are point estimates only, with the caveat that LCOE uncertainty is not captured and "may well dominate any uncertainty we are able to capture" (footnote 45, p. 67).
- COST: Method is not well suited to long-run impacts or large, non-incremental RE/EE increases; estimates condition on power system structure, energy prices, policy environment, and technology characteristics of the study period. (§"contributions notwithstanding" p. 43; §8 caveats p. 73)

## 4. HEADLINE NUMBERS
- Speedup: NOT FOUND (paper reports no computational speedup; not a screening/surrogate-acceleration paper)
- Speedup charges for (data gen / training / calibration / verification solves): NOT FOUND
- Baseline: For emissions comparison, baselines are prior literature estimates - Graff Zivin et al. (2014) and Siler-Evans et al. (2012) for ERCOT and MISO (Appendix A.3, §3.2 p. 58); Novan (2015) for ERCOT MEDR: Novan estimates MEDR ~1,260 lbs/MWh for 0-3,000 MW incremental capacity vs. this paper's ~1,400 lbs/MWh (§4.1 p. 61). No FN/FP/screening baseline.
- Error rates (FN/FP/missed/recall/precision/coverage): NOT FOUND (no classification task)
- Accuracy metrics (MAE/RMSE/R^2/MAPE):
  - R^2-type decomposition: 83% of variation in simulated MEDRs explained by variation in regional average emissions intensity; 97% of variation in simulated MEDRs explained by variation in average MOER; regional average MOERs capture 17% more of the variation in MEDRs than regional average emissions intensities. (§4.2 p. 61; R^2 formula footnote 38 p. 61, N = 6 regions x 3 years x 4 technologies = 72)
  - No MAE/RMSE/MAPE reported.
- Reproducibility: Block bootstrap with 1,000 days selected with replacement per region-season (§3 p. 56; §2 p. 48). Wind Fig. 4 summarizes 20,000 bootstrap repetitions (20 sites x 1,000 repetitions) per region; only one time series used for other technologies (footnote 37, p. 59). 95% CIs reported. No random-seed values stated. Not a single run for inferential stats.

## 5. THRESHOLDS AND LIMITS
- Numeric limits used:
  - Social cost of carbon (tau): $38/ton CO2 (US Interagency Working Group on Social Cost of Carbon 2014), in 2011 dollars, ~equal to 3% discount rate value. (§ intro p. 41; §5 eq. 11 p. 63; footnote 39 p. 63)
  - Capacity credit computed by averaging hourly capacity factor in top 30% of demand hours per region (Milligan and Parsons 1999 rule of thumb). (§2.2.7 p. 54; §5.2 p. 65)
  - Real discount rate 3% for LCOE (footnote 46, p. 68; §2.2.6 p. 54)
  - Solar/EE efficiency financial assumptions: PV inverter replaced every 10 years at $0.14/W declining 2% annually, project life 30 years, PV module output degrades 0.5%/year (§2.2.6 pp. 53-54); residential/lighting capacity value multiplied by 1.06 for transmission-loss disparity (§2.2.7 p. 54)
  - RGGI reserve/floor permit price ~$1.86/ton (or ~$2/ton) CO2 (§5 p. 63; §7.2 p. 72)
- Justification + source each: SCC from US Interagency Working Group 2014 (footnote 39); 30%-demand-hours capacity credit from Milligan and Parsons 1999 (§2.2.7); LCOE parameters from Baker et al. 2013, Chung et al. 2015, Bolinger and Seel 2016 (§2.2.6 pp. 53-54)
- Vary/sweep the limit? Results:
  - Technology costs computed for both 2012 and 2015 LCOEs (Table 1 p. 53; Fig. 7 p. 68). Solar PV MAC $71-$145/ton (2012), dropping to $43-$90/ton (2015); wind MAC $41-$139 (2012) and $25-$105 (2015). (§ intro p. 42; §6 pp. 67-68)
  - Discount rate: 7% would raise LCOE by ~20% and push residential lighting to positive cost in some regions (footnote 46, p. 68).
  - Lighting utilization rates cut by half (Appendix A.6): commercial lighting remains strongly cost-effective; residential lighting MAC ceases to be negative outside ISONE. (§6 p. 68)
  - Interactive spreadsheet provided online for sensitivity to alternative assumptions (footnote 6 p. 42; §6 p. 67).

## 6. DISTRIBUTIONAL DETAIL [CRITICAL]
- Distribution of outcomes relative to a limit: Not framed as proximity-to-a-security-limit. Distributional detail is of estimated rates across regions/hours/technologies:
  - Weighted average MOERs by region (lb/MWh) with 95% CI (Table 2 p. 58): California 896 (870-922); ERCOT 1,378 (1,305-1,452); ISONE 1,262 (1,179-1,346); MISO 1,870 (1,798-1,942); NYISO 1,312 (1,230-1,397); PJM 1,776 (1,706-1,849). Emissions intensities: CA 592, ERCOT 980, ISONE 605, MISO 1,669, NYISO 476, PJM 1,077. (Table 2 p. 58)
  - MOERs shown as box-and-whisker (quartiles, whiskers 1.5x IQR beyond 25th/75th percentiles) across season-region-clusters (Fig. 3 p. 57).
  - MEDRs shown as box-and-whisker by region and technology (Fig. 4 p. 60).
  - NYISO winter MOER varies diurnally from ~900 lbs/MWh daytime to ~1,800 lbs/MWh at night (footnote 23, p. 50; Fig. 1 p. 44).
- Which regions most critical / extreme: MISO highest average MOER (1,870, just below average coal plant); California lowest (896, near combined cycle gas). (§3.1 p. 57; Table 2 p. 58) MISO has lowest solar PV abatement costs driven by high MEDRs plus excellent western solar resource (§6 p. 69). NYISO: regional average MOER overestimates solar PV emissions displacement by ~190 lbs/MWh (14% overestimate) and underestimates residential lighting by ~38 lbs/MWh (3% underestimate) (Table 3 p. 62; §4.2 p. 62).
- Where errors fall relative to a limit (shallow/severe): NOT FOUND (no security limit; "errors" here are regional-proxy deviations, Table 3 p. 62)
- Within-region / within-technology variation: bootstrapped differences in MEDRs across extreme wind sites is 1%-4% (Appendix A.4.1; §4.1 p. 60).

## 7. SAMPLING / DATA GENERATION
- How sampled: (a) Historical hourly EPA CO2 emissions and generation data for fossil units (2010-12) (§2.2.1 p. 51). (b) Simulated wind production from NREL Eastern Wind and Western Wind data sets, >30,000 sites, meteorological years 2004-06 shifted forward 6 years to align with 2010-12 emissions (§2.2.3 p. 52). (c) Simulated solar from NREL PVWATTS using typical meteorological year (TMY) data, fixed south-facing array, tilt = latitude; one highest-production site per region (§2.2.4 p. 52). (d) EE lighting savings from residential/commercial GSFL consumption profiles (Wei et al. 2012, DOE technical support docs) (§2.2.5 pp. 52-53).
- Bootstrap resampling: block bootstrap, daily blocks sampled with replacement within each season preserving weekday/weekend ratio (§2 p. 48; §3 p. 56).
- k-means clustering: daily observations clustered (within region and season) over 2010-12 into groups with similar load profiles and peak loads; average of ~3 clusters per region-season (Appendix A.2; §2.1 p. 55; §3.1 p. 56).
- Oversample near a boundary: NOT FOUND (no boundary/security-region oversampling). Solar site selection biased toward "highest production potential" site per region (§2.2.4 p. 52).
- How many points/solves: "more than 800 MOER point estimates" (six regions x 24 hours x 2 seasons x avg 3 clusters) (§3.1 p. 56); Wind Fig. 4 uses 20,000 bootstrap reps per region (footnote 37 p. 59); 1,000 days per bootstrap (§3 p. 56); regression uses hourly data over 3-year period (§4 p. 59).
- Convergence / filtering / acceptance rate: NOT FOUND (no OPF/convergence-solve filtering). Excludes combined heat and power / cogeneration units (§2.2.1 pp. 51-52); excludes nuclear and reservoir hydro from marginal set (§2.1 pp. 49-50).

## 8. WHAT THEY CITE THAT MATTERS
- Selective prediction / reject / abstention: NOT FOUND
- Conformal prediction (any variant): NOT FOUND
- Security boundary proximity / loadability margin / security regions / distance: NOT FOUND
- Contingency screening with ML: NOT FOUND
- Deferral / abstention rate vs threshold or margin: NOT FOUND
- Related marginal-emissions / RE-value literature cited (References pp. 74-75):
  - Siler-Evans, Kyle, Ines Lima Azevedo, and M. Granger Morgan. 2012. "Marginal emissions factors for the US electricity system." Environmental Science and Technology 46 (9): 4742-48.
  - Graff Zivin, Joshua S., Matthew J. Kotchen, and Erin T. Mansur. 2014. "Spatial and temporal heterogeneity of marginal emissions: Implications for electric cars and other electricity-shifting policies." Journal of Economic Behavior and Organization 107: 248-68.
  - Novan, Kevin. 2015. "Valuing the wind: Renewable energy policies and air pollution avoided." American Economic Journal: Economic Policy 7 (3): 291-326.
  - Cullen, Joseph. 2013. "Measuring the environmental benefits of wind-generated electricity." American Economic Journal: Economic Policy 5 (4): 107-33.
  - Kaffine, Daniel T., Brannin J. McBee, Jozef Lieskovsky, et al. 2013. "Emissions savings from wind power generation in Texas." Energy Journal 34 (1): 155-75.
  - Holland, Stephen P., Erin T. Mansur, Nicholas Z. Muller, Andrew J. Yates, et al. 2016. "Are there environmental benefits from driving electric vehicles? The importance of local factors." American Economic Review 106 (12): 3700-3729.
  - Milligan, Michael, and Brian Parsons. 1999. "A comparison and case study of capacity credit algorithms for wind power plants." Wind Engineering 23 (3): 159-66.
  - Baker, Erin, Meredith Fowlie, Derek Lemoine, and Stanley S. Reynolds. 2013. "The economics of solar electricity." Annual Review of Resource Economics 5 (1): 387-426.
  - US Interagency Working Group on Social Cost of Carbon. 2014. "Technical support document: Technical update of the social cost of carbon for regulatory impact analysis under executive order 12866." American Council for an Energy Efficient Economy, Washington, DC.
  - (Full reference list pp. 74-75.)

## 9. RED FLAGS (yes/no + anchor)
- PER-CASE guarantee for contingency screening: NO (no contingency screening; guarantees are population-level statistical CIs) (§2 p. 48)
- Screens for UNDER-VOLTAGE: NO (no voltage analysis) (paper scope §1 p. 43)
- Explains WHY a screening/deferral rate has a floor/ceiling mechanistically: NO (no screening/deferral rate exists in the paper)
- Relates abstention/deferral rate to DENSITY/MASS near a threshold: NO (not applicable; no threshold-density mechanism)
- Better tradeoff than 3.29x at 4.72% missed, or 1.6x at <1% missed: NO / NOT FOUND (no speedup-vs-missed-rate tradeoff reported; not a screening paper)

## 10. UNCERTAIN
- Exact numeric MOER values in Fig. 1, Fig. 3, Fig. 4, Fig. 5, Fig. 6, Fig. 7 are read from plotted axes/box-plots and are approximate except where transcribed from Tables 1-6. Fine per-cluster values live in the appendix (Appendix A, Tables A.2/A.3/A.6, Fig. A.8) which is described as "available online" and was not included in this 37-page main-text PDF; those detailed hour-specific and per-site tables are UNCERTAIN/not-in-file.
- SCC dollar-year: paper states $38/ton in 2011 dollars in one place (footnote 39, §5 p. 63) and $38/ton attributed to US IWG 2014 elsewhere; all dollar values otherwise reported in 2012 US dollars (§2.2 p. 51). The 2011-vs-2012 dollar basis for tau specifically is stated as 2011 dollars (footnote 39 p. 63).
- Utility scale wind (2012) CAISO entry in Table 1 printed as "$00.03" (p. 53) - transcribed verbatim; likely a typo in the source but reproduced as printed.
- Whether the paper is exactly 37 physical pages including appendix: the file is 37 pages; the References end on the page numbered 75. No separate online appendix pages appear in this PDF.
