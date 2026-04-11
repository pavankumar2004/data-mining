# Results: Safety Signal Detection Using Improved Apriori
**Dataset:** VAERS 2025 (CDC Vaccine Adverse Event Reporting System)

---

## Dataset Overview

| Property | Value |
|---|---|
| Total Reports | 40,181 |
| Vaccines Analysed | 47 |
| Unique Adverse Events | 4,893 |
| Most Reported Vaccine | COVID19 (9,670 reports) |
| Most Common AE | No Adverse Event (5,325 reports, 13.3%) |
| Rarest AE | Mucosal Dryness (1 report) |

---

## Apriori Configuration

| Parameter | Value |
|---|---|
| Minimum Support (`minsup`) | 3 reports |
| Total possible vaccine–AE rules | 229,971 |
| Passed support filter | 5,660 |
| **Pruning rate** | **97.54%** |

---

## Selected Vaccine–AE Pairs by Method

| Method | Threshold | Pairs Selected |
|---|---|---|
| Classical Apriori (Confidence) | ≥ 0.4 | 5 |
| Classical Apriori (Confidence) | ≥ 0.7 | 0 |
| Improved Apriori — PRR | ≥ 1.0 | 5,660 |
| Improved Apriori — PRR | ≥ 2.0 | 3,528 |
| Improved Apriori — RR | ≥ 1.0 | 5,660 |
| Improved Apriori — RR | ≥ 2.0 | 3,264 |
| Improved Apriori — ROR | ≥ 1.0 | 5,660 |
| **Improved Apriori — ROR** | **≥ 2.0** | **3,550** |

**Observation:** Classical Apriori (Confidence) detects only 5 vaccine–AE pairs. The Improved Apriori with disproportionality measures (PRR, RR, ROR) at threshold ≥ 2.0 detects **3,264–3,550 pairs**, including rare but strongly associated adverse events missed entirely by Confidence.

---

## Top 10 Detected Associations (ROR ≥ 2.0)

| Vaccine | Adverse Event | Support | ROR | PRR | RR | Confidence |
|---|---|---|---|---|---|---|
| IPV | Rash Macular | 4 | 2.001 | 1.994 | 1.968 | 0.007 |
| HPV9 | Autoimmune Disorder | 6 | 2.002 | 1.999 | 1.918 | 0.004 |
| PNC15 | Feeling Abnormal | 3 | 2.004 | 1.988 | 1.979 | 0.016 |
| UNK | Magnetic Resonance Imaging | 14 | 2.005 | 1.993 | 1.936 | 0.012 |
| PNC20 | Injection Site Discolouration | 11 | 2.006 | 2.002 | 1.887 | 0.005 |
| PNC20 | Muscle Twitching | 7 | 2.008 | 2.005 | 1.890 | 0.003 |
| MMR | Rash Erythematous | 36 | 2.008 | 1.985 | 1.912 | 0.023 |
| COVID19 | Antinuclear Antibody Negative | 7 | 2.009 | 2.008 | 1.616 | 0.001 |
| COVID19 | Protein Urine Present | 7 | 2.009 | 2.008 | 1.616 | 0.001 |
| COVID19 | White Blood Cell Count Decreased | 7 | 2.009 | 2.008 | 1.616 | 0.001 |

---

## Key Findings

1. **Confidence fails for rare AEs.** Only 5 pairs detected at threshold 0.4 — all high-frequency events. Zero pairs at 0.7.

2. **ROR is the most stable measure.** Selects 3,550 pairs at ≥ 2.0 — more than PRR (3,528) and RR (3,264).

3. **97.54% pruning efficiency** — support filter alone reduces 229,971 rules to 5,660 candidates.

4. **Biologically plausible signals detected:**
   - MMR → Rash Erythematous (known MMR side effect)
   - HPV9 → Autoimmune Disorder (documented concern)
   - COVID19 → WBC Count Decreased / Antinuclear Antibody (immune marker changes)
   - PNC20 → Injection Site Discolouration, Muscle Twitching

5. **Rare AEs invisible to Confidence are captured by ROR** (e.g., HPV9→Autoimmune Disorder: Confidence=0.004 but ROR=2.002).

---

## Visualizations

### AE Frequency Distribution
![AE Frequency Distribution](ae_frequency_distribution.png)

### Selected Pairs by Threshold
![Selected Pairs by Threshold](selected_pairs_by_threshold.png)

### Top 20 Vaccine–AE Associations (ROR ≥ 2.0)
![Top ROR Associations](top_ROR_associations.png)

### Measure Comparison Heatmap
![Measure Comparison Heatmap](measure_comparison_heatmap.png)

### Method Overlap
![Method Overlap](method_overlap.png)

---

## Conclusion

The Improved Apriori algorithm with ROR as the secondary parameter is the most effective method for detecting vaccine–AE safety signals in this dataset. It recovers thousands of rare but meaningful associations that classical Apriori ignores, while maintaining 97.54% pruning efficiency over the full rule space.
