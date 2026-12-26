"""Real-world Indian AI bias case brief generator grounded in verified primary sources."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict

INDIA_BIAS_CASE_MARKDOWN = """# Indian AI Bias Case Study — Facial Recognition Accuracy Disparities in Indian Public-Sector Audits

## Analytical Case Summary (Documented Findings vs. Proposed Remediation)

- **System & Institutions (Documented Fact):** Automated Facial Recognition Technology (FRT) deployed and benchmarked in India, notably Delhi Police's Automated Facial Recognition System authorized in *Sadhan Haldar v. NCT of Delhi* (W.P. (Crl.) 1560/2017) alongside four commercial FRT tools evaluated against Indian electoral roll photographs.
- **Harm / Observed Bias (Documented Fact):** Delhi High Court records (January 2019) noted that Delhi Police's initial FRT deployment yielded roughly **2% matching accuracy**, while Right to Information disclosures showed an **80% similarity score** treated as a positive match in public screening. Separately, a documented 2021 empirical audit cited in NITI Aayog's November 2022 discussion paper reported an average error rate of **0.5% for Indian men versus 3.0% for Indian women** across four commercial FRT tools—a sixfold gender disparity risking false-positive misidentification.
- **Affected Groups (Documented Risk):** Indian women, darker-skinned individuals, minors/elderly subjects, and over-policed communities subjected to uncalibrated CCTV/protest screening.
- **Root Cause (Documented Diagnosis):** Non-representative global training datasets under-representing diverse Indian facial features and skin tones, exacerbated by low-resolution CCTV illumination/occlusion and high-threshold misuse without statutory safeguards.
- **Proposed Technical & Operational Fix (Our Proposal):** Enforce India-representative validation benchmarks before procurement, report disaggregated demographic false-positive/false-negative rates, calibrate risk-tiered similarity thresholds, mandate independent human corroboration before adverse action, and establish binding grievance redressal.

## Verified Primary & Public Sources

1. **NITI Aayog (November 2022):** *Responsible AI for All: Adopting the Framework — A Use Case Approach on Facial Recognition Technology* (Annex 3, Design-Based Risks, pp. 58–60). URL: https://www.niti.gov.in/sites/default/files/2022-11/Ai_for_All_2022_02112022_0.pdf
2. **Scroll.in Investigative Audit Report (August 5, 2021):** Karishma Mehrotra, *Indian faces were run through facial recognition tech tools. Here's why you should be concerned* (cited in NITI Aayog footnote 124 reporting 0.5% men vs. 3% women average error across four commercial FRT systems). URL: https://scroll.in/magazine/1001836/facial-recognition-technology-isnt-wholly-accurate-at-reading-indian-faces-find-researchers
3. **Delhi High Court Order (January 22, 2019):** *Sadhan Haldar vs The State NCT of Delhi & Ors.*, W.P. (Crl.) 1560/2017 via Indian Kanoon. URL: https://indiankanoon.org/doc/124576444/
4. **Internet Freedom Foundation (IFF):** Public surveillance litigation and RTI transparency advocacy (Project Panoptic / Sadhan Haldar FRT disclosures). URL: https://internetfreedom.in/
"""


def write_india_bias_case(output_md: Path) -> Dict[str, Any]:
    """Write the verified Indian AI bias case study Markdown and report prose word count."""
    target = Path(output_md)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(INDIA_BIAS_CASE_MARKDOWN, encoding="utf-8")

    # Count words in the Analytical Case Summary section (~200-word concise brief requirement).
    summary_section = INDIA_BIAS_CASE_MARKDOWN.split("## Analytical Case Summary")[1].split("## Verified Primary")[0]
    prose_words = len(re.findall(r"[A-Za-z0-9\-/%.]+", summary_section))
    return {
        "report_path": str(target),
        "summary_word_count": prose_words,
        "verified_source_count": 4,
    }
