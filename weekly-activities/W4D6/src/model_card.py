"""Industry-standard one-page Model Card PDF generator & validator for W4D5 evaluation model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REQUIRED_CARD_SECTIONS: List[str] = [
    "1. Model Overview",
    "2. Intended Use",
    "3. Architecture & Features",
    "4. Training & Evaluation Data",
    "5. Performance Metrics",
    "6. Evaluation Methodology",
    "7. Subgroup & Fairness Considerations",
    "8. Explainability & Transparency",
    "9. Ethical Considerations",
    "10. Limitations & Failure Modes",
    "11. Maintenance & Monitoring Plan",
    "12. Artifact & Reproducibility Details",
]


def load_w4d5_evaluation_metadata(repo_root: Path) -> Dict[str, Any]:
    """Read live persisted metrics and artifact size from W4D5 without modifying W4D5."""
    w4d5_dir = Path(repo_root) / "weekly-activities" / "W4D5"
    summary_file = w4d5_dir / "data" / "processed" / "w4d5_sentiment_summary.json"
    model_file = w4d5_dir / "models" / "sentiment_model.pkl"

    if not summary_file.exists():
        raise FileNotFoundError(f"Expected W4D5 evaluation summary at {summary_file}")
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    lr_eval = summary["evaluations"]["LogisticRegression"]
    metrics = lr_eval["metrics"]
    cm = lr_eval["confusion_matrix"]

    return {
        "model_id": summary.get("model_id", "LogisticRegression_TFIDF"),
        "selected_model": summary.get("selected_model", "LogisticRegression"),
        "artifact_rel_path": "weekly-activities/W4D5/models/sentiment_model.pkl",
        "artifact_bytes": int(model_file.stat().st_size) if model_file.exists() else summary["serialization_parity"]["size_bytes"],
        "dataset_source": summary["dataset_profile"]["dataset_source"],
        "raw_rows": int(summary["dataset_profile"]["raw_shape"][0]),
        "dedup_rows": int(summary["dataset_profile"]["deduplicated_shape"][0]),
        "dups_removed": int(summary["dataset_profile"]["exact_text_duplicates_removed"]),
        "train_rows": int(summary["split"]["train_rows"]),
        "test_rows": int(summary["split"]["test_rows"]),
        "random_state": int(summary["split"]["random_state"]),
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "train_accuracy": lr_eval["train_accuracy"],
        "cm": cm,
        "max_prob_abs_diff": summary["serialization_parity"]["max_prob_abs_diff"],
    }


def generate_model_card_pdf(repo_root: Path, output_pdf: Path) -> Dict[str, Any]:
    """Build a crisp one-page PDF Model Card covering all 12 sections for W4D5's evaluation model."""
    meta = load_w4d5_evaluation_metadata(repo_root)
    pdf_path = Path(output_pdf)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CardTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=15,
        textColor=colors.white,
        spaceAfter=1,
    )
    subtitle_style = ParagraphStyle(
        "CardSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#dbeafe"),
    )
    sec_style = ParagraphStyle(
        "SectionHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.1,
        leading=9.5,
        textColor=colors.HexColor("#1e3a8a"),
        spaceAfter=1.5,
    )
    body_style = ParagraphStyle(
        "CardBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.4,
        leading=9.2,
        textColor=colors.HexColor("#1f2937"),
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.42 * inch,
        rightMargin=0.42 * inch,
        topMargin=0.35 * inch,
        bottomMargin=0.35 * inch,
        title="Model Card — LogisticRegression_TFIDF (W4D5 Evaluation Model)",
        author="Cynaris Solutions AI/ML Internship — W4D6",
    )

    story: List[Any] = []

    banner = Table(
        [
            [Paragraph("MODEL CARD — CYNARIS WEEK 4 EVALUATION MODEL (LogisticRegression_TFIDF)", title_style)],
            [
                Paragraph(
                    f"Version: W4D5-v1.0  |  Task: Binary Sentence Sentiment Classification  |  "
                    f"Distinguished from W4D2 Titanic RF &amp; W4D6 Adult Income Audit Model",
                    subtitle_style,
                )
            ],
        ],
        colWidths=[7.66 * inch],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1e3a8a")),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 5))

    def cell(head: str, text: str) -> List[Any]:
        return [Paragraph(head, sec_style), Paragraph(text, body_style)]

    cm = meta["cm"]
    sections_grid = [
        [
            cell(
                "1. Model Overview",
                f"<b>Model ID:</b> {meta['model_id']} (scikit-learn Pipeline). "
                "Served via W4D5 FastAPI <code>POST /predict</code> for sentence polarity (Negative=0, Positive=1). "
                "<b>Scope note:</b> Separate from W4D2's Titanic RandomForestClassifier and W4D6's Adult Income fairness-audit model.",
            ),
            cell(
                "2. Intended Use",
                "<b>Primary Use:</b> Short English review/feedback sentiment triage and instructional FastAPI ML serving. "
                "<b>Out-of-Scope:</b> Automated hiring, credit, legal, healthcare, or disciplinary decisions; demographic profiling; "
                "high-stakes moderation without human review.",
            ),
        ],
        [
            cell(
                "3. Architecture & Features",
                "<b>Pipeline:</b> Custom lowercase/punctuation-normalized <code>clean_text</code> preprocessor + "
                "<code>TfidfVectorizer(ngram_range=(1,2), max_features=8000, min_df=2, sublinear_tf=True)</code> + "
                "<code>LogisticRegression(C=2.0, max_iter=1000)</code>. <b>Inputs:</b> Unstructured text strings only.",
            ),
            cell(
                "4. Training & Evaluation Data",
                f"<b>Dataset:</b> {meta['dataset_source']} across <code>amazon_cells</code>, <code>imdb</code>, <code>yelp</code> "
                f"(1,000 each). Removed {meta['dups_removed']} exact duplicates before stratified 80/20 split "
                f"({meta['raw_rows']} raw -&gt; {meta['dedup_rows']} unique: {meta['train_rows']} train / {meta['test_rows']} test).",
            ),
        ],
        [
            cell(
                "5. Performance Metrics",
                f"<b>Untouched Test Set (n={meta['test_rows']}):</b> Accuracy <b>{meta['accuracy']:.4f}</b>, "
                f"Precision <b>{meta['precision']:.4f}</b>, Recall <b>{meta['recall']:.4f}</b>, F1 <b>{meta['f1']:.4f}</b>, "
                f"ROC-AUC <b>{meta['roc_auc']:.4f}</b> (vs RF ROC-AUC 0.8429). CM: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}.",
            ),
            cell(
                "6. Evaluation Methodology",
                "Deduplication performed prior to splitting to eliminate train/test leakage; TF-IDF fitted strictly inside "
                "the training pipeline; model selected on untouched test ROC-AUC/F1 rather than training accuracy "
                f"({meta['train_accuracy']:.4f}). FastAPI schema &amp; serialization parity verified.",
            ),
        ],
        [
            cell(
                "7. Subgroup & Fairness Considerations",
                "<b>Explicit Disclosure:</b> The UCI Sentiment dataset contains <b>zero demographic or protected attributes</b> "
                "(no sex, race, age, or nationality fields). Consequently, demographic subgroup parity cannot be directly measured "
                "here; fairness risks from dialect, sociolect, or domain shift across review platforms still warrant domain testing.",
            ),
            cell(
                "8. Explainability & Transparency",
                "Linear log-odds coefficients per TF-IDF n-gram make global feature attribution directly inspectable, and "
                "calibrated class probabilities plus explicit model IDs are exposed via <code>POST /predict</code> and "
                "<code>GET /health</code>. Local additive attribution via LinearExplainer is demonstrated on tabular LR in W4D6.",
            ),
        ],
        [
            cell(
                "9. Ethical Considerations",
                "Bag-of-n-grams correlations can absorb cultural/linguistic expressions unfairly or misclassify "
                "sarcasm and nuanced negation. Must never be deployed as an unappealable judgment on user intent, identity, "
                "or customer eligibility without human oversight.",
            ),
            cell(
                "10. Limitations & Failure Modes",
                f"Train accuracy ({meta['train_accuracy']:.4f}) vs test accuracy ({meta['accuracy']:.4f}) shows moderate n-gram memorization; "
                "struggles with long-range negation, sarcasm, multilingual text, and out-of-vocabulary slang outside 2015 product/film/dining reviews.",
            ),
        ],
        [
            cell(
                "11. Maintenance & Monitoring Plan",
                "Monitor <code>POST /predict</code> request length, out-of-vocabulary rate, low-confidence band (0.40-0.60) share, "
                "and quarterly precision/recall against freshly sampled labeled feedback; retrain if domain drift degrades ROC-AUC below 0.82.",
            ),
            cell(
                "12. Artifact & Reproducibility Details",
                f"<b>Artifact:</b> <code>{meta['artifact_rel_path']}</code> ({meta['artifact_bytes']:,} bytes, joblib compress=3, "
                f"reload diff={meta['max_prob_abs_diff']:.1e}). <b>Seed:</b> {meta['random_state']}. "
                "<b>Security:</b> Only load trusted artifacts from versioned directories; never deserialize untrusted pickle files.",
            ),
        ],
    ]

    grid = Table(sections_grid, colWidths=[3.83 * inch, 3.83 * inch])
    grid.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#94a3b8")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(grid)

    doc.build(story)
    return validate_model_card_pdf(pdf_path)


def validate_model_card_pdf(pdf_path: Path) -> Dict[str, Any]:
    """Read generated PDF via pypdf to verify page count, extracted text, and all 12 sections."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"Model card PDF missing at {path}")
    reader = PdfReader(str(path))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    full_text = "\n".join(pages_text)
    normalized = " ".join(full_text.split())

    missing_sections = [sec for sec in REQUIRED_CARD_SECTIONS if sec not in normalized]
    has_no_demo_disclosure = "zero demographic" in normalized.lower()

    return {
        "pdf_path": str(path),
        "size_bytes": int(path.stat().st_size),
        "page_count": len(reader.pages),
        "extracted_char_count": len(normalized),
        "all_12_sections_present": len(missing_sections) == 0,
        "missing_sections": missing_sections,
        "explicit_no_demographic_disclosure": has_no_demo_disclosure,
    }
