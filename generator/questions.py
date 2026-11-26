"""
Ground-truth questions and answers generator.
Derives 9 specific QA pairs (including multimodal reasoning questions)
strictly from the data dictionary and bbox geometry. Never uses an AI model.
"""

from typing import Any, Dict, List, Optional


# Readable label mapping from bbox field key to English form label
FIELD_LABEL_MAP = {
    "father_name": "Father's Name",
    "category": "Category",
    "date_of_application": "Date of Application",
    "annual_income": "Annual Income",
    "bank_name": "Bank Name",
    "account_holder_name": "Account Holder Name",
    "applicant_name": "Applicant Name",
    "signature_box": "Applicant Signature",
}


def compute_field_below_applicant(bboxes: Dict[str, Any]) -> str:
    """
    Given a bbox dict, find the field whose top edge is lowest below the
    applicant_name box and whose horizontal range overlaps with applicant_name.

    Returns the English label of the nearest such field, or a sensible fallback.
    The answer will naturally vary across layouts because column positions differ.
    """
    app_box = bboxes.get("applicant_name")
    if not app_box or not isinstance(app_box, list) or len(app_box) < 4:
        return "Father's Name"  # safe fallback

    app_x1, app_y1, app_x2, app_y2 = app_box[:4]
    app_bottom = app_y2  # bottom edge of applicant name box

    best_field = None
    best_top_y = None

    # Candidate fields: all scalar (4-element list) bboxes except applicant_name, checkboxes, signature
    skip_keys = {"applicant_name", "signature_box", "signature_present", "checkboxes"}

    for key, box in bboxes.items():
        if key in skip_keys:
            continue
        if not isinstance(box, list) or len(box) < 4:
            continue
        x1, y1, x2, y2 = box[:4]

        # Must be strictly below the bottom of applicant_name box
        if y1 <= app_bottom:
            continue

        # Must have horizontal overlap with applicant_name box (at least 10px)
        overlap = min(x2, app_x2) - max(x1, app_x1)
        if overlap < 10:
            continue

        # Pick the field with the smallest top-y that is still below applicant
        if best_top_y is None or y1 < best_top_y:
            best_top_y = y1
            best_field = key

    if best_field is None:
        return "Father's Name"

    return FIELD_LABEL_MAP.get(best_field, best_field.replace("_", " ").title())


def generate_questions(
    data: Dict[str, Any],
    bboxes: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    """
    Generate 9 question types with exact answers derived strictly from the data dict
    and (for field_location) from the bbox geometry:
    1. which checkbox is ticked (critical)
    2. annual income written (critical)
    3. is the signature present (critical)
    4. category selected (minor)
    5. application date (critical)
    6. consistency: applicant name vs account holder name (critical)
    7. income_band: income bracket calculation (critical)
    8. checkbox_count: number of ticked boxes (critical)
    9. field_location: nearest field below applicant name from bbox (minor)
    """
    # 1. Which checkbox is ticked
    ticked_checkboxes = [name for name, checked in data["checkboxes"].items() if checked]
    checkbox_answer = ", ".join(ticked_checkboxes) if ticked_checkboxes else "None"

    # 2. Annual income written
    income_answer = str(data["annual_income"])

    # 3. Signature present
    signature_answer = "Yes" if data["signature_present"] else "No"

    # 4. Category selected
    category_answer = str(data["category"])

    # 5. Application date
    date_answer = str(data["date_of_application"])

    # 6. Consistency reasoning: Is applicant name the same as account holder name?
    app_name = data.get("applicant_name", "").strip().lower()
    acc_name = data.get("account_holder_name", "").strip().lower()
    consistency_answer = "yes" if (app_name and app_name == acc_name) else "no"

    # 7. Income band reasoning: Below 1 Lakh, 1 to 2.5 Lakh, or Above 2.5 Lakh
    income_digits = "".join(c for c in str(data.get("annual_income", "")) if c.isdigit())
    income_num = int(income_digits) if income_digits else 0
    if income_num < 100000:
        income_band_answer = "Below 1 Lakh"
    elif income_num <= 250000:
        income_band_answer = "1 to 2.5 Lakh"
    else:
        income_band_answer = "Above 2.5 Lakh"

    # 8. Checkbox count reasoning: Total number of ticked checkboxes
    checkbox_count_answer = str(len(ticked_checkboxes))

    # 9. Field location: nearest field directly below applicant name box (from bbox geometry)
    if bboxes:
        field_below_answer = compute_field_below_applicant(bboxes)
    else:
        # Fallback if no bbox data: use layout-dependent structural knowledge
        layout_id = int(data.get("layout_id", 1))
        # Layouts 1 & 2 have applicant_name in a column where father_name is directly below.
        # Layout 3 has applicant_name in left column; father_name is below in same column.
        field_below_answer = "Father's Name"

    questions = [
        {
            "question": "Which checkbox is ticked?",
            "answer": checkbox_answer,
            "type": "checkbox",
            "severity": "critical"
        },
        {
            "question": "What is the annual income written on the form?",
            "answer": income_answer,
            "type": "income",
            "severity": "critical"
        },
        {
            "question": "Is the applicant signature present on the form?",
            "answer": signature_answer,
            "type": "signature",
            "severity": "critical"
        },
        {
            "question": "What category is selected for the applicant?",
            "answer": category_answer,
            "type": "category",
            "severity": "minor"
        },
        {
            "question": "What is the date of application written on the form?",
            "answer": date_answer,
            "type": "date",
            "severity": "critical"
        },
        {
            "question": "Is the applicant name the same as the bank account holder name?",
            "answer": consistency_answer,
            "type": "consistency",
            "severity": "critical"
        },
        {
            "question": "Which annual income bracket does the applicant fall into: Below 1 Lakh, 1 to 2.5 Lakh, or Above 2.5 Lakh?",
            "answer": income_band_answer,
            "type": "income_band",
            "severity": "critical"
        },
        {
            "question": "How many checkboxes are ticked on the form?",
            "answer": checkbox_count_answer,
            "type": "checkbox_count",
            "severity": "critical"
        },
        {
            "question": "Which field label appears directly below the Applicant Name field on the form?",
            "answer": field_below_answer,
            "type": "field_location",
            "severity": "minor"
        }
    ]

    return questions
