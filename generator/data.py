"""
Synthetic form data generator.
Generates fictional applicant and application data deterministically from a random seed.
"""

import random

# Fictional Indian first names and surnames
FIRST_NAMES = [
    "Aarav", "Pooja", "Vikram", "Sneha", "Aditya", "Neha", "Rohan", "Ananya",
    "Rajesh", "Priya", "Kavya", "Suresh", "Ritu", "Deepak", "Sunita", "Amit",
    "Meera", "Manoj", "Kiran", "Alok", "Divya", "Sanjay", "Tanvi", "Gaurav"
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Gupta", "Malhotra", "Singh", "Yadav", "Mishra",
    "Reddy", "Chopra", "Joshi", "Bhatia", "Nair", "Saxena", "Das"
]

FATHER_FIRST_NAMES = [
    "Ramesh", "Dinesh", "Suresh", "Mahesh", "Mukesh", "Rajendra", "Satish",
    "Anil", "Ashok", "Kailash", "Vijay", "Vinod", "Sanjay", "Harish", "Pradeep"
]

CATEGORIES = ["General", "OBC", "SC", "ST"]

INCOMES = [
    "₹ 60,000",
    "₹ 75,000",
    "₹ 90,000",
    "₹ 1,20,000",
    "₹ 1,50,000",
    "₹ 1,80,000",
    "₹ 2,10,000",
    "₹ 2,40,000",
    "₹ 2,80,000",
    "₹ 3,20,000",
    "₹ 3,60,000",
    "₹ 4,00,000",
]

# Invented fictional bank names (not real banks)
FICTIONAL_BANKS = [
    "Apex Commercial Bank",
    "Vikas Gramin Bank",
    "Pioneer State Bank",
    "Pragati Sahakari Bank",
    "Navin Mercantile Bank",
    "Bharat Rural Finance Bank",
    "Samriddhi Co-operative Bank",
    "Shree Kalyan Trust Bank"
]

# 4 standard fictional benefit application checkboxes
CHECKBOX_NAMES = [
    "Bonafide Student Certificate",
    "Income Affidavit Enclosed",
    "Previous Year Marksheet",
    "Hostel Residence Proof"
]


def make_form_data(seed: int, layout_id: int = None) -> dict:
    """
    Generate fictional benefit form data for a given integer seed.
    Guarantees 100% deterministic reproducibility for the same seed.
    """
    rng = random.Random(seed)

    applicant_first = rng.choice(FIRST_NAMES)
    applicant_last = rng.choice(LAST_NAMES)
    applicant_name = f"{applicant_first} {applicant_last}"

    father_first = rng.choice(FATHER_FIRST_NAMES)
    father_name = f"{father_first} {applicant_last}"

    category = rng.choice(CATEGORIES)
    annual_income = rng.choice(INCOMES)
    bank_name = rng.choice(FICTIONAL_BANKS)

    # In benefit forms, account holder is applicant in ~60% cases, or parent/guardian in ~40% cases
    if rng.random() < 0.60:
        account_holder_name = applicant_name
    else:
        account_holder_name = father_name

    # Fictional application date in 2026
    day = rng.randint(1, 28)
    month = rng.randint(1, 12)
    year = 2026
    date_of_application = f"{day:02d}/{month:02d}/{year}"

    # Determine state of 4 checkboxes (diverse combinations)
    # We bias towards 1 or 2 ticked checkboxes so there is typically a ticked checkbox to identify
    num_ticked = rng.choices([1, 2, 3, 0], weights=[0.50, 0.35, 0.10, 0.05])[0]
    ticked_items = set(rng.sample(CHECKBOX_NAMES, k=num_ticked))
    checkboxes = {name: (name in ticked_items) for name in CHECKBOX_NAMES}

    # Signature present with 75% probability
    signature_present = rng.choice([True, True, True, False])

    assigned_layout = layout_id if layout_id is not None else ((seed % 3) + 1)

    return {
        "applicant_name": applicant_name,
        "father_name": father_name,
        "category": category,
        "annual_income": annual_income,
        "bank_name": bank_name,
        "account_holder_name": account_holder_name,
        "date_of_application": date_of_application,
        "checkboxes": checkboxes,
        "signature_present": signature_present,
        "layout_id": assigned_layout,
        "seed": seed,
    }
