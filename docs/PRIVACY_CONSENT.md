# Privacy & Biometric Consent Notice Template

> **Template Notice:** Customize bracketed fields (`[Organization Name]`, `[Contact]`, `[Retention Period]`) and review against applicable local laws before deployment.

---

## A. Facility CCTV & Facial Recognition Notice (Signage Template)

**NOTICE: AUTOMATED CAMERA & FACIAL RECOGNITION MONITORING**

- **Controller:** `[Organization Name]`, `[Address]`
- **Purpose:** Premises security, authorized access verification, and automated daily attendance logging.
- **Data Processed:** Live camera video processed locally; mathematical face embeddings for enrolled individuals; timestamped event snapshots for security alerts.
- **Local Processing & Storage:** All video analysis runs locally on-premises. For enrolled personnel, only numerical face embeddings (`encodings.pkl`) are retained after enrollment—source enrollment photos are not duplicated.
- **Retention:** Visitor logs and snapshots are retained for `[e.g., 30 days]` unless required for security incident review.
- **Questions / Opt-Out / Deletion Requests:** Contact `[Privacy Officer / Admin Name]` at `[email/phone]`.

---

## B. Individual Enrollment Consent Form Template

**FaceWatch Biometric Enrollment Consent**

I, `_______________________________` (Full Name), consent to `[Organization Name]` enrolling my facial geometry into the local FaceWatch system for `[access control / attendance tracking / security alerts]`.

I understand that:
1. My face is converted into a mathematical vector (`encodings.pkl`) used solely for identity matching on-premises.
2. No third-party cloud facial recognition APIs receive my biometric template.
3. I may withdraw consent and request immediate deletion of my template at any time (`python enroll.py delete "<Name>"` or via the dashboard **People** page).

- **Enrolled Name / ID:** `_______________________________`
- **Signature:** `_______________________________`
- **Date:** `____-__-__`
- **Admin Witness:** `_______________________________`
