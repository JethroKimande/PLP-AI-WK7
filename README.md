# AI Ethics Assignment - Designing Responsible and Fair AI Systems

This repository contains the complete submission for the AI Ethics assignment, focusing on algorithmic bias, fairness auditing, and ethical AI frameworks.

## 📁 Repository Structure

```
PLP-AI-WK7/
├── scripts/
│   └── compas_fairness_audit.py    # COMPAS dataset bias audit using AI Fairness 360
├── reports/
│   ├── ai_ethics_assignment.md     # Complete assignment answers (Parts 1-4 + Bonus)
│   └── compas_audit_report.md      # 300-word fairness audit summary
├── figures/
│   └── compas_error_rates.png      # Visualization of false positive/negative rates
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

## 🎯 Assignment Components

### Part 1: Theoretical Understanding (30%)
- Short answer questions on algorithmic bias, transparency vs. explainability, and GDPR
- Ethical principles matching exercise

### Part 2: Case Study Analysis (40%)
- **Case 1**: Amazon's biased hiring tool - bias identification and remediation strategies
- **Case 2**: Facial recognition in policing - ethical risks and deployment policies

### Part 3: Practical Audit (25%)
- COMPAS recidivism dataset fairness audit
- Metrics: disparate impact, equal opportunity difference, false positive/negative rates
- Visualizations and 300-word remediation report

### Part 4: Ethical Reflection (5%)
- Personal project reflection on ethical AI principles

### Bonus: Healthcare Policy Guideline
- 1-page ethical AI framework for healthcare deployment

## 🚀 Setup & Usage

### Prerequisites
- Python 3.10+
- pip

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd PLP-AI-WK7
```

2. Create and activate virtual environment:
```bash
python -m venv envn
# On Windows PowerShell:
.\envn\Scripts\Activate.ps1
# On Linux/Mac:
source envn/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download COMPAS dataset (if not already present):
The script will automatically download the dataset on first run, or you can manually place it at:
`envn/lib/site-packages/aif360/data/raw/compas/compas-scores-two-years.csv`

### Running the Fairness Audit

```bash
python scripts/compas_fairness_audit.py
```

This will generate:
- `figures/compas_error_rates.png` - Error rate visualization
- `reports/compas_audit_report.md` - Fairness audit summary

## 📊 Key Findings

The COMPAS audit revealed significant racial disparities:
- **Disparate Impact Ratio**: 0.798 (target: ~1.0)
- **False Positive Rate Difference**: -0.302 (African-American defendants face higher false positive rates)
- **Equal Opportunity Difference**: -0.166

See `reports/compas_audit_report.md` for detailed analysis and remediation recommendations.

## 🛠️ Technologies Used

- **AI Fairness 360** (IBM) - Fairness metrics and bias detection
- **scikit-learn** - Machine learning models
- **pandas** - Data manipulation
- **matplotlib** - Visualizations

## 📝 Submission Files

- **Written Answers**: `reports/ai_ethics_assignment.md` (convert to PDF for submission)
- **Code & Visualizations**: This repository (share on GitHub)
- **Bonus Task**: Included in `reports/ai_ethics_assignment.md`

## 📚 References

- [AI Fairness 360 Documentation](https://aif360.readthedocs.io/)
- [ProPublica COMPAS Analysis](https://www.propublica.org/article/how-we-analyzed-the-compas-recidivism-algorithm)
- EU Ethics Guidelines for Trustworthy AI

## 👥 Group Members

[Add your group members' names here]

## 📄 License

This project is for educational purposes as part of the PLP Academy AI Ethics assignment.

