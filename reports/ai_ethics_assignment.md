## AI Ethics Assignment — Designing Responsible and Fair AI Systems

### Part 1: Theoretical Understanding (30%)
1. **Algorithmic bias** refers to systematic and repeatable errors in AI predictions that disproportionately disadvantage certain individuals or groups.  
   - *Credit scoring*: Historical lending data that encoded discriminatory red-lining can cause a model to under-estimate creditworthiness for minority borrowers.  
   - *Predictive policing*: Over-policing of specific neighborhoods feeds arrest-heavy data back into crime prediction systems, resulting in a feedback loop that directs even more patrols to those communities.  
2. **Transparency** discloses how an AI system is built—its objectives, datasets, data lineage, and governance. **Explainability** goes deeper by providing human-interpretable reasons for specific outputs. Transparency builds procedural trust, while explainability allows auditors and affected users to contest or correct harmful decisions, so both are required for accountability.  
3. **GDPR’s impact on EU AI development** includes (a) explicit lawful bases for processing personal data, (b) data-subject rights such as access, erasure, and objection to automated decision-making, (c) data minimization and privacy-by-design mandates, and (d) steep penalties for non-compliance. Together these requirements force AI teams to embed consent management, documentation, and human oversight throughout the lifecycle.

2. **Principle matching**
   - A → Fair distribution of AI benefits and risks (**Justice**).  
   - B → Ensuring AI does not harm individuals or society (**Non-maleficence**).  
   - C → Respecting users’ right to control their data and decisions (**Autonomy**).  
   - D → Designing AI to be environmentally friendly (**Sustainability**).

### Part 2: Case Study Analysis (40%)
**Case 1: Amazon hiring tool**
- **Source of bias**: Historical resumes from mostly male applicant pools encoded proxies for gender (teams, schools, keywords) so the model learned to down-rank women; sparse feature auditing and lack of counterfactual testing amplified it.  
- **Three fixes**  
  1. Curate a balanced training corpus and remove outcome labels that mirror prior discrimination (e.g., “successful hire” tied to biased managers).  
  2. Use bias-detection pipelines that scan feature importances and SHAP values for gender-correlated tokens, then apply adversarial debiasing or re-weighting.  
  3. Institute human-in-the-loop review with structured evaluation rubrics so recruiters can override model suggestions when fairness metrics drift.  
- **Post-correction metrics**: Disparate impact ratio (target 0.8–1.25), equal opportunity difference, precision/recall parity per gender, and qualitative fairness checks via simulated female resumes.

**Case 2: Facial recognition in policing**
- **Ethical risks**: Wrongful arrests stemming from higher false positives on minorities, chilling effect on free expression when public spaces are surveilled, secondary data misuse, and violation of proportionality/privacy principles.  
- **Responsible deployment policies**: Require pre-deployment bias audits with public summaries, mandate human confirmation before any detainment, log every lookup for external auditing, restrict use to severe crimes with judicial warrants, and provide opt-out or redress paths for misidentified citizens.

### Part 3: Practical Audit (25%)
- **Method**: Ran `scripts/compas_fairness_audit.py` (AIF360 + logistic regression). Generated `figures/compas_error_rates.png` and narrative report `reports/compas_audit_report.md`.  
- **Key metrics**: accuracy 0.664, precision 0.676, recall 0.752, disparate impact 0.798, statistical parity difference -0.134, equal opportunity difference -0.166, average odds difference -0.234, FPR difference -0.302, FNR difference 0.166.  
- **Visual insight**: African-American defendants show FPR 0.284 vs 0.118 for Caucasian defendants; FNR flips (0.404 vs 0.705), confirming asymmetric harms.  
- **300-word summary**: See generated report for submission-ready text and remediation plan (data re-weighting, calibrated equalized odds post-processing, human oversight with live monitoring).  

### Part 4: Ethical Reflection (5%)
In my upcoming student project that predicts scholarship eligibility, I will: (1) enforce data minimization—collect only academic signals and explicit consent for socioeconomic indicators; (2) audit protected attributes through stratified performance dashboards; (3) co-design selection criteria with stakeholders to avoid purely GPA-driven thresholds; (4) publish a concise model card covering training data, intended use, and failure modes; and (5) schedule bias re-reviews each semester before allocating funds.

### Bonus: Ethical AI Guideline for Healthcare (1 page)
1. **Patient consent**: Obtain informed, granular consent for data reuse, highlight automated decision points in care pathways, and provide manual alternatives without penalty.  
2. **Bias mitigation**: Benchmark models on stratified cohorts (race, gender, comorbidities), retrain when disparities exceed ±5% in sensitivity/specificity, and document lineage for every dataset merge.  
3. **Transparency & accountability**: Publish clinician-facing explainability summaries, maintain audit trails of model recommendations vs. physician overrides, and establish an incident-response process with timelines and responsible owners.  
4. **Governance**: Cross-functional ethics board reviews every model change, enforces rollback criteria, and ensures interoperability with national health regulations.


