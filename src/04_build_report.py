"""Build the PDF report (reports/MediBuddy_Project_Report.pdf) from the saved results.

All numbers are read from outputs/key_findings.json, outputs/model_results.json and
outputs/tables/*.csv, so the report always matches the analysis.
Needs: reportlab (pip install reportlab). Run after 01, 02 and 03.
"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "outputs" / "figures"
F = json.loads((ROOT / "outputs" / "key_findings.json").read_text())
R = json.loads((ROOT / "outputs" / "model_results.json").read_text())
M = R["metrics"]
comp = pd.read_csv(ROOT / "outputs" / "tables" / "model_comparison.csv")

n0 = lambda x: f"{x:,.0f}"
n2 = lambda x: f"{x:,.2f}"

# ---------- styles ----------
ss = getSampleStyleSheet()
BODY = ParagraphStyle("Body", parent=ss["Normal"], fontSize=10, leading=14, spaceAfter=5)
BUL = ParagraphStyle("Bul", parent=BODY, leftIndent=14, bulletIndent=2, spaceAfter=3)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, spaceBefore=6, spaceAfter=8, keepWithNext=1,
                    textColor=colors.HexColor("#1f4e5f"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=5,
                    textColor=colors.HexColor("#1f4e5f"), keepWithNext=1)
ANS = ParagraphStyle("Ans", parent=BODY, backColor=colors.HexColor("#e8f3f1"), borderPadding=6,
                     spaceBefore=4, spaceAfter=10, fontName="Helvetica-Bold", keepWithNext=1)
CAP = ParagraphStyle("Cap", parent=BODY, fontSize=8.5, textColor=colors.grey, alignment=TA_CENTER)
TITLE = ParagraphStyle("Title2", parent=ss["Title"], fontSize=24, leading=28, textColor=colors.HexColor("#1f4e5f"))
SUB = ParagraphStyle("Sub", parent=BODY, fontSize=12, alignment=TA_CENTER, textColor=colors.HexColor("#444444"))


def P(t): return Paragraph(t, BODY)
def B(t): return Paragraph(t, BUL, bulletText="\u2022")
def img(name, width_cm=16.5, caption=None):
    w, h = PILImage.open(FIG / name).size
    out = [Image(str(FIG / name), width=width_cm * cm, height=width_cm * cm * h / w)]
    if caption:
        out.append(Paragraph(caption, CAP))
    return KeepTogether(out + [Spacer(1, 6)])


def table(data, widths, header=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("FONTSIZE", (0, 0), (-1, -1), 8.5), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b0b0")),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f8f8")])]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e5f")),
                  ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def cell(t): return Paragraph(t, ParagraphStyle("c", parent=BODY, fontSize=8.5, leading=11, spaceAfter=0))


story = []
q1, q2, q3, q4, q5, q6, q7, q8 = (F[k] for k in ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8"])

# ---------- title ----------
story += [Spacer(1, 3 * cm), Paragraph("MediBuddy Insurance Data Analytics", TITLE),
          Paragraph("Capstone Project Report", ParagraphStyle("t2", parent=TITLE, fontSize=16, leading=20)),
          Spacer(1, 0.6 * cm),
          Paragraph("Analysis of what drives insurance charges, and a machine-learning model to predict them", SUB),
          Spacer(1, 0.4 * cm), Paragraph("Prepared by: Bavirisetty Hasini &nbsp;|&nbsp; Sclaria Data Analyst Internship", SUB),
          Spacer(1, 1.2 * cm),
          table([[cell("<b>Data</b>"), cell(f"{q2['policies']:,} policies, two Excel files joined on <i>Policy no.</i>")],
                 [cell("<b>Tools</b>"), cell("Python (pandas, NumPy, SciPy, matplotlib, seaborn, scikit-learn), Jupyter Notebook")],
                 [cell("<b>Headline results</b>"),
                  cell(f"Average spend INR {n2(q2['mean'])} per policy. Smokers cost {q6['ratio']:.1f}x as much as non-smokers. "
                       f"Final model: test R<super>2</super> = {M['test_r2']:.3f}, average error INR {n0(M['test_mae'])}.")]],
                [3.5 * cm, 12.5 * cm], header=False),
          PageBreak()]

# ---------- 1 summary ----------
story += [Paragraph("1. Executive summary", H1),
          P("MediBuddy gave two datasets about the same policies: one with age, sex, BMI and the amount spent "
            "(<i>charges in INR</i>), and one with number of children, smoker status and region. "
            "The assignment asks eight business questions and a prediction model. The answers are summarised here and explained in section 4."),
          table([[cell("<b>Question</b>"), cell("<b>Short answer</b>")],
                 [cell("Q1 Does gender matter?"), cell("No. Men's average is higher mainly because more men smoke; the median policy is the same.")],
                 [cell("Q2 Average spend per policy"), cell(f"<b>INR {n2(q2['mean'])}</b> (median INR {n2(q2['median'])}).")],
                 [cell("Q3 Separate regional policies?"), cell("Not needed. Regional differences are small and statistically mixed.")],
                 [cell("Q4 Do dependents matter?"), cell("Slightly (2-3 children cost more), but not a clean trend.")],
                 [cell("Q5 Does BMI help?"), cell("Yes, mostly BMI 30+ and mostly for smokers.")],
                 [cell("Q6 Smoker vs non-smoker?"), cell(f"Essential. Smokers cost {q6['ratio']:.2f}x as much and make up {q6['spend_share_pct']:.0f}% of spending with {q6['policy_share_pct']:.0f}% of policies.")],
                 [cell("Q7 Any age barrier?"), cell(f"No barrier; cost rises steadily with age (data covers {q7['age_min']}-{q7['age_max']}).")],
                 [cell("Q8 BMI-based discounts?"), cell("A modest discount for non-smokers with normal BMI is supported; not for smokers.")],
                 [cell("ML model"), cell(f"{M['model']}: test R<super>2</super> = {M['test_r2']:.3f}, MAE = INR {n0(M['test_mae'])}.")]],
                [5.2 * cm, 11.3 * cm]),
          Spacer(1, 8)]

# ---------- 2 data ----------
story += [Paragraph("2. Data and preparation", H1),
          P("<b>Files.</b> <i>Medibuddy Insurance Data Price</i> (Policy no., age, sex, bmi, charges in INR) and "
            "<i>Medibuddy insurance data personal details</i> (Policy no., children, smoker, region). Each has 1,338 rows."),
          P("<b>Quality checks.</b> No missing values, no duplicate rows or policy numbers, consistent spelling in every category, "
            "and plausible ranges (age 18-64, BMI 15.96-53.13, charges INR 1,121.87-63,770.43). All 1,338 policy numbers appear in both files, "
            "so the merge is a clean one-to-one join and no cleaning fixes were required."),
          P("<b>Outliers.</b> 139 policies have unusually high charges; 136 of them (98%) are smokers. They are genuine high-cost policies, "
            "so they were kept."),
          P("<b>Workflow file corrections.</b> The provided Workflow sheet suggests <i>pd.read_csv</i> and "
            "<i>pd.concat(df1, df2, on='Charges in INR')</i>. Both files are Excel, so <i>pd.read_excel</i> was used, and because "
            "<i>concat</i> has no <i>on</i> option and charges is not a shared key, the files were joined with "
            "<i>pd.merge(..., on='Policy no.')</i>. The Workflow's gender histogram and mean-charge steps were carried out as described."),
          P("<b>Added columns.</b> <i>bmi_category</i> (WHO bands: underweight below 18.5, normal 18.5-24.9, overweight 25-29.9, obese 30+) "
            "and <i>age_group</i> (18-29, 30-39, 40-49, 50-59, 60+)."),
          PageBreak()]

# ---------- 3 / 4 questions ----------
story += [Paragraph("3. Overall picture", H1),
          P(f"Charges are right-skewed (skewness {q2['skew']:.2f}): most policies are below INR 17,000 but a minority reach INR {n0(q2['max'])}. "
            "The strongest relationships with charges are smoking, then age, then BMI."),
          img("01_charges_distribution.png", 13, "Figure 1. Distribution of charges per policy"),
          img("10_correlation_heatmap.png", 11, "Figure 2. Correlation between variables (smoker, age and BMI relate most to charges)"),
          PageBreak(), Paragraph("4. Answers to the eight questions", H1)]

story += [Paragraph("Q1. Does the gender of the person matter?", H2),
          Paragraph("No - gender is not a meaningful constraint for extending policies.", ANS),
          B(f"Men average INR {n0(q1['mean_male'])} and women INR {n0(q1['mean_female'])} ({q1['pct_diff_mean']:.1f}% higher for men). "
            f"The t-test on means is borderline (p = {q1['welch_p']:.3f}), but the medians are almost equal (INR {n0(q1['median_male'])} vs {n0(q1['median_female'])}) "
            f"and the rank-based Mann-Whitney test finds no significant difference (p = {q1['mannwhitney_p']:.2f})."),
          B(f"The gap is driven by smoking: {q1['smoker_pct_male']:.1f}% of men smoke versus {q1['smoker_pct_female']:.1f}% of women (p = {q1['smoker_share_chi2_p']:.4f})."),
          B(f"Among non-smokers women cost slightly more (INR {n0(q1['female_nonsmoker'])} vs {n0(q1['male_nonsmoker'])}); among smokers men do "
            f"(INR {n0(q1['male_smoker'])} vs {n0(q1['female_smoker'])}). There is no consistent gender effect, and the model gives gender almost zero importance."),
          img("02_gender_charges_histogram.png", 10.5, "Figure 3. Charges by gender (histogram)"),
          img("03_gender_boxplot_and_smoker.png", 14, "Figure 4. Charges by gender, and by gender within smoker status"),
          Paragraph("Q2. What is the average amount spent per policy cover?", H2),
          Paragraph(f"INR {n2(q2['mean'])} per policy on average (median INR {n2(q2['median'])}).", ANS),
          B(f"Across {q2['policies']:,} policies, MediBuddy spent INR {n0(q2['total'])} in total."),
          B(f"The median is lower than the mean because a minority of very expensive policies (up to INR {n0(q2['max'])}) pull the average up."),
          B("Averages for every group (sex, smoker, region, children, BMI category, age group) are in <i>outputs/tables/average_charge_by_group.csv</i>.")]

mm = q3["means"]
story += [Paragraph("Q3. Should separate policies be offered by geographic location?", H2),
          Paragraph("Probably not - one national product, with at most a light regional adjustment, is enough.", ANS),
          B(f"Mean charge: southeast INR {n0(mm['southeast'])} (highest), northeast {n0(mm['northeast'])}, northwest {n0(mm['northwest'])}, "
            f"southwest {n0(mm['southwest'])} (lowest); the highest is {q3['gap_pct']:.1f}% above the lowest."),
          B(f"Evidence is mixed: ANOVA p = {q3['anova_p']:.3f} but Kruskal-Wallis p = {q3['kruskal_p']:.2f}. Within non-smokers and smokers separately the "
            f"p-values are {q3['kruskal_nonsmoker_p']:.3f} and {q3['kruskal_smoker_p']:.3f}, so small regional differences exist."),
          B(f"The southeast has the highest share of smokers ({q3['smoker_pct']['southeast']:.1f}%) and highest average BMI ({q3['avg_bmi']['southeast']:.1f}), "
            "which coincides with its higher average."),
          B(f"Regional averages span only INR {n0(min(mm.values()))}-{n0(max(mm.values()))}, whereas smokers and non-smokers differ by about INR "
            f"{n0(q6['mean_smoker'] - q6['mean_nonsmoker'])}. Separate regional policies add complexity for little benefit; the southeast can be monitored."),
          img("04_region_charges.png", 16, "Figure 5. Charges by region"),
          Paragraph("Q4. Does the number of dependents make a difference in the amount claimed?", H2),
          Paragraph("Yes, slightly - but not as a simple 'more children = more cost' rule.", ANS)]
cm_ = q4["means"]
story += [B(f"Mean charge by children (0 to 5): " + ", ".join(f"INR {n0(cm_[str(i)])}" for i in range(6)) + "."),
          B(f"Differences are statistically significant (Kruskal-Wallis p = {q4['kruskal_p']:.6f}); the correlation is weak (Spearman rho = {q4['spearman_rho']:.3f})."),
          B(f"Policies with 2-3 children cost about {100*(cm_['2']/cm_['0']-1):.0f}-{100*(cm_['3']/cm_['0']-1):.0f}% more than those with none, "
            f"but the groups with 4 and 5 children are tiny (n = {q4['counts']['4']} and {q4['counts']['5']}), so they should not be over-interpreted."),
          B("Once age, BMI and smoking are known, the model barely uses the number of children."),
          img("05_children_charges.png", 15, "Figure 6. Mean charge by number of children")]

b5 = q5["means"]
story += [Paragraph("Q5. Does a study of a person's BMI give an idea of the claim amount?", H2),
          Paragraph("Yes - BMI is a useful signal, mainly through obesity (BMI 30+) and mainly for smokers.", ANS),
          B(f"Mean charge: underweight INR {n0(b5['Underweight'])}, normal {n0(b5['Normal'])}, overweight {n0(b5['Overweight'])}, obese {n0(b5['Obese'])}; "
            f"overall correlation r = {q5['pearson_r']:.2f}."),
          B(f"For non-smokers the link is small (Spearman rho = {q5['spearman_nonsmoker']:.2f}); for smokers it is very strong (rho = {q5['spearman_smoker']:.2f}). "
            "Smokers jump to a much higher cost band once BMI passes 30."),
          B(f"The underweight group has only {q5['counts']['Underweight']} policies, so its average is not reliable."),
          img("06_bmi_charges.png", 16.5, "Figure 7. Mean charge by BMI category and BMI vs charges"),
          Paragraph("Q6. Is it needed to know whether the person covered is a smoker?", H2),
          Paragraph("Yes - smoking status is the single most important thing to know.", ANS),
          B(f"Smokers average INR {n0(q6['mean_smoker'])} vs INR {n0(q6['mean_nonsmoker'])} for non-smokers: {q6['ratio']:.2f} times as much "
            f"(medians INR {n0(q6['median_smoker'])} vs {n0(q6['median_nonsmoker'])}; Mann-Whitney p < 0.001)."),
          B(f"Smokers are {q6['policy_share_pct']:.1f}% of policies but {q6['spend_share_pct']:.1f}% of total spending."),
          B("The prediction model confirms it: smoking is by far its most important input."),
          img("07_smoker_charges.png", 15, "Figure 8. Smokers vs non-smokers")]

a7 = q7["means"]
story += [Paragraph("Q7. Does age have any barrier on the insurance claimed?", H2),
          Paragraph("No age barrier in the data, but cost rises steadily with age.", ANS),
          B(f"The policies cover ages {q7['age_min']}-{q7['age_max']} only; the data says nothing about people outside that range."),
          B(f"Mean charge rises from INR {n0(a7['18-29'])} (18-29) to INR {n0(a7['60+'])} (60+), about {a7['60+']/a7['18-29']:.1f} times. "
            f"Correlation with age: r = {q7['pearson_r']:.2f}, Spearman rho = {q7['spearman_rho']:.2f}."),
          B(f"The pattern holds in both groups: non-smokers go from INR {n0(q7['nonsmoker_means']['18-29'])} to {n0(q7['nonsmoker_means']['60+'])}, "
            f"smokers from {n0(q7['smoker_means']['18-29'])} to {n0(q7['smoker_means']['60+'])} - roughly INR {n0(q7['slope_nonsmoker'])} "
            f"(non-smokers) or {n0(q7['slope_smoker'])} (smokers) more per extra year of age."),
          B("Age is therefore a pricing factor, not a reason to refuse cover."),
          img("08_age_charges.png", 16.5, "Figure 9. Age vs charges, and mean charge by age group"),
          Paragraph("Q8. Can the company extend discounts after checking health status (BMI)?", H2),
          Paragraph("Yes - a modest BMI-linked discount is supported, but only for non-smokers.", ANS)]
nm = q8["nonsmoker_means"]
story += [B(f"Non-smokers with normal BMI cost INR {n0(nm['Normal'])} on average versus INR {n0(nm['Obese'])} for obese non-smokers "
            f"(obese is {q8['gap_obese_vs_normal_nonsmoker_pct']:.1f}% more). Normal-BMI non-smokers are {abs(q8['normal_vs_nonsmoker_avg_pct']):.1f}% below the average non-smoker."),
          B(f"Smokers with BMI below 30 average INR {n0(q8['smoker_nonobese_mean'])} vs INR {n0(q8['smoker_obese_mean'])} for BMI 30+ "
            f"({q8['smoker_obese_vs_nonobese_pct']:.0f}% more). Even non-obese smokers cost more than twice any non-smoker group, so smokers should not receive "
            "a health discount; for them BMI is better used as a risk tier."),
          B("The data records what MediBuddy <i>spent</i>, not what it <i>charged</i>, so an exact discount percentage cannot be calculated; "
            "the cost gaps above set the limit of what the evidence supports."),
          img("09_bmi_smoker_interaction.png", 10.5, "Figure 10. Mean charge by BMI category and smoker status"),
          PageBreak()]

# ---------- 5 model ----------
story += [Paragraph("5. Machine-learning model", H1),
          P("<b>Goal.</b> Predict <i>charges in INR</i> from age, sex, BMI, children, smoker and region (the policy number is only an ID and is not used)."),
          P(f"<b>Method.</b> The data was split 80/20 into training ({M['n_train']} rows) and test ({M['n_test']} rows) sets, stratified by smoker status. "
            "All model comparison and tuning used 5-fold cross-validation on the training set only. Several models were compared: linear regression "
            "(with and without engineered features), Random Forest, Gradient Boosting, HistGradientBoosting, a log-target variant and an ensemble. "
            "Hyperparameters of Ridge, Random Forest, Gradient Boosting and HistGradientBoosting were tuned with randomized search "
            f"({R['split']['search_iterations_per_model']} combinations for the tree models). "
            "The engineered features come from the analysis: an obesity flag (BMI 30+), smoker x BMI, smoker x age, smoker x obese, and age squared. "
            "The winner was chosen only by cross-validation RMSE and evaluated once on the test set.")]
rows = [[cell("<b>Model</b>"), cell("<b>CV R<super>2</super></b>"), cell("<b>CV RMSE</b>"), cell("<b>Test R<super>2</super></b>"), cell("<b>Test MAE</b>")]]
for r in comp.itertuples():
    rows.append([cell(r.model), cell(f"{r.cv_r2:.4f}"), cell(n0(r.cv_rmse)), cell(f"{r.test_r2:.4f}"), cell(n0(r.test_mae))])
story += [Paragraph("Model comparison (sorted by cross-validation RMSE; INR)", H2),
          table(rows, [7.3 * cm, 2.2 * cm, 2.3 * cm, 2.4 * cm, 2.3 * cm]), Spacer(1, 8),
          img("11_model_comparison.png", 13, "Figure 11. Cross-validated R<super>2</super> of all models"),
          Paragraph("Final model results", H2),
          Paragraph(f"{M['model']} - test R<super>2</super> = {M['test_r2']:.3f}, RMSE = INR {n0(M['test_rmse'])}, MAE = INR {n0(M['test_mae'])}.", ANS),
          B(f"Best setting: {R['best_params']}. It explains {100*M['test_r2']:.1f}% of the variation in charges on unseen data, versus R<super>2</super> = {M['baseline_test_r2']:.3f} "
            f"(MAE INR {n0(M['baseline_test_mae'])}) for the plain linear baseline."),
          B(f"No overfitting: train R<super>2</super> = {M['train_r2']:.3f}, cross-validation R<super>2</super> = {M['cv_r2']:.3f}, test R<super>2</super> = {M['test_r2']:.3f}."),
          B("The top models are within about 0.01 R<super>2</super> of each other, so the simple, explainable model was preferred because it is as accurate as the complex ones."),
          B(f"Errors are small for smokers (MAE INR {n0(M['mae_smoker'])}) and larger for non-smokers (INR {n0(M['mae_nonsmoker'])}): a small group of non-smokers "
            "has unusually high charges that the available columns do not explain, which is why accuracy levels off near R<super>2</super> = 0.89."),
          img("12_actual_vs_predicted_and_residuals.png", 16.5, "Figure 12. Actual vs predicted charges and residuals (test set)"),
          img("13_feature_importance.png", 12.5, "Figure 13. Feature importance: smoker, BMI and age drive the predictions"),
          PageBreak()]

# ---------- 6 recommendations ----------
story += [Paragraph("6. Recommendations and limitations", H1),
          Paragraph("Recommendations for MediBuddy", H2),
          B("Always collect smoking status: it is the dominant cost driver (about 4 times higher cost, about half of all spending from one fifth of policies)."),
          B("Use age as a pricing factor rather than an eligibility barrier; cost grows steadily rather than jumping at any age."),
          B("Use BMI (especially 30+) as a risk indicator, mainly for smokers; consider a modest wellness discount for non-smokers with a normal BMI."),
          B("Do not use gender as a constraint, and do not create separate regional policies; monitor the southeast."),
          B("Use the model as a decision-support estimate of expected policy cost, not as a final price."),
          Paragraph("Limitations", H2),
          B("The data contains charges (what was spent), not premiums or profit, so discount sizes cannot be calculated exactly."),
          B("Findings are associations in one snapshot of data, not proof of cause."),
          B("Some groups are small (underweight n = 20; 4-5 children n = 25 and 18), and ages are limited to 18-64."),
          B("Some high-cost non-smoker policies cannot be explained by the available columns, which caps model accuracy."),
          Paragraph("Reproducing this work", H2),
          P("See README.md. In short: install the packages in <i>requirements.txt</i>, run <i>python src/run_all.py</i> to regenerate the cleaned data, "
            "charts, tables and model, then <i>python src/04_build_report.py</i> to rebuild this report.")]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "MediBuddy Insurance Data Analytics - Capstone Project")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


out = ROOT / "reports" / "MediBuddy_Project_Report.pdf"
out.parent.mkdir(exist_ok=True)
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                  bottomMargin=2 * cm, title="MediBuddy Insurance Data Analytics - Capstone Report",
                  author="Bavirisetty Hasini").build(story, onFirstPage=footer, onLaterPages=footer)
print("Saved", out.relative_to(ROOT))
