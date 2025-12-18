# Gym Membership & Retention Analysis

A comprehensive data analysis project using Python to predict gym member churn and provide actionable business recommendations with measurable ROI.

##  Project Overview

This project analyzes gym membership data (2,500 members) to identify churn factors and deliver retention strategies. Through statistical analysis, predictive modeling, and customer segmentation, I uncovered insights that could save $155,906 annually with a 20% churn reduction.

##  Key Findings

- **Attendance is Critical**: Members with <1 visit/week have **84.8% churn** vs 46.8% for active members
- **Personal Trainers Matter**: Reduce churn by **13 percentage points**
- **Contract Length Impact**: Month-to-month has **67.9% churn** vs 45.1% for 12-month contracts
- **Distance Effect**: Members >10km away show **63.7% churn** vs 47.7% for nearby members
- **Early Attrition**: First 3 months are critical with **49.6% overall churn rate**
- **Complaints Signal Risk**: 2+ complaints correlate with **70% churn rate**

##  Technologies Used

- **Python**: Pandas, NumPy, Scikit-learn
- **Statistical Analysis**: SciPy (T-tests, Chi-square, ANOVA, Correlation)
- **Machine Learning**: Logistic Regression (0.61 AUC), Random Forest (0.67 AUC)
- **Visualization**: Matplotlib, Seaborn

##  Methodology

1. **Data Generation**: Created realistic dataset with 22 features including demographics, behavior, and engagement metrics
2. **Exploratory Analysis**: Analyzed 2,500 members across membership types, attendance patterns, and revenue
3. **Statistical Testing**: Conducted 4 hypothesis tests (all significant at p<0.05)
   - T-test: Active vs churned visit frequency (p=5.38e-06)
   - Chi-square: Personal trainer impact (p=5.97e-10)
   - ANOVA: Engagement by membership type (p=6.28e-35)
4. **Predictive Modeling**: Built classification models achieving 64% accuracy, 0.67 ROC-AUC
5. **Customer Segmentation**: RFM-style analysis identifying Champions, Loyal, At Risk, and Lost segments
6. **Cohort Analysis**: Tracked retention patterns across member cohorts

##  Business Impact

**Current State:**
- 1,239 churned members
- $64,961 monthly revenue lost
- $779,532 annual revenue at risk

**Potential Savings:**
- 10% churn reduction = **$81,132** saved annually
- 20% churn reduction = **$162,263** saved annually

**High-Risk Members:**
- 80 active members identified at high risk
- $43,200 annual revenue at risk from this segment alone

##  Model Performance

| Model | Accuracy | ROC-AUC | Key Insight |
|-------|----------|---------|-------------|
| Logistic Regression | 56.6% | 0.61 | Good baseline performance |
| Random Forest | 63.7% | 0.67 | Better class separation |

**Top Predictive Features:**
1. Average visits per week (17.4% importance)
2. Engagement score (13.6%)
3. Distance from gym (13.1%)
4. Months as member (9.9%)
5. Age (9.7%)


# Install dependencies
pip install -r requirements.txt

# Run the analysis
python gym_analysis.py
```

##  Project Structure
```
gym-retention-analysis/
├── gym_analysis.py              # Main analysis script (comprehensive)
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
└── images/
    └── gym_comprehensive_analysis.png  # 12 visualizations
```

##  Key Recommendations

**Immediate Actions (0-30 days):**
- Contact 80 high-risk active members
- Implement automated alerts for 2+ week absences
- Launch "First 90 Days Success Program"

**Pricing Strategy (30-90 days):**
- Incentivize 6+ month contracts (67.9% → 45.1% churn reduction)
- Bundle personal training with premium tiers
- Test distance-based pricing for remote members

**Long-term Programs:**
- Deploy predictive model for monthly member scoring
- Create milestone reward system (25, 50, 100 visits)
- Implement proactive complaint resolution

##  Skills Demonstrated

- **Data Analysis**: EDA, statistical inference, hypothesis testing
- **Machine Learning**: Classification algorithms, feature engineering, model evaluation
- **Business Analytics**: Customer segmentation, cohort analysis, financial modeling
- **Programming**: Python (Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn)
- **Communication**: Translating technical findings into business strategy

##  Contact

**Your Name**  
Contact: arbabk7071.email@example.com
www.linkedin.com/in/arbab-khan-255a77344
