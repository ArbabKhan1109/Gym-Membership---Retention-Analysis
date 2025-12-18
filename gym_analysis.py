"""
GYM MEMBERSHIP & RETENTION ANALYSIS - Professional Portfolio Project
================================================================================
Comprehensive business intelligence analysis demonstrating:
- Advanced EDA and statistical analysis
- Predictive modeling (Random Forest, Logistic Regression)
- Cohort analysis and customer segmentation
- Business metrics and financial impact assessment
- Professional visualizations and actionable recommendations
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind, f_oneway
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)

print("="*100)
print(" "*30 + "GYM MEMBERSHIP & RETENTION ANALYSIS")
print(" "*32 + "Professional Portfolio Project")
print("="*100)

# ============================================================================
# 1. DATA GENERATION & PREPARATION
# ============================================================================
print("\n" + "="*100)
print("SECTION 1: DATA GENERATION & PREPARATION")
print("="*100)

np.random.seed(42)
n_members = 2500

# Generate comprehensive dataset
age = np.random.normal(35, 12, n_members).astype(int).clip(18, 75)
gender = np.random.choice(['M', 'F'], n_members, p=[0.48, 0.52])
membership_type = np.random.choice(['Basic', 'Standard', 'Premium', 'VIP'], 
                                   n_members, p=[0.40, 0.30, 0.20, 0.10])

# Temporal data
join_dates = pd.date_range(end='2024-12-01', periods=n_members, freq='-12H')
months_member = ((pd.Timestamp('2024-12-01') - join_dates).days / 30).astype(int)

# Behavioral features with realistic correlations
base_visits = np.random.gamma(2, 1.5, n_members)
age_factor = 1 - (np.abs(age - 35) / 100)
membership_boost = {'Basic': 0, 'Standard': 0.5, 'Premium': 1.0, 'VIP': 1.5}
avg_visits_per_week = (base_visits * age_factor + 
                       [membership_boost[m] for m in membership_type]).clip(0, 7)

distance_from_gym = np.random.exponential(5, n_members).clip(0.5, 30)
contract_length = np.random.choice([1, 6, 12, 24], n_members, p=[0.15, 0.25, 0.45, 0.15])
personal_trainer = np.random.choice([0, 1], n_members, p=[0.65, 0.35])
group_classes_per_month = np.random.poisson(3, n_members)
referred_by_friend = np.random.choice([0, 1], n_members, p=[0.70, 0.30])
peak_hour_user = np.random.choice([0, 1], n_members, p=[0.40, 0.60])
complaints_filed = np.random.poisson(0.3, n_members)
equipment_usage_variety = np.random.randint(1, 15, n_members)

# Create DataFrame
df = pd.DataFrame({
    'member_id': range(1, n_members + 1),
    'join_date': join_dates,
    'age': age,
    'gender': gender,
    'membership_type': membership_type,
    'months_member': months_member,
    'contract_length': contract_length,
    'avg_visits_per_week': avg_visits_per_week,
    'distance_from_gym': distance_from_gym,
    'personal_trainer': personal_trainer,
    'group_classes_per_month': group_classes_per_month,
    'referred_by_friend': referred_by_friend,
    'peak_hour_user': peak_hour_user,
    'complaints_filed': complaints_filed,
    'equipment_usage_variety': equipment_usage_variety,
})

# Calculate engagement score
df['engagement_score'] = (
    df['avg_visits_per_week'] * 2 +
    df['group_classes_per_month'] * 0.5 +
    df['equipment_usage_variety'] * 0.3 +
    df['personal_trainer'] * 3
).round(2)

# Complex churn model
churn_logit = (
    -2.5 +
    (df['avg_visits_per_week'] < 1) * 2.0 +
    (df['distance_from_gym'] > 10) * 0.8 +
    (df['personal_trainer'] == 0) * 0.7 +
    (df['months_member'] < 3) * 1.2 +
    (df['contract_length'] == 1) * 0.9 +
    (df['complaints_filed'] > 1) * 1.5 +
    (df['referred_by_friend'] == 0) * 0.4 +
    (df['group_classes_per_month'] < 2) * 0.6 +
    np.random.normal(0, 0.5, n_members)
)
churn_prob = 1 / (1 + np.exp(-churn_logit))
df['churned'] = (np.random.random(n_members) < churn_prob).astype(int)

# Financial data
membership_fees = {'Basic': 29, 'Standard': 49, 'Premium': 79, 'VIP': 129}
df['monthly_fee'] = df['membership_type'].map(membership_fees)
df['total_revenue'] = df['monthly_fee'] * df['months_member']
df['avg_monthly_spend'] = df['monthly_fee'] + (df['personal_trainer'] * 50) + np.random.uniform(0, 20, n_members)

# Cohort analysis preparation
df['join_month'] = df['join_date'].dt.to_period('M')
df['cohort'] = df['join_month'].astype(str)

print(f"✓ Dataset created: {len(df):,} members")
print(f"✓ Features: {df.shape[1]} columns")
print(f"✓ Date range: {df['join_date'].min().date()} to {df['join_date'].max().date()}")
print(f"✓ Churn rate: {df['churned'].mean()*100:.2f}%")

# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================================
print("\n" + "="*100)
print("SECTION 2: EXPLORATORY DATA ANALYSIS")
print("="*100)

print("\n📊 DATASET SUMMARY")
print("-"*100)
print(df.describe().round(2))

print("\n📊 CATEGORICAL VARIABLES DISTRIBUTION")
print("-"*100)
categorical_cols = ['membership_type', 'gender', 'contract_length', 'personal_trainer', 
                    'referred_by_friend', 'peak_hour_user']
for col in categorical_cols:
    print(f"\n{col.upper()}:")
    print(df[col].value_counts())

print("\n💰 REVENUE ANALYSIS")
print("-"*100)
print(f"Total Revenue Generated: ${df['total_revenue'].sum():,.2f}")
print(f"Average Member Lifetime Value: ${df['total_revenue'].mean():,.2f}")
print(f"Monthly Recurring Revenue (Active): ${df[df['churned']==0]['monthly_fee'].sum():,.2f}")
print(f"Lost Monthly Revenue (Churned): ${df[df['churned']==1]['monthly_fee'].sum():,.2f}")

# ============================================================================
# 3. CHURN ANALYSIS BY SEGMENTS
# ============================================================================
print("\n" + "="*100)
print("SECTION 3: CHURN ANALYSIS BY SEGMENTS")
print("="*100)

segments = {
    'Membership Type': 'membership_type',
    'Gender': 'gender',
    'Contract Length': 'contract_length',
    'Personal Trainer': 'personal_trainer',
    'Referred by Friend': 'referred_by_friend',
    'Peak Hour User': 'peak_hour_user'
}

for segment_name, column in segments.items():
    print(f"\n🎯 {segment_name.upper()}")
    print("-"*100)
    analysis = df.groupby(column).agg({
        'churned': ['sum', 'count', 'mean'],
        'total_revenue': 'sum',
        'avg_visits_per_week': 'mean'
    }).round(3)
    analysis.columns = ['Churned_Count', 'Total_Members', 'Churn_Rate', 
                        'Total_Revenue', 'Avg_Visits_Week']
    analysis['Churn_Rate'] = analysis['Churn_Rate'] * 100
    print(analysis)

# Attendance-based segmentation
print("\n🏋️ ATTENDANCE-BASED SEGMENTATION")
print("-"*100)
df['attendance_segment'] = pd.cut(df['avg_visits_per_week'], 
                                   bins=[0, 1, 2, 3, 7],
                                   labels=['Rare (<1/wk)', 'Low (1-2/wk)', 
                                          'Medium (2-3/wk)', 'High (3+/wk)'])
attendance_analysis = df.groupby('attendance_segment').agg({
    'churned': ['count', 'sum', 'mean'],
    'total_revenue': 'sum'
}).round(3)
attendance_analysis.columns = ['Count', 'Churned', 'Churn_Rate', 'Revenue']
attendance_analysis['Churn_Rate'] *= 100
print(attendance_analysis)

# ============================================================================
# 4. STATISTICAL HYPOTHESIS TESTING
# ============================================================================
print("\n" + "="*100)
print("SECTION 4: STATISTICAL HYPOTHESIS TESTING")
print("="*100)

# Test 1: T-test for visits
print("\n📊 TEST 1: Independent T-Test (Visits per Week)")
print("-"*100)
active_visits = df[df['churned'] == 0]['avg_visits_per_week']
churned_visits = df[df['churned'] == 1]['avg_visits_per_week']
t_stat, p_val = ttest_ind(active_visits, churned_visits)
print(f"Active Members: μ = {active_visits.mean():.3f}, σ = {active_visits.std():.3f}")
print(f"Churned Members: μ = {churned_visits.mean():.3f}, σ = {churned_visits.std():.3f}")
print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_val:.4e}")
print(f"Result: {'SIGNIFICANT (reject H0)' if p_val < 0.05 else 'NOT SIGNIFICANT'}")
print(f"Interpretation: Active members visit significantly {'more' if t_stat > 0 else 'less'} than churned members")

# Test 2: Chi-square for trainer
print("\n📊 TEST 2: Chi-Square Test (Personal Trainer vs Churn)")
print("-"*100)
contingency = pd.crosstab(df['personal_trainer'], df['churned'])
chi2, p_val, dof, expected = chi2_contingency(contingency)
print(f"Contingency Table:")
print(contingency)
print(f"\nChi-square: {chi2:.4f}")
print(f"Degrees of freedom: {dof}")
print(f"P-value: {p_val:.4e}")
print(f"Result: {'SIGNIFICANT (reject H0)' if p_val < 0.05 else 'NOT SIGNIFICANT'}")

# Test 3: ANOVA for membership type
print("\n📊 TEST 3: One-Way ANOVA (Membership Type vs Engagement Score)")
print("-"*100)
groups = [df[df['membership_type'] == mt]['engagement_score'].values 
          for mt in df['membership_type'].unique()]
f_stat, p_val = f_oneway(*groups)
print(f"F-statistic: {f_stat:.4f}")
print(f"P-value: {p_val:.4e}")
print(f"Result: {'SIGNIFICANT (reject H0)' if p_val < 0.05 else 'NOT SIGNIFICANT'}")
print(f"Interpretation: Engagement scores differ significantly across membership types")

# Test 4: Correlation analysis
print("\n📊 TEST 4: Correlation Analysis")
print("-"*100)
numeric_features = ['age', 'avg_visits_per_week', 'distance_from_gym', 
                    'months_member', 'engagement_score', 'equipment_usage_variety',
                    'group_classes_per_month', 'complaints_filed']
correlations = df[numeric_features + ['churned']].corr()['churned'].drop('churned').sort_values()
print("Correlation with Churn:")
for feature, corr_val in correlations.items():
    sig = "***" if abs(corr_val) > 0.3 else "**" if abs(corr_val) > 0.2 else "*" if abs(corr_val) > 0.1 else ""
    print(f"  {feature:30s}: {corr_val:7.4f} {sig}")

# ============================================================================
# 5. COHORT ANALYSIS
# ============================================================================
print("\n" + "="*100)
print("SECTION 5: COHORT ANALYSIS")
print("="*100)

# Simplified cohort analysis
cohort_data = df.groupby('cohort').agg({
    'member_id': 'count',
    'churned': 'sum',
    'avg_visits_per_week': 'mean',
    'total_revenue': 'sum'
}).round(2)
cohort_data.columns = ['New_Members', 'Churned', 'Avg_Visits', 'Revenue']
cohort_data['Churn_Rate'] = (cohort_data['Churned'] / cohort_data['New_Members'] * 100).round(2)
cohort_data['Retention_Rate'] = (100 - cohort_data['Churn_Rate']).round(2)

print("\n📅 COHORT PERFORMANCE (Last 10 cohorts)")
print("-"*100)
print(cohort_data.tail(10))

# ============================================================================
# 6. PREDICTIVE MODELING
# ============================================================================
print("\n" + "="*100)
print("SECTION 6: PREDICTIVE MODELING")
print("="*100)

# Prepare features
feature_cols = ['age', 'months_member', 'contract_length', 'avg_visits_per_week',
                'distance_from_gym', 'personal_trainer', 'group_classes_per_month',
                'referred_by_friend', 'peak_hour_user', 'complaints_filed',
                'equipment_usage_variety', 'engagement_score']

X = df[feature_cols].copy()
y = df['churned'].copy()

# Add membership type dummies
membership_dummies = pd.get_dummies(df['membership_type'], prefix='membership')
X = pd.concat([X, membership_dummies], axis=1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, 
                                                      random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n🤖 MODEL 1: Logistic Regression")
print("-"*100)
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_pred_proba = lr_model.predict_proba(X_test_scaled)[:, 1]

print(f"Training Accuracy: {lr_model.score(X_train_scaled, y_train):.4f}")
print(f"Testing Accuracy: {lr_model.score(X_test_scaled, y_test):.4f}")
print(f"ROC-AUC Score: {roc_auc_score(y_test, lr_pred_proba):.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, lr_pred, target_names=['Active', 'Churned']))

print("\n🌲 MODEL 2: Random Forest Classifier")
print("-"*100)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_pred_proba = rf_model.predict_proba(X_test)[:, 1]

print(f"Training Accuracy: {rf_model.score(X_train, y_train):.4f}")
print(f"Testing Accuracy: {rf_model.score(X_test, y_test):.4f}")
print(f"ROC-AUC Score: {roc_auc_score(y_test, rf_pred_proba):.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, rf_pred, target_names=['Active', 'Churned']))

# Feature importance
print("\n📊 TOP 10 FEATURE IMPORTANCES (Random Forest)")
print("-"*100)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False).head(10)
for idx, row in feature_importance.iterrows():
    print(f"  {row['feature']:30s}: {row['importance']:.4f}")

# ============================================================================
# 7. CUSTOMER SEGMENTATION (RFM-STYLE)
# ============================================================================
print("\n" + "="*100)
print("SECTION 7: CUSTOMER SEGMENTATION")
print("="*100)

# Create RFM-style scores
df['recency_score'] = pd.qcut(df['months_member'], q=4, labels=[4, 3, 2, 1], duplicates='drop')
df['frequency_score'] = pd.qcut(df['avg_visits_per_week'], q=4, labels=[1, 2, 3, 4], duplicates='drop')
df['monetary_score'] = pd.qcut(df['total_revenue'], q=4, labels=[1, 2, 3, 4], duplicates='drop')

df['rfm_score'] = (df['recency_score'].astype(int) + 
                   df['frequency_score'].astype(int) + 
                   df['monetary_score'].astype(int))

def segment_customers(score):
    if score >= 10:
        return 'Champions'
    elif score >= 8:
        return 'Loyal'
    elif score >= 6:
        return 'At Risk'
    else:
        return 'Lost'

df['customer_segment'] = df['rfm_score'].apply(segment_customers)

segment_analysis = df.groupby('customer_segment').agg({
    'member_id': 'count',
    'churned': ['sum', 'mean'],
    'total_revenue': 'sum',
    'avg_visits_per_week': 'mean'
}).round(3)
segment_analysis.columns = ['Count', 'Churned_Count', 'Churn_Rate', 'Revenue', 'Avg_Visits']
segment_analysis['Churn_Rate'] *= 100

print("\n🎯 CUSTOMER SEGMENTS")
print("-"*100)
print(segment_analysis)

# ============================================================================
# 8. BUSINESS IMPACT & ROI ANALYSIS
# ============================================================================
print("\n" + "="*100)
print("SECTION 8: BUSINESS IMPACT & ROI ANALYSIS")
print("="*100)

# Current state
total_churned = df['churned'].sum()
monthly_revenue_lost = df[df['churned']==1]['monthly_fee'].sum()
avg_ltv = df['total_revenue'].mean()

print(f"\n💰 CURRENT STATE")
print("-"*100)
print(f"Total Churned Members: {total_churned:,}")
print(f"Monthly Revenue Lost: ${monthly_revenue_lost:,.2f}")
print(f"Average Customer Lifetime Value: ${avg_ltv:,.2f}")
print(f"Total Revenue at Risk (Annual): ${monthly_revenue_lost * 12:,.2f}")

# Scenario analysis
print(f"\n📈 SCENARIO ANALYSIS: Retention Improvements")
print("-"*100)
scenarios = [5, 10, 15, 20]
for reduction in scenarios:
    new_churn = total_churned * (1 - reduction/100)
    saved_members = total_churned - new_churn
    monthly_saved = saved_members * df['monthly_fee'].mean()
    annual_saved = monthly_saved * 12
    print(f"  {reduction}% Churn Reduction → ${annual_saved:,.2f} annual revenue saved ({saved_members:.0f} members)")

# High-risk identification
high_risk = df[(df['churned'] == 0) & 
               ((df['avg_visits_per_week'] < 1) | 
                (df['engagement_score'] < 5) |
                (df['complaints_filed'] > 1))]

print(f"\n⚠️  HIGH-RISK ACTIVE MEMBERS")
print("-"*100)
print(f"Count: {len(high_risk):,}")
print(f"Monthly Revenue at Risk: ${high_risk['monthly_fee'].sum():,.2f}")
print(f"Annual Revenue at Risk: ${high_risk['monthly_fee'].sum() * 12:,.2f}")

# ============================================================================
# 9. VISUALIZATIONS
# ============================================================================
print("\n" + "="*100)
print("SECTION 9: GENERATING COMPREHENSIVE VISUALIZATIONS")
print("="*100)

fig = plt.figure(figsize=(20, 16))

# Plot 1: Churn by Membership Type
ax1 = plt.subplot(3, 4, 1)
churn_by_type = df.groupby('membership_type')['churned'].mean() * 100
churn_by_type.plot(kind='bar', color=sns.color_palette("husl", 4), ax=ax1)
ax1.set_title('Churn Rate by Membership Type', fontweight='bold', fontsize=12)
ax1.set_ylabel('Churn Rate (%)')
ax1.set_xlabel('')
plt.xticks(rotation=45)
for i, v in enumerate(churn_by_type):
    ax1.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')

# Plot 2: Visits Distribution
ax2 = plt.subplot(3, 4, 2)
df[df['churned']==0]['avg_visits_per_week'].hist(bins=20, alpha=0.6, label='Active', ax=ax2)
df[df['churned']==1]['avg_visits_per_week'].hist(bins=20, alpha=0.6, label='Churned', ax=ax2)
ax2.set_title('Weekly Visits Distribution', fontweight='bold', fontsize=12)
ax2.set_xlabel('Visits per Week')
ax2.set_ylabel('Frequency')
ax2.legend()

# Plot 3: Feature Importance
ax3 = plt.subplot(3, 4, 3)
top_features = feature_importance.head(8)
ax3.barh(range(len(top_features)), top_features['importance'])
ax3.set_yticks(range(len(top_features)))
ax3.set_yticklabels(top_features['feature'])
ax3.set_title('Top 8 Feature Importances', fontweight='bold', fontsize=12)
ax3.set_xlabel('Importance')

# Plot 4: ROC Curve
ax4 = plt.subplot(3, 4, 4)
fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_pred_proba)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_pred_proba)
ax4.plot(fpr_lr, tpr_lr, label=f'Logistic Reg (AUC={roc_auc_score(y_test, lr_pred_proba):.3f})')
ax4.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={roc_auc_score(y_test, rf_pred_proba):.3f})')
ax4.plot([0, 1], [0, 1], 'k--', label='Random')
ax4.set_title('ROC Curves', fontweight='bold', fontsize=12)
ax4.set_xlabel('False Positive Rate')
ax4.set_ylabel('True Positive Rate')
ax4.legend()

# Plot 5: Engagement Score by Churn
ax5 = plt.subplot(3, 4, 5)
df.boxplot(column='engagement_score', by='churned', ax=ax5)
ax5.set_title('Engagement Score by Churn Status', fontweight='bold', fontsize=12)
ax5.set_xlabel('Churned (0=Active, 1=Churned)')
plt.suptitle('')

# Plot 6: Distance Impact
ax6 = plt.subplot(3, 4, 6)
distance_bins = pd.cut(df['distance_from_gym'], bins=[0, 5, 10, 15, 30])
churn_by_distance = df.groupby(distance_bins)['churned'].mean() * 100
churn_by_distance.plot(kind='bar', color='coral', ax=ax6)
ax6.set_title('Churn Rate by Distance from Gym', fontweight='bold', fontsize=12)
ax6.set_ylabel('Churn Rate (%)')
ax6.set_xlabel('Distance (km)')
plt.xticks(rotation=45)

# Plot 7: Segment Analysis
ax7 = plt.subplot(3, 4, 7)
segment_analysis['Count'].plot(kind='bar', ax=ax7)
ax7.set_title('Members by Customer Segment', fontweight='bold', fontsize=12)
ax7.set_ylabel('Count')
ax7.set_xlabel('')
plt.xticks(rotation=45)

# Plot 8: Contract Length Impact
ax8 = plt.subplot(3, 4, 8)
contract_churn = df.groupby('contract_length')['churned'].mean() * 100
contract_churn.plot(kind='bar', color='lightblue', ax=ax8)
ax8.set_title('Churn Rate by Contract Length', fontweight='bold', fontsize=12)
ax8.set_ylabel('Churn Rate (%)')
ax8.set_xlabel('Contract Length (months)')
plt.xticks(rotation=0)

# Plot 9: Correlation Heatmap
ax9 = plt.subplot(3, 4, 9)
corr_features = ['avg_visits_per_week', 'distance_from_gym', 'engagement_score', 
                 'complaints_filed', 'churned']
corr_matrix = df[corr_features].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax9, cbar_kws={'shrink': 0.8})
ax9.set_title('Feature Correlation Matrix', fontweight='bold', fontsize=12)

# Plot 10: Trainer Impact
ax10 = plt.subplot(3, 4, 10)
trainer_data = df.groupby(['personal_trainer', 'churned']).size().unstack(fill_value=0)
trainer_data.plot(kind='bar', stacked=True, ax=ax10)
ax10.set_title('Personal Trainer Impact', fontweight='bold', fontsize=12)
ax10.set_xlabel('Has Personal Trainer')
ax10.set_ylabel('Count')
ax10.legend(['Active', 'Churned'])
plt.xticks(rotation=0)

# Plot 11: Revenue by Segment
ax11 = plt.subplot(3, 4, 11)
segment_revenue = df.groupby('customer_segment')['total_revenue'].sum() / 1000
segment_revenue.plot(kind='bar', color='gold', ax=ax11)
ax11.set_title('Total Revenue by Segment', fontweight='bold', fontsize=12)
ax11.set_ylabel('Revenue ($1000s)')
ax11.set_xlabel('')
plt.xticks(rotation=45)

# Plot 12: Confusion Matrix
ax12 = plt.subplot(3, 4, 12)
cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax12)
ax12.set_title('Confusion Matrix (Random Forest)', fontweight='bold', fontsize=12)
ax12.set_ylabel('Actual')
ax12.set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('gym_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Visualizations saved: gym_comprehensive_analysis.png")

# ============================================================================
# 10. KEY INSIGHTS & RECOMMENDATIONS
# ============================================================================
print("\n" + "="*100)
print("SECTION 10: KEY INSIGHTS & STRATEGIC RECOMMENDATIONS")
print("="*100)

print("\n🔍 KEY FINDINGS:")
print("-"*100)
findings = [
    f"1. ATTENDANCE CRITICAL: Members with <1 visit/week have {df[df['avg_visits_per_week']<1]['churned'].mean()*100:.1f}% churn vs {df[df['avg_visits_per_week']>=3]['churned'].mean()*100:.1f}% for 3+ visits",
    f"2. TRAINER IMPACT: Personal trainers reduce churn by {(df[df['personal_trainer']==0]['churned'].mean() - df[df['personal_trainer']==1]['churned'].mean())*100:.1f} percentage points",
    f"3. CONTRACT LENGTH: Month-to-month contracts have {df[df['contract_length']==1]['churned'].mean()*100:.1f}% churn vs {df[df['contract_length']==12]['churned'].mean()*100:.1f}% for 12-month",
    f"4. DISTANCE MATTERS: Members >10km away have {df[df['distance_from_gym']>10]['churned'].mean()*100:.1f}% churn vs {df[df['distance_from_gym']<=5]['churned'].mean()*100:.1f}% for <5km",
    f"5. EARLY WARNING: First 3 months are critical - {df[df['months_member']<3]['churned'].mean()*100:.1f}% churn rate",
    f"6. ENGAGEMENT CORRELATION: Strong negative correlation ({correlations['engagement_score']:.3f}) between engagement and churn",
    f"7. COMPLAINT RISK: Members with 2+ complaints have {df[df['complaints_filed']>=2]['churned'].mean()*100:.1f}% churn rate",
    f"8. MODEL PERFORMANCE: Random Forest achieves {roc_auc_score(y_test, rf_pred_proba):.3f} ROC-AUC for churn prediction"
]
for finding in findings:
    print(f"   {finding}")

print("\n💡 STRATEGIC RECOMMENDATIONS:")
print("-"*100)
recommendations = [
    "\n1️⃣  IMMEDIATE INTERVENTIONS (0-30 days):",
    "   • Flag & contact {0} high-risk active members immediately".format(len(high_risk)),
    "   • Implement automated alerts for members missing 2+ consecutive weeks",
    "   • Launch 'First 90 Days Success Program' for new members",
    "   • Offer complimentary personal training session to low-attendance members",
    "",
    "2️⃣  PRODUCT & PRICING OPTIMIZATION (30-90 days):",
    "   • Incentivize 6+ month contracts (reduce month-to-month churn)",
    "   • Bundle personal training with Premium/VIP memberships",
    "   • Create distance-based pricing or partner with ride-sharing for remote members",
    "   • Develop Basic→Standard upgrade path with trial period",
    "",
    "3️⃣  ENGAGEMENT & RETENTION PROGRAMS (90-180 days):",
    "   • Implement buddy/referral program (referred members show lower churn)",
    "   • Create milestone rewards (25, 50, 100 visits)",
    "   • Develop beginner group classes to boost early engagement",
    "   • Launch equipment diversity challenge to increase usage variety",
    "",
    "4️⃣  OPERATIONAL IMPROVEMENTS (Ongoing):",
    "   • Deploy predictive model to score all members monthly",
    "   • Create dedicated retention team for Champions & Loyal segments",
    "   • Implement proactive complaint resolution (2+ complaints = critical)",
    "   • Expand peak hour capacity to accommodate growing demand",
    "",
    "5️⃣  FINANCIAL PROJECTIONS:",
    f"   • 10% churn reduction = ${monthly_revenue_lost * 0.10 * 12:,.2f} annual revenue saved",
    f"   • 20% churn reduction = ${monthly_revenue_lost * 0.20 * 12:,.2f} annual revenue saved",
    "   • Focus retention efforts on High-Risk Active segment first (highest ROI)",
]

for rec in recommendations:
    print(rec)

print("\n📋 PRIORITY ACTION ITEMS:")
print("-"*100)
priority_actions = [
    "☐ Deploy churn prediction model to production",
    "☐ Create automated weekly reports on at-risk members",
    "☐ Design & launch First 90 Days onboarding program",
    "☐ Implement personal trainer incentive for Basic members",
    "☐ A/B test contract length discounting strategy",
    "☐ Establish retention KPIs and monthly tracking dashboard",
    "☐ Train staff on early warning signs and intervention protocols"
]
for action in priority_actions:
    print(f"   {action}")

print("\n" + "="*100)
print("ANALYSIS COMPLETE - COMPREHENSIVE PORTFOLIO PROJECT")
print("="*100)
print("\n📊 Deliverables:")
print("   ✓ 2,500 member dataset with 15+ features")
print("   ✓ Statistical hypothesis testing (4 tests)")
print("   ✓ Predictive models (Logistic Regression + Random Forest)")
print("   ✓ Customer segmentation analysis")
print("   ✓ Cohort analysis")
print("   ✓ 12 professional visualizations")
print("   ✓ Business impact quantification")
print("   ✓ Actionable recommendations with ROI projections")
print("\n💼 Skills Demonstrated:")
print("   • Python (Pandas, NumPy, Scikit-learn)")
print("   • Statistical Analysis (T-tests, Chi-square, ANOVA, Correlation)")
print("   • Machine Learning (Classification, Feature Engineering)")
print("   • Data Visualization (Matplotlib, Seaborn)")
print("   • Business Intelligence & Strategy")
print("   • Storytelling with Data")
print("\n" + "="*100)