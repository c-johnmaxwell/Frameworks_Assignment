# CORD-19 Data Analysis - Jupyter Notebook
# This notebook demonstrates the complete data analysis workflow

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

print("CORD-19 Data Analysis - Complete Workflow")
print("=" * 50)

# ============================================================================
# PART 1: DATA LOADING AND BASIC EXPLORATION
# ============================================================================

print("\n1. DATA LOADING AND BASIC EXPLORATION")
print("-" * 40)

def load_cord19_data():
    """
    Load CORD-19 metadata. In real implementation, use:
    df = pd.read_csv('metadata.csv')
    
    For this demo, we'll create sample data
    """
    # Sample data creation (replace with actual data loading)
    np.random.seed(42)
    
    journals = ['Nature', 'Science', 'Cell', 'The Lancet', 'NEJM', 'PLOS ONE', 
                'medRxiv', 'bioRxiv', 'BMC Medicine', 'Journal of Virology',
                'Proceedings of the National Academy of Sciences', 'Nature Medicine']
    
    sources = ['PMC', 'medRxiv', 'bioRxiv', 'Elsevier', 'WHO', 'ArXiv']
    
    covid_terms = ['COVID-19', 'SARS-CoV-2', 'coronavirus', 'pandemic', 'vaccine', 
                   'treatment', 'symptoms', 'transmission', 'immunity', 'variants',
                   'epidemiology', 'public health', 'clinical trial', 'therapeutics']
    
    n_papers = 10000
    data = []
    
    for i in range(n_papers):
        # Generate publication date with realistic distribution
        year_probs = [0.05, 0.35, 0.45, 0.15]  # 2019, 2020, 2021, 2022
        year = np.random.choice([2019, 2020, 2021, 2022], p=year_probs)
        month = np.random.randint(1, 13)
        day = np.random.randint(1, 29)
        pub_date = f"{year}-{month:02d}-{day:02d}"
        
        # Generate realistic titles
        covid_term = np.random.choice(covid_terms)
        title_templates = [
            f"Clinical outcomes of {covid_term} patients: a retrospective study",
            f"Impact of {covid_term} on healthcare systems worldwide",
            f"Effectiveness of interventions against {covid_term} transmission",
            f"Molecular analysis of {covid_term} genetic variants",
            f"Public health response to {covid_term} outbreak"
        ]
        title = np.random.choice(title_templates)
        
        # Generate abstract
        abstract = f"Background: This study examines {covid_term.lower()} and its clinical manifestations. " \
                  f"Methods: We analyzed patient data and clinical outcomes. " \
                  f"Results: Our findings show significant correlations with {covid_term.lower()} severity. " \
                  f"Conclusion: These results have important implications for treatment protocols."
        
        record = {
            'paper_id': f'paper_{i:06d}',
            'title': title,
            'abstract': abstract,
            'publish_time': pub_date,
            'journal': np.random.choice(journals),
            'source_x': np.random.choice(sources),
            'authors': f"Smith, J.; Johnson, A.; Brown, M.",
            'doi': f"10.1000/example.{i}",
            'url': f"https://example.com/paper_{i}"
        }
        
        # Add some missing values to simulate real data
        if np.random.random() < 0.08:  # 8% missing abstracts
            record['abstract'] = None
        if np.random.random() < 0.03:  # 3% missing journals
            record['journal'] = None
        if np.random.random() < 0.15:  # 15% missing DOIs
            record['doi'] = None
            
        data.append(record)
    
    return pd.DataFrame(data)

# Load the data
print("Loading CORD-19 dataset...")
df = load_cord19_data()
print(f"✓ Loaded {len(df):,} papers")

# Basic data exploration
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nBasic statistics:")
print(df.describe(include='all'))

# ============================================================================
# PART 2: DATA CLEANING AND PREPARATION
# ============================================================================

print("\n2. DATA CLEANING AND PREPARATION")
print("-" * 40)

def clean_cord19_data(df):
    """Clean and prepare the CORD-19 dataset"""
    df_clean = df.copy()
    
    # Convert publish_time to datetime
    print("Converting date columns...")
    df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
    df_clean['year'] = df_clean['publish_time'].dt.year
    df_clean['month'] = df_clean['publish_time'].dt.month
    
    # Handle missing values
    print("Handling missing values...")
    missing_before = df_clean.isnull().sum().sum()
    
    # Fill missing journals with 'Unknown'
    df_clean['journal'].fillna('Unknown', inplace=True)
    
    # Fill missing abstracts
    df_clean['abstract'].fillna('No abstract available', inplace=True)
    
    # Calculate abstract word count
    print("Calculating abstract statistics...")
    df_clean['abstract_word_count'] = df_clean['abstract'].apply(
        lambda x: len(str(x).split()) if pd.notna(x) else 0
    )
    
    # Extract title word count
    df_clean['title_word_count'] = df_clean['title'].apply(
        lambda x: len(str(x).split()) if pd.notna(x) else 0
    )
    
    missing_after = df_clean.isnull().sum().sum()
    print(f"✓ Reduced missing values from {missing_before:,} to {missing_after:,}")
    
    return df_clean

# Clean the data
df_clean = clean_cord19_data(df)

print("\nMissing values after cleaning:")
missing_summary = df_clean.isnull().sum()
print(missing_summary[missing_summary > 0])

print(f"\nCleaned dataset shape: {df_clean.shape}")
print(f"Date range: {df_clean['year'].min():.0f} - {df_clean['year'].max():.0f}")

# ============================================================================
# PART 3: DATA ANALYSIS AND VISUALIZATION
# ============================================================================

print("\n3. DATA ANALYSIS AND VISUALIZATION")
print("-" * 40)

# Analysis 1: Publications over time
print("\nAnalyzing publication trends over time...")

plt.figure(figsize=(15, 10))

# Subplot 1: Publications by year
plt.subplot(2, 2, 1)
year_counts = df_clean['year'].value_counts().sort_index()
plt.bar(year_counts.index, year_counts.values, color='steelblue', alpha=0.7)
plt.title('Publications by Year', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Number of Publications')
plt.grid(axis='y', alpha=0.3)

# Add value labels on bars
for i, v in enumerate(year_counts.values):
    plt.text(year_counts.index[i], v + 0.01 * max(year_counts.values), 
             str(v), ha='center', va='bottom')

# Subplot 2: Top journals
plt.subplot(2, 2, 2)
top_journals = df_clean['journal'].value_counts().head(10)
plt.barh(range(len(top_journals)), top_journals.values, color='coral')
plt.yticks(range(len(top_journals)), top_journals.index)
plt.title('Top 10 Journals by Publication Count', fontsize=14, fontweight='bold')
plt.xlabel('Number of Publications')
plt.grid(axis='x', alpha=0.3)

# Subplot 3: Source distribution
plt.subplot(2, 2, 3)
source_counts = df_clean['source_x'].value_counts()
plt.pie(source_counts.values, labels=source_counts.index, autopct='%1.1f%%',
        startangle=90)
plt.title('Papers by Source', fontsize=14, fontweight='bold')

# Subplot 4: Abstract length distribution
plt.subplot(2, 2, 4)
plt.hist(df_clean['abstract_word_count'], bins=50, color='lightgreen', 
         alpha=0.7, edgecolor='black')
plt.title('Distribution of Abstract Lengths', fontsize=14, fontweight='bold')
plt.xlabel('Abstract Word Count')
plt.ylabel('Number of Papers')
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()

# Analysis 2: Text analysis
print("\nPerforming text analysis...")

def extract_keywords_from_titles(titles, top_n=20):
    """Extract most frequent words from titles"""
    # Common stop words to exclude
    stop_words = {'and', 'the', 'of', 'in', 'to', 'for', 'with', 'on', 'at', 
                  'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been', 'be',
                  'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                  'could', 'should', 'may', 'might', 'can', 'must', 'shall',
                  'this', 'that', 'these', 'those', 'they', 'them', 'their',
                  'there', 'where', 'when', 'what', 'how', 'why', 'who', 'which'}
    
    words = []
    for title in titles:
        if pd.notna(title):
            # Clean and split title
            clean_title = re.sub(r'[^\w\s]', '', title.lower())
            title_words = [word for word in clean_title.split() 
                          if len(word) > 3 and word not in stop_words]
            words.extend(title_words)
    
    word_freq = Counter(words)
    return word_freq.most_common(top_n)

# Get top keywords
top_keywords = extract_keywords_from_titles(df_clean['title'])
keywords_df = pd.DataFrame(top_keywords, columns=['Keyword', 'Frequency'])

print(f"Top 10 keywords in titles:")
for keyword, freq in top_keywords[:10]:
    print(f"  {keyword}: {freq}")

# Visualize keywords
plt.figure(figsize=(12, 8))
plt.barh(range(len(keywords_df)), keywords_df['Frequency'], color='skyblue')
plt.yticks(range(len(keywords_df)), keywords_df['Keyword'])
plt.title('Most Frequent Keywords in Paper Titles', fontsize=16, fontweight='bold')
plt.xlabel('Frequency')
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.show()

# Analysis 3: Correlation analysis
print("\nPerforming correlation analysis...")

# Create correlation matrix for numerical variables
numerical_cols = ['year', 'month', 'abstract_word_count', 'title_word_count']
correlation_matrix = df_clean[numerical_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=0.5)
plt.title('Correlation Matrix of Numerical Variables', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# Analysis 4: Time series analysis
print("\nAnalyzing publication patterns over time...")

# Monthly publication trends
monthly_data = df_clean.groupby(['year', 'month']).size().reset_index(name='count')
monthly_data['date'] = pd.to_datetime(monthly_data[['year', 'month']].assign(day=1))

plt.figure(figsize=(15, 6))
plt.plot(monthly_data['date'], monthly_data['count'], marker='o', linewidth=2)
plt.title('Monthly Publication Trends', fontsize=16, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Number of Publications')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ============================================================================
# PART 4: ADVANCED ANALYSIS
# ============================================================================

print("\n4. ADVANCED ANALYSIS")
print("-" * 40)

# Analysis: Journal impact and productivity
print("\nAnalyzing journal productivity and characteristics...")

journal_stats = df_clean.groupby('journal').agg({
    'paper_id': 'count',
    'abstract_word_count': ['mean', 'std'],
    'title_word_count': 'mean'
}).round(2)

journal_stats.columns = ['Paper_Count', 'Avg_Abstract_Length', 'Std_Abstract_Length', 'Avg_Title_Length']
journal_stats = journal_stats.sort_values('Paper_Count', ascending=False)

print("Top 10 most productive journals:")
print(journal_stats.head(10))

# Visualize journal statistics
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Top journals by paper count
top_10_journals = journal_stats.head(10)
ax1.barh(range(len(top_10_journals)), top_10_journals['Paper_Count'], color='lightcoral')
ax1.set_yticks(range(len(top_10_journals)))
ax1.set_yticklabels(top_10_journals.index)
ax1.set_title('Top 10 Journals by Paper Count', fontweight='bold')
ax1.set_xlabel('Number of Papers')
ax1.grid(axis='x', alpha=0.3)

# Abstract length vs paper count
ax2.scatter(journal_stats['Paper_Count'], journal_stats['Avg_Abstract_Length'], 
           alpha=0.6, color='steelblue')
ax2.set_title('Journal Paper Count vs Average Abstract Length', fontweight='bold')
ax2.set_xlabel('Number of Papers')
ax2.set_ylabel('Average Abstract Length')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Analysis: Seasonal patterns
print("\nAnalyzing seasonal publication patterns...")

seasonal_data = df_clean.groupby('month')['paper_id'].count()
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

plt.figure(figsize=(12, 6))
plt.bar(range(1, 13), seasonal_data.values, color='lightgreen', alpha=0.7)
plt.title('Seasonal Publication Patterns', fontsize=16, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Number of Publications')
plt.xticks(range(1, 13), month_names)
plt.grid(axis='y', alpha=0.3)

# Add trend line
z = np.polyfit(range(1, 13), seasonal_data.values, 1)
p = np.poly1d(z)
plt.plot(range(1, 13), p(range(1, 13)), "r--", alpha=0.8, linewidth=2)

plt.tight_layout()
plt.show()

print(f"Peak publication month: {month_names[seasonal_data.idxmax()-1]}")
print(f"Lowest publication month: {month_names[seasonal_data.idxmin()-1]}")

# ============================================================================
# PART 5: SUMMARY STATISTICS AND INSIGHTS
# ============================================================================

print("\n5. SUMMARY STATISTICS AND KEY INSIGHTS")
print("-" * 40)

def generate_summary_report(df):
    """Generate comprehensive summary report"""
    
    report = {
        'dataset_overview': {
            'total_papers': len(df),
            'date_range': f"{df['year'].min():.0f} - {df['year'].max():.0f}",
            'unique_journals': df['journal'].nunique(),
            'unique_sources': df['source_x'].nunique()
        },
        
        'publication_trends': {
            'peak_year': df['year'].value_counts().index[0],
            'peak_year_count': df['year'].value_counts().iloc[0],
            'avg_papers_per_year': df['year'].value_counts().mean(),
            'growth_trend': 'Increasing' if df['year'].corr(df.groupby('year').cumcount()) > 0 else 'Decreasing'
        },
        
        'content_analysis': {
            'avg_abstract_length': df['abstract_word_count'].mean(),
            'median_abstract_length': df['abstract_word_count'].median(),
            'avg_title_length': df['title_word_count'].mean(),
            'papers_without_abstracts': (df['abstract_word_count'] == 0).sum()
        },
        
        'journal_analysis': {
            'most_productive_journal': df['journal'].value_counts().index[0],
            'most_productive_count': df['journal'].value_counts().iloc[0],
            'journal_concentration': (df['journal'].value_counts().iloc[0] / len(df)) * 100
        },
        
        'data_quality': {
            'missing_abstracts': df['abstract'].isnull().sum(),
            'missing_journals': df['journal'].isnull().sum(),
            'missing_dates': df['publish_time'].isnull().sum(),
            'completeness_score': ((len(df) * len(df.columns) - df.isnull().sum().sum()) / 
                                 (len(df) * len(df.columns))) * 100
        }
    }
    
    return report

# Generate comprehensive report
summary_report = generate_summary_report(df_clean)

print("📊 COMPREHENSIVE ANALYSIS REPORT")
print("=" * 50)

print(f"\n🔢 DATASET OVERVIEW:")
for key, value in summary_report['dataset_overview'].items():
    if isinstance(value, (int, float)):
        print(f"  • {key.replace('_', ' ').title()}: {value:,}")
    else:
        print(f"  • {key.replace('_', ' ').title()}: {value}")

print(f"\n📈 PUBLICATION TRENDS:")
for key, value in summary_report['publication_trends'].items():
    if isinstance(value, (int, float)):
        print(f"  • {key.replace('_', ' ').title()}: {value:,.1f}")
    else:
        print(f"  • {key.replace('_', ' ').title()}: {value}")

print(f"\n📝 CONTENT ANALYSIS:")
for key, value in summary_report['content_analysis'].items():
    if isinstance(value, (int, float)):
        print(f"  • {key.replace('_', ' ').title()}: {value:,.1f}")
    else:
        print(f"  • {key.replace('_', ' ').title()}: {value}")

print(f"\n📚 JOURNAL ANALYSIS:")
for key, value in summary_report['journal_analysis'].items():
    if isinstance(value, (int, float)) and key != 'most_productive_journal':
        if 'percentage' in key or 'concentration' in key:
            print(f"  • {key.replace('_', ' ').title()}: {value:.1f}%")
        else:
            print(f"  • {key.replace('_', ' ').title()}: {value:,}")
    else:
        print(f"  • {key.replace('_', ' ').title()}: {value}")

print(f"\n✅ DATA QUALITY:")
for key, value in summary_report['data_quality'].items():
    if isinstance(value, (int, float)):
        if 'score' in key:
            print(f"  • {key.replace('_', ' ').title()}: {value:.1f}%")
        else:
            print(f"  • {key.replace('_', ' ').title()}: {value:,}")
    else:
        print(f"  • {key.replace('_', ' ').title()}: {value}")

# Key insights and recommendations
print(f"\n💡 KEY INSIGHTS AND RECOMMENDATIONS:")
print("-" * 40)

insights = [
    f"The dataset contains {len(df_clean):,} COVID-19 research papers spanning {df_clean['year'].max() - df_clean['year'].min():.0f} years",
    f"Research peaked in {summary_report['publication_trends']['peak_year']:.0f} with {summary_report['publication_trends']['peak_year_count']:,} publications",
    f"The most productive journal is '{summary_report['journal_analysis']['most_productive_journal']}' with {summary_report['journal_analysis']['journal_concentration']:.1f}% of all papers",
    f"Average abstract length is {summary_report['content_analysis']['avg_abstract_length']:.0f} words, indicating detailed research documentation",
    f"Data completeness score is {summary_report['data_quality']['completeness_score']:.1f}%, showing high data quality"
]

for i, insight in enumerate(insights, 1):
    print(f"{i}. {insight}")

recommendations = [
    "Focus on high-impact journals for literature reviews",
    "Consider temporal trends when analyzing research evolution",
    "Pay attention to abstract quality as an indicator of research depth",
    "Monitor publication patterns for emerging research areas",
    "Use data quality metrics to validate analysis results"
]

print(f"\n🎯 RECOMMENDATIONS FOR FURTHER ANALYSIS:")
for i, rec in enumerate(recommendations, 1):
    print(f"{i}. {rec}")

print("\n" + "="*50)
print("Analysis completed successfully! ✓")
print("Ready for Streamlit application deployment.")
print("="*50)
