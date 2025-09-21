import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
from datetime import datetime
import numpy as np
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #333;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_sample_data():
    """
    Create sample CORD-19 data for demonstration purposes
    In real implementation, you would load from metadata.csv
    """
    np.random.seed(42)
    
    # Sample data generation
    journals = ['Nature', 'Science', 'Cell', 'The Lancet', 'NEJM', 'PLOS ONE', 
                'medRxiv', 'bioRxiv', 'BMC Medicine', 'Journal of Virology']
    
    sources = ['PMC', 'medRxiv', 'bioRxiv', 'Elsevier', 'WHO']
    
    # Generate sample titles related to COVID-19
    covid_terms = ['COVID-19', 'SARS-CoV-2', 'coronavirus', 'pandemic', 'vaccine', 
                   'treatment', 'symptoms', 'transmission', 'immunity', 'variants']
    
    n_papers = 5000
    data = []
    
    for i in range(n_papers):
        # Generate publication date (weighted towards 2020-2021)
        year = np.random.choice([2019, 2020, 2021, 2022], p=[0.1, 0.4, 0.4, 0.1])
        month = np.random.randint(1, 13)
        day = np.random.randint(1, 29)
        pub_date = f"{year}-{month:02d}-{day:02d}"
        
        # Generate title with COVID-19 terms
        covid_term = np.random.choice(covid_terms)
        title = f"Study of {covid_term} and related factors in clinical research"
        
        # Generate abstract (simplified)
        abstract = f"This study investigates {covid_term.lower()} and its implications..."
        
        # Create record
        record = {
            'paper_id': f'paper_{i}',
            'title': title,
            'abstract': abstract,
            'publish_time': pub_date,
            'journal': np.random.choice(journals),
            'source_x': np.random.choice(sources),
            'authors': f"Author {i%10 + 1}, Author {(i+1)%10 + 1}",
            'abstract_word_count': len(abstract.split()) if abstract else 0
        }
        
        # Add some missing values
        if np.random.random() < 0.1:
            record['abstract'] = None
            record['abstract_word_count'] = 0
        if np.random.random() < 0.05:
            record['journal'] = None
            
        data.append(record)
    
    return pd.DataFrame(data)

@st.cache_data
def clean_data(df):
    """Clean and prepare the data"""
    # Convert publish_time to datetime
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    
    # Extract year
    df['year'] = df['publish_time'].dt.year
    
    # Handle missing values
    df['journal'].fillna('Unknown', inplace=True)
    df['abstract'].fillna('No abstract available', inplace=True)
    
    # Calculate abstract word count if not present
    if 'abstract_word_count' not in df.columns:
        df['abstract_word_count'] = df['abstract'].apply(lambda x: len(str(x).split()) if pd.notna(x) else 0)
    
    return df

def extract_words_from_titles(titles):
    """Extract words from titles for word frequency analysis"""
    words = []
    for title in titles:
        if pd.notna(title):
            # Simple word extraction (removing common stop words)
            clean_title = re.sub(r'[^\w\s]', '', title.lower())
            title_words = [word for word in clean_title.split() 
                          if len(word) > 3 and word not in ['with', 'from', 'this', 'that', 'they', 'have', 'been', 'were', 'their']]
            words.extend(title_words)
    return words

def main():
    # Header
    st.markdown('<h1 class="main-header">🦠 CORD-19 Data Explorer</h1>', unsafe_allow_html=True)
    st.markdown("### Simple exploration of COVID-19 research papers")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a section:", [
        "📊 Overview", 
        "📈 Time Analysis", 
        "📚 Journal Analysis", 
        "💬 Text Analysis",
        "🔍 Data Explorer"
    ])
    
    # Load and clean data
    try:
        df = load_sample_data()
        df_clean = clean_data(df)
        
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Dataset Info")
        st.sidebar.info(f"Total papers: {len(df_clean):,}")
        st.sidebar.info(f"Date range: {df_clean['year'].min():.0f} - {df_clean['year'].max():.0f}")
        
        if page == "📊 Overview":
            show_overview(df_clean)
        elif page == "📈 Time Analysis":
            show_time_analysis(df_clean)
        elif page == "📚 Journal Analysis":
            show_journal_analysis(df_clean)
        elif page == "💬 Text Analysis":
            show_text_analysis(df_clean)
        elif page == "🔍 Data Explorer":
            show_data_explorer(df_clean)
            
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        st.info("Note: This demo uses sample data. In a real implementation, you would load the CORD-19 metadata.csv file.")

def show_overview(df):
    """Show overview statistics"""
    st.markdown('<h2 class="sub-header">📊 Dataset Overview</h2>', unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Papers", f"{len(df):,}")
    
    with col2:
        st.metric("Unique Journals", df['journal'].nunique())
    
    with col3:
        st.metric("Year Range", f"{df['year'].max() - df['year'].min():.0f} years")
    
    with col4:
        avg_abstract_length = df['abstract_word_count'].mean()
        st.metric("Avg Abstract Length", f"{avg_abstract_length:.0f} words")
    
    # Data quality assessment
    st.markdown("### Data Quality Assessment")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Missing Values by Column:**")
        missing_data = df.isnull().sum()
        missing_df = pd.DataFrame({
            'Column': missing_data.index,
            'Missing Count': missing_data.values,
            'Missing %': (missing_data.values / len(df)) * 100
        })
        st.dataframe(missing_df[missing_df['Missing Count'] > 0])
    
    with col2:
        st.markdown("**Data Types:**")
        dtype_df = pd.DataFrame({
            'Column': df.dtypes.index,
            'Data Type': df.dtypes.values.astype(str)
        })
        st.dataframe(dtype_df)
    
    # Sample data preview
    st.markdown("### Sample Data")
    st.dataframe(df.head(10))

def show_time_analysis(df):
    """Show time-based analysis"""
    st.markdown('<h2 class="sub-header">📈 Publication Timeline Analysis</h2>', unsafe_allow_html=True)
    
    # Year range selector
    year_min, year_max = int(df['year'].min()), int(df['year'].max())
    year_range = st.slider(
        "Select year range:",
        min_value=year_min,
        max_value=year_max,
        value=(year_min, year_max)
    )
    
    # Filter data by year range
    df_filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
    
    # Publications by year
    st.markdown("### Publications by Year")
    year_counts = df_filtered['year'].value_counts().sort_index()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(year_counts.index, year_counts.values, color='steelblue', alpha=0.7)
    ax.set_title('Number of Publications by Year', fontsize=16)
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Number of Publications', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(year_counts.values):
        ax.text(year_counts.index[i], v + 0.01 * max(year_counts.values), 
                str(v), ha='center', va='bottom')
    
    st.pyplot(fig)
    
    # Monthly distribution
    if len(df_filtered) > 0:
        st.markdown("### Monthly Publication Distribution")
        df_filtered['month'] = df_filtered['publish_time'].dt.month
        monthly_counts = df_filtered['month'].value_counts().sort_index()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        ax.plot(monthly_counts.index, monthly_counts.values, 
                marker='o', linewidth=2, markersize=8, color='coral')
        ax.set_title('Publications by Month', fontsize=16)
        ax.set_xlabel('Month', fontsize=12)
        ax.set_ylabel('Number of Publications', fontsize=12)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(months)
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)

def show_journal_analysis(df):
    """Show journal analysis"""
    st.markdown('<h2 class="sub-header">📚 Journal and Source Analysis</h2>', unsafe_allow_html=True)
    
    # Top journals
    st.markdown("### Top Publishing Journals")
    top_n = st.slider("Number of top journals to show:", 5, 20, 10)
    
    journal_counts = df['journal'].value_counts().head(top_n)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(range(len(journal_counts)), journal_counts.values, color='lightcoral')
    ax.set_yticks(range(len(journal_counts)))
    ax.set_yticklabels(journal_counts.index)
    ax.set_xlabel('Number of Publications')
    ax.set_title(f'Top {top_n} Journals by Publication Count')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width + 0.01 * max(journal_counts.values), bar.get_y() + bar.get_height()/2,
                f'{int(width)}', ha='left', va='center')
    
    st.pyplot(fig)
    
    # Source distribution
    st.markdown("### Distribution by Source")
    source_counts = df['source_x'].value_counts()
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.pie(source_counts.values, labels=source_counts.index, autopct='%1.1f%%',
               startangle=90, colors=plt.cm.Set3.colors)
        ax.set_title('Papers by Source')
        st.pyplot(fig)
    
    with col2:
        st.markdown("**Source Statistics:**")
        source_df = pd.DataFrame({
            'Source': source_counts.index,
            'Count': source_counts.values,
            'Percentage': (source_counts.values / len(df)) * 100
        })
        st.dataframe(source_df)

def show_text_analysis(df):
    """Show text analysis"""
    st.markdown('<h2 class="sub-header">💬 Text Analysis</h2>', unsafe_allow_html=True)
    
    # Word frequency from titles
    st.markdown("### Most Frequent Words in Titles")
    
    words = extract_words_from_titles(df['title'])
    word_freq = Counter(words)
    top_words = word_freq.most_common(20)
    
    if top_words:
        words_df = pd.DataFrame(top_words, columns=['Word', 'Frequency'])
        
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.barh(range(len(words_df)), words_df['Frequency'], color='skyblue')
        ax.set_yticks(range(len(words_df)))
        ax.set_yticklabels(words_df['Word'])
        ax.set_xlabel('Frequency')
        ax.set_title('Top 20 Most Frequent Words in Titles')
        ax.grid(axis='x', alpha=0.3)
        
        st.pyplot(fig)
    
    # Abstract word count distribution
    st.markdown("### Abstract Length Distribution")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(df['abstract_word_count'], bins=50, color='lightgreen', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Abstract Word Count')
    ax.set_ylabel('Number of Papers')
    ax.set_title('Distribution of Abstract Lengths')
    ax.grid(axis='y', alpha=0.3)
    
    st.pyplot(fig)
    
    # Summary statistics for abstract length
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Average Length", f"{df['abstract_word_count'].mean():.1f} words")
    with col2:
        st.metric("Median Length", f"{df['abstract_word_count'].median():.1f} words")
    with col3:
        st.metric("Max Length", f"{df['abstract_word_count'].max():.0f} words")

def show_data_explorer(df):
    """Interactive data explorer"""
    st.markdown('<h2 class="sub-header">🔍 Interactive Data Explorer</h2>', unsafe_allow_html=True)
    
    # Filters
    st.markdown("### Filters")
    col1, col2 = st.columns(2)
    
    with col1:
        selected_journals = st.multiselect(
            "Select Journals:",
            options=sorted(df['journal'].unique()),
            default=list(df['journal'].unique())[:5]
        )
    
    with col2:
        selected_sources = st.multiselect(
            "Select Sources:",
            options=sorted(df['source_x'].unique()),
            default=list(df['source_x'].unique())
        )
    
    # Apply filters
    if selected_journals and selected_sources:
        df_filtered = df[
            (df['journal'].isin(selected_journals)) &
            (df['source_x'].isin(selected_sources))
        ]
        
        st.markdown(f"### Filtered Results ({len(df_filtered):,} papers)")
        
        # Show filtered data
        if st.checkbox("Show raw data"):
            st.dataframe(df_filtered)
        
        # Quick stats on filtered data
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Papers", len(df_filtered))
        with col2:
            st.metric("Avg Abstract Length", f"{df_filtered['abstract_word_count'].mean():.1f}")
        with col3:
            year_range = df_filtered['year'].max() - df_filtered['year'].min()
            st.metric("Year Range", f"{year_range:.0f} years")
        
        # Visualization of filtered data
        if len(df_filtered) > 0:
            yearly_dist = df_filtered['year'].value_counts().sort_index()
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(yearly_dist.index, yearly_dist.values, 
                   marker='o', linewidth=2, markersize=8)
            ax.set_title('Publications Over Time (Filtered Data)')
            ax.set_xlabel('Year')
            ax.set_ylabel('Number of Publications')
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
    
    else:
        st.warning("Please select at least one journal and one source to view data.")

if __name__ == "__main__":
    main()
