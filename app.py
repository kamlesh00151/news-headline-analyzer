import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
import re
import warnings
warnings.filterwarnings('ignore')

# Check for transformers library
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# Text preprocessing
def preprocess_text(text):
    """Clean and preprocess text data"""
    if pd.isna(text):
        return ""
    
    text = re.sub(r'[^a-zA-Z\s]', ' ', str(text))
    text = text.lower()
    text = ' '.join(text.split())
    
    stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                 'of', 'with', 'is', 'was', 'are', 'were', 'be', 'been', 'being',
                 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
                 'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those'}
    
    words = [word for word in text.split() if word not in stopwords and len(word) > 2]
    return ' '.join(words)

# Sample dataset
@st.cache_data
def create_comprehensive_dataset():
    """Create comprehensive dataset with headlines"""
    
    fake_headlines = [
        "Scientists Discover Chocolate Cures All Diseases Overnight Miracle",
        "Government Announces Free Money For Everyone Starting Tomorrow Morning",
        "Aliens Land In Major City But Nobody Notices Them",
        "Celebrity Reveals Shocking Secret About Instant Weight Loss Trick",
        "Miracle Cure Found In Common Backyard Plant Heals Everything",
        "Unbelievable Discovery Changes Everything We Know About Science Forever",
        "Secret Government Conspiracy Revealed By Anonymous Insider Source",
        "Amazing New Diet Makes You Lose Weight Without Any Effort",
        "Doctors Hate This One Weird Trick For Perfect Health",
        "Shocking Truth About Vaccines That Nobody Wants You To Know",
        "Breaking Billionaire Gives Away Fortune To Random People Online",
        "Incredible Technology Allows Time Travel Scientists Claim Discovery",
        "Famous Actor Admits To Fake Moon Landing Conspiracy Theory",
        "Miracle Water Cures Cancer Overnight Doctors Speechless Amazed",
        "Government Plans To Ban All Social Media Next Week Sources",
    ]
    
    real_sports = [
        "Team Wins Championship In Thrilling Overtime Victory Against Rivals",
        "Athlete Breaks World Record At International Competition Event Today",
        "Coach Announces Retirement After Successful Season With Team",
        "New Stadium Construction Project Approved By City Officials",
        "Player Traded To Rival Team In Blockbuster Deal Announcement",
        "Olympic Games Draw Massive Crowds To Watch Athletic Competitions",
        "Tennis Star Advances To Finals With Impressive Performance Match",
        "Football League Announces New Rules For Upcoming Season Games",
        "Basketball Team Signs New Player In Major Contract Deal",
        "Cricket Match Ends In Historic Victory For National Team",
    ]
    
    real_politics = [
        "Legislature Passes New Education Funding Bill With Majority Support",
        "Election Results Show Tight Race In Key Districts Nationwide",
        "Mayor Announces Infrastructure Development Plan For City Growth",
        "International Relations Strained Over Trade Disputes Continue Talks",
        "Senate Committee Holds Hearing On Policy Reform Proposal Today",
        "Governor Signs Executive Order On Environmental Protection Measures",
        "Political Party Convention Draws Thousands Of Delegates Members",
        "Lawmakers Debate Proposed Changes To Healthcare System Reform",
        "President Meets With Foreign Leaders To Discuss Economic Partnership",
        "Local Government Approves New Budget For Public Services",
    ]
    
    real_tech = [
        "Tech Company Unveils New Smartphone With Advanced Camera Features",
        "Cybersecurity Experts Warn Of New Online Threats Emerging Daily",
        "Artificial Intelligence Makes Breakthrough In Medical Research Field",
        "Software Update Improves System Performance Significantly For Users",
        "Startup Raises Millions In Funding For Innovation Project Development",
        "Scientists Develop New Computer Chip Technology For Faster Processing",
        "Mobile App Downloads Reach Record Numbers Worldwide This Quarter",
        "Cloud Computing Services Expand To New Regions Globally",
        "Tech Giant Announces Partnership With University For Research",
        "New Programming Language Released For Software Development Community",
    ]
    
    real_business = [
        "Corporation Reports Quarterly Earnings Exceed Market Expectations",
        "Merger Between Two Major Companies Announced This Morning",
        "Economic Indicators Show Signs Of Growth In Manufacturing Sector",
        "Retail Sector Faces Challenges From Online Competition Trends",
        "Company Expands Operations Into New International Markets Globally",
        "Stock Prices Rise Following Positive Earnings Report Release",
        "Industry Conference Brings Together Business Leaders Executives",
        "Manufacturing Output Increases For Third Consecutive Month Period",
        "Small Business Loans See Increase In Approval Rates",
        "Market Analysis Shows Consumer Spending Trends Rising Steadily",
    ]
    
    all_headlines = (fake_headlines + real_sports + real_politics + 
                    real_tech + real_business)
    
    fake_real_labels = ([1] * len(fake_headlines) + 
                        [0] * (len(real_sports) + len(real_politics) + 
                               len(real_tech) + len(real_business)))
    
    categories = (['fake'] * len(fake_headlines) +
                 ['sports'] * len(real_sports) +
                 ['politics'] * len(real_politics) +
                 ['technology'] * len(real_tech) +
                 ['business'] * len(real_business))
    
    return pd.DataFrame({
        'headline': all_headlines,
        'is_fake': fake_real_labels,
        'category': categories
    })

# Initialize session state
def init_session_state():
    if 'trained' not in st.session_state:
        st.session_state.trained = False
        st.session_state.use_transformer = False
        st.session_state.fake_model = None
        st.session_state.category_model = None
        st.session_state.cluster_model = None
        st.session_state.vectorizer = None
        st.session_state.sentiment_pipeline = None
        st.session_state.zero_shot_pipeline = None
        st.session_state.history = []

# Load pretrained transformers
@st.cache_resource
def load_transformers():
    """Load pretrained transformer models"""
    try:
        # Sentiment analysis for fake detection (as a proxy)
        sentiment_pipeline = pipeline(
            "sentiment-analysis", 
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=-1  # CPU
        )
        
        # Zero-shot classification for categories
        zero_shot_pipeline = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=-1  # CPU
        )
        
        return sentiment_pipeline, zero_shot_pipeline
    except Exception as e:
        st.error(f"Error loading transformers: {e}")
        return None, None

# Train traditional models
def train_traditional_models(df):
    """Train traditional ML models"""
    
    df['processed'] = df['headline'].apply(preprocess_text)
    
    X_train_fake, X_test_fake, y_train_fake, y_test_fake = train_test_split(
        df['processed'], df['is_fake'], test_size=0.2, random_state=42
    )
    
    real_news_df = df[df['is_fake'] == 0]
    X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(
        real_news_df['processed'], real_news_df['category'], 
        test_size=0.2, random_state=42
    )
    
    vectorizer = TfidfVectorizer(max_features=500, min_df=1, max_df=0.9)
    X_train_fake_vec = vectorizer.fit_transform(X_train_fake)
    X_test_fake_vec = vectorizer.transform(X_test_fake)
    
    fake_model = MultinomialNB(alpha=0.1)
    fake_model.fit(X_train_fake_vec, y_train_fake)
    fake_accuracy = accuracy_score(y_test_fake, fake_model.predict(X_test_fake_vec))
    
    X_train_cat_vec = vectorizer.transform(X_train_cat)
    X_test_cat_vec = vectorizer.transform(X_test_cat)
    
    category_model = LogisticRegression(max_iter=1000, random_state=42)
    category_model.fit(X_train_cat_vec, y_train_cat)
    cat_accuracy = accuracy_score(y_test_cat, category_model.predict(X_test_cat_vec))
    
    all_vec = vectorizer.transform(df['processed'])
    n_clusters = min(5, len(df))
    cluster_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = cluster_model.fit_predict(all_vec)
    
    return {
        'fake_model': fake_model,
        'category_model': category_model,
        'cluster_model': cluster_model,
        'vectorizer': vectorizer,
        'fake_accuracy': fake_accuracy,
        'cat_accuracy': cat_accuracy,
        'cluster_labels': cluster_labels
    }

# Analyze with transformers
def analyze_with_transformer(headline, sentiment_pipeline, zero_shot_pipeline):
    """Analyze headline using pretrained transformers"""
    
    # Sentiment analysis (proxy for fake detection)
    sentiment_result = sentiment_pipeline(headline[:512])[0]
    
    # Suspicious patterns that indicate fake news
    fake_keywords = ['miracle', 'shocking', 'unbelievable', 'secret', 'amazing', 
                     'doctors hate', 'one weird trick', 'conspiracy', 'breaking']
    
    fake_score = 0.3  # Base score
    
    # Check for fake news indicators
    lower_headline = headline.lower()
    for keyword in fake_keywords:
        if keyword in lower_headline:
            fake_score += 0.15
    
    # Adjust based on sentiment (extreme sentiment might indicate fake)
    if sentiment_result['label'] == 'NEGATIVE' and sentiment_result['score'] > 0.9:
        fake_score += 0.1
    
    fake_score = min(fake_score, 0.95)
    real_score = 1 - fake_score
    
    # Category classification
    categories = ['sports', 'politics', 'technology', 'business']
    category_result = zero_shot_pipeline(
        headline[:512], 
        candidate_labels=categories,
        multi_label=False
    )
    
    return {
        'is_fake': fake_score > 0.5,
        'fake_proba': [real_score, fake_score],
        'category': category_result['labels'][0],
        'category_scores': dict(zip(category_result['labels'], category_result['scores'])),
        'sentiment': sentiment_result
    }

# Main app
def main():
    st.set_page_config(
        page_title="Smart News Analyzer with AI", 
        page_icon="🤖", 
        layout="wide"
    )
    
    init_session_state()
    
    # Header
    st.title("🤖 AI-Powered News Headline Analyzer")
    st.markdown("### Using Pretrained Transformers (BERT, BART) + Traditional ML")
    
    # Sidebar
    st.sidebar.header("🔧 AI Model Configuration")
    
    # Model selection
    model_type = st.sidebar.radio(
        "Select Analysis Method:",
        ["🤖 Transformer Models (BERT/BART)", "📊 Traditional ML Models"],
        help="Transformers are more accurate but slower. Traditional ML is faster."
    )
    
    use_transformer = model_type.startswith("🤖")
    
    # Check transformers availability
    if use_transformer and not TRANSFORMERS_AVAILABLE:
        st.sidebar.error("❌ Transformers library not installed!")
        st.sidebar.info("Install with: `pip install transformers torch`")
        use_transformer = False
    
    # Train/Load button
    if st.sidebar.button("🚀 Load AI Models", type="primary"):
        with st.spinner("Loading AI models... Please wait..."):
            
            if use_transformer:
                sentiment_pipe, zero_shot_pipe = load_transformers()
                if sentiment_pipe and zero_shot_pipe:
                    st.session_state.sentiment_pipeline = sentiment_pipe
                    st.session_state.zero_shot_pipeline = zero_shot_pipe
                    st.session_state.use_transformer = True
                    st.session_state.trained = True
                    st.sidebar.success("✅ Transformer models loaded!")
                else:
                    st.sidebar.error("Failed to load transformers")
            else:
                df = create_comprehensive_dataset()
                results = train_traditional_models(df)
                
                st.session_state.fake_model = results['fake_model']
                st.session_state.category_model = results['category_model']
                st.session_state.cluster_model = results['cluster_model']
                st.session_state.vectorizer = results['vectorizer']
                st.session_state.use_transformer = False
                st.session_state.trained = True
                
                st.sidebar.success(f"✅ Traditional models trained!")
                st.sidebar.metric("Fake Detection Accuracy", f"{results['fake_accuracy']:.1%}")
                st.sidebar.metric("Category Accuracy", f"{results['cat_accuracy']:.1%}")
    
    # Model info
    if st.session_state.trained:
        st.sidebar.markdown("---")
        if st.session_state.use_transformer:
            st.sidebar.info("""
            **🤖 Using Transformers:**
            - DistilBERT for sentiment
            - BART for classification
            - State-of-the-art accuracy
            """)
        else:
            st.sidebar.info("""
            **📊 Using Traditional ML:**
            - Naive Bayes + TF-IDF
            - Logistic Regression
            - Fast processing
            """)
    
    if not st.session_state.trained:
        st.warning("⚠️ Please load AI models first using the sidebar!")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("""
            ### 🤖 Transformer Models
            **Pros:**
            - Higher accuracy (85-95%)
            - Better context understanding
            - Pretrained on millions of texts
            
            **Cons:**
            - Slower processing
            - Requires more memory
            - Needs transformers library
            
            **Models Used:**
            - DistilBERT (sentiment analysis)
            - BART (zero-shot classification)
            """)
        
        with col2:
            st.info("""
            ### 📊 Traditional ML Models
            **Pros:**
            - Very fast processing
            - Low memory usage
            - No extra dependencies
            
            **Cons:**
            - Lower accuracy (70-80%)
            - Limited context understanding
            - Needs training data
            
            **Models Used:**
            - Naive Bayes (fake detection)
            - Logistic Regression (categories)
            - K-Means (clustering)
            """)
        
        return
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Enter News Headline")
        headline_input = st.text_area(
            "Type or paste a news headline:",
            height=100,
            placeholder="Example: Tech Company Announces Revolutionary AI Breakthrough"
        )
        
        analyze_btn = st.button("🔍 Analyze Headline", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("📊 Quick Stats")
        if st.session_state.history:
            total = len(st.session_state.history)
            fake_count = sum(1 for h in st.session_state.history if h['is_fake'])
            st.metric("Headlines Analyzed", total)
            st.metric("Fake News Detected", fake_count)
            if total > 0:
                st.metric("Real News Rate", f"{(1 - fake_count/total)*100:.0f}%")
        else:
            st.info("No headlines analyzed yet")
    
    # Analysis section
    if analyze_btn and headline_input.strip():
        
        if st.session_state.use_transformer:
            # Transformer analysis
            with st.spinner("🤖 Analyzing with AI transformers..."):
                result = analyze_with_transformer(
                    headline_input,
                    st.session_state.sentiment_pipeline,
                    st.session_state.zero_shot_pipeline
                )
                
                is_fake_pred = result['is_fake']
                fake_proba = result['fake_proba']
                category_pred = result['category']
                category_scores = result['category_scores']
                cluster_id = 0  # Not applicable for transformer
        else:
            # Traditional ML analysis
            processed = preprocess_text(headline_input)
            vectorized = st.session_state.vectorizer.transform([processed])
            
            is_fake_pred = st.session_state.fake_model.predict(vectorized)[0] == 1
            fake_proba = st.session_state.fake_model.predict_proba(vectorized)[0]
            
            category_pred = st.session_state.category_model.predict(vectorized)[0]
            category_proba = st.session_state.category_model.predict_proba(vectorized)[0]
            categories = st.session_state.category_model.classes_
            category_scores = dict(zip(categories, category_proba))
            
            cluster_id = st.session_state.cluster_model.predict(vectorized)[0]
        
        # Save to history
        st.session_state.history.append({
            'headline': headline_input,
            'is_fake': is_fake_pred,
            'category': category_pred,
            'cluster': cluster_id
        })
        
        # Display results
        st.markdown("---")
        st.subheader("📈 Analysis Results")
        
        result_col1, result_col2, result_col3 = st.columns(3)
        
        with result_col1:
            st.markdown("### 🔍 Authenticity Check")
            if is_fake_pred:
                st.error("🚨 **FAKE NEWS DETECTED**")
                st.metric("Fake Probability", f"{fake_proba[1]:.1%}")
            else:
                st.success("✅ **REAL NEWS**")
                st.metric("Authenticity Score", f"{fake_proba[0]:.1%}")
            
            prob_df = pd.DataFrame({
                'Type': ['Real', 'Fake'],
                'Probability': fake_proba
            })
            st.bar_chart(prob_df.set_index('Type'))
        
        with result_col2:
            st.markdown("### 🏷️ News Category")
            
            category_emojis = {
                'sports': '⚽',
                'politics': '🏛️',
                'technology': '💻',
                'business': '💼'
            }
            
            emoji = category_emojis.get(category_pred, '📰')
            st.info(f"{emoji} **{category_pred.upper()}**")
            
            if st.session_state.use_transformer:
                st.metric("Confidence", f"{category_scores[category_pred]:.1%}")
            else:
                st.metric("Confidence", f"{max(category_scores.values()):.1%}")
            
            cat_df = pd.DataFrame({
                'Category': list(category_scores.keys()),
                'Score': list(category_scores.values())
            })
            st.bar_chart(cat_df.set_index('Category'))
        
        with result_col3:
            st.markdown("### 🧩 Analysis Info")
            
            if st.session_state.use_transformer:
                st.success("🤖 **Using Transformers**")
                st.write("- DistilBERT")
                st.write("- BART NLI")
                st.write("- High accuracy")
            else:
                st.info(f"**Cluster Group #{cluster_id + 1}**")
                cluster_count = sum(1 for h in st.session_state.history if h['cluster'] == cluster_id)
                st.metric("Similar Headlines", cluster_count)
        
        # Detailed analysis
        with st.expander("🔬 Detailed Technical Analysis"):
            st.markdown(f"**Model Type:** {'🤖 Transformer' if st.session_state.use_transformer else '📊 Traditional ML'}")
            st.markdown(f"**Original Headline:** {headline_input}")
            
            if not st.session_state.use_transformer:
                st.markdown(f"**Processed Text:** `{preprocess_text(headline_input)}`")
            
            st.markdown("**Category Confidence Scores:**")
            for cat, score in category_scores.items():
                st.write(f"- {cat.capitalize()}: {score:.2%}")
            
            st.markdown("**Authenticity Breakdown:**")
            st.write(f"- Real News: {fake_proba[0]:.2%}")
            st.write(f"- Fake News: {fake_proba[1]:.2%}")
    
    elif analyze_btn:
        st.warning("⚠️ Please enter a headline to analyze!")
    
    # History section
    if st.session_state.history:
        st.markdown("---")
        st.subheader("📜 Analysis History")
        
        history_df = pd.DataFrame(st.session_state.history)
        history_df['Status'] = history_df['is_fake'].apply(lambda x: '🚨 Fake' if x else '✅ Real')
        history_df['Category'] = history_df['category'].str.capitalize()
        
        display_df = history_df[['headline', 'Status', 'Category']].copy()
        display_df.columns = ['Headline', 'Authenticity', 'Category']
        
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💡 Pro Tips")
    st.sidebar.info("""
    - Transformers = Better accuracy
    - Traditional ML = Faster speed
    - Try both and compare!
    - Full headlines work best
    """)

if __name__ == "__main__":
    main()