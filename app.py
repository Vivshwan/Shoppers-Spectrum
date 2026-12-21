# ============================================================================
# STREAMLIT APP - SHOPPER SPECTRUM
# Customer Segmentation & Product Recommendation System
# ============================================================================

# Import required libraries
import streamlit as st                      # Web app framework for building the UI
import pandas as pd                         # Data manipulation and analysis
import numpy as np                          # Numerical computations
import pickle                               # Loading saved Python objects/models
import os                                   # File system operations
import requests                             # HTTP requests for downloading datasets
import plotly.express as px                 # Interactive visualizations
import plotly.graph_objects as go           # Advanced plotly charts
from sklearn.preprocessing import StandardScaler  # Feature scaling for predictions
from sklearn.metrics.pairwise import cosine_similarity  # For recommendation system
import warnings
warnings.filterwarnings('ignore')           # Suppress warning messages

# ============================================================================
# SECTION 1: PAGE CONFIGURATION
# ============================================================================

# Configure Streamlit page settings (must be first Streamlit command)
st.set_page_config(
    page_title="Shopper Spectrum - Customer Intelligence",  # Browser tab title
    page_icon="🛍️",                                         # Browser tab icon (emoji)
    layout="wide",                                          # Use full-width layout
    initial_sidebar_state="expanded"                       # Sidebar open by default
)

# ============================================================================
# SECTION 2: CUSTOM CSS STYLING
# ============================================================================

# Inject custom CSS to style the Streamlit app
st.markdown("""
<style>
    :root {
        --ink: #eef2ff;
        --muted: #b8c5dd;
        --cyan: #72e6f4;
        --purple: #a68cff;
        --navy: #0b1224;
        --line: rgba(158, 181, 229, 0.25);
        --glass: linear-gradient(145deg, rgba(50, 66, 99, 0.72), rgba(19, 27, 49, 0.88));
        --glass-shadow: 0 12px 28px rgba(4, 8, 20, 0.34), inset 0 1px rgba(191, 208, 255, 0.1);
        --accent: linear-gradient(105deg, #a589ff, #67dfef);
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 88% 12%, rgba(32, 155, 191, 0.19), transparent 42%),
            radial-gradient(ellipse at 32% 63%, rgba(124, 62, 211, 0.19), transparent 54%),
            linear-gradient(rgba(144, 172, 227, 0.045) 1px, transparent 1px),
            linear-gradient(90deg, rgba(144, 172, 227, 0.045) 1px, transparent 1px),
            var(--navy);
        background-size: auto, auto, 30px 30px, 30px 30px, auto;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 18, 36, 0.75);
        border-bottom: 1px solid var(--line);
        backdrop-filter: blur(12px);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(165deg, #151f36, #0e1629 68%, #201b3d);
        border-right: 1px solid var(--line);
    }

    .sidebar-brand, .sidebar-stats, .metric-card, .product-card, .search-card,
    .segment-result, [data-testid="stMetric"], [data-testid="stPlotlyChart"] {
        background: var(--glass);
        border: 1px solid var(--line);
        border-radius: 14px;
        box-shadow: var(--glass-shadow);
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding: 0.75rem;
        margin-bottom: 0.4rem;
    }
    .sidebar-brand strong, .sidebar-brand small { display: block; }
    .sidebar-brand small { color: var(--muted); }
    .sidebar-logo {
        display: grid;
        place-items: center;
        flex: 0 0 2.4rem;
        height: 2.4rem;
        border-radius: 10px;
        background: linear-gradient(145deg, #825bf4, #3a789e);
        box-shadow: 0 0 16px rgba(122, 102, 245, 0.34);
    }

    [data-testid="stSidebar"] [role="radiogroup"] { gap: 0.3rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        width: 100%;
        padding: 0.42rem 0.55rem;
        border: 1px solid transparent;
        border-radius: 8px;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(148, 150, 238, 0.12);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(100deg, rgba(131, 86, 246, 0.27), rgba(77, 195, 227, 0.17));
        border-color: rgba(157, 160, 255, 0.56);
        box-shadow: 0 0 14px rgba(126, 103, 238, 0.22);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {
        outline: 2px solid var(--cyan);
        outline-offset: 2px;
    }

    .sidebar-legend {
        border-top: 1px solid var(--line);
        padding-top: 0.75rem;
    }
    .sidebar-legend h2, .sidebar-stats h2 {
        font-size: 0.95rem;
        line-height: 1.3;
        padding: 0;
        margin: 0 0 0.6rem;
    }
    .sidebar-legend ul, .sidebar-stats dl {
        list-style: none;
        margin: 0;
        padding: 0;
    }
    .sidebar-legend li {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 0 0 0.35rem;
        padding: 0.38rem 0.56rem;
        background: rgba(129, 151, 203, 0.12);
        border: 1px solid var(--line);
        border-radius: 8px;
        font-size: 0.88rem;
    }
    .segment-dot {
        flex: 0 0 0.62rem;
        height: 0.62rem;
        border-radius: 50%;
        background: var(--segment-color);
    }

    .sidebar-stats { padding: 0.8rem; }
    .sidebar-stats dl div {
        display: flex;
        justify-content: space-between;
        gap: 0.45rem;
        font-size: 0.8rem;
        margin-top: 0.34rem;
    }
    .sidebar-stats dt { color: var(--muted); }
    .sidebar-stats dd {
        margin: 0;
        text-align: right;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }

    .main-header {
        font-size: clamp(1.65rem, 3vw, 2.4rem);
        font-weight: 750;
        letter-spacing: -0.035em;
        color: var(--ink);
    }
    .sub-header {
        font-size: 1.28rem;
        font-weight: 650;
        color: var(--ink);
        padding-bottom: 0.55rem;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid var(--line);
    }
    .metric-card, [data-testid="stMetric"] { padding: 1rem; }
    .metric-card h3 {
        margin: 0;
        padding: 0;
        font-size: 0.95rem;
        font-weight: 500;
        color: var(--muted);
    }
    .metric-card h2 {
        margin: 0.35rem 0 0;
        padding: 0;
        font-size: clamp(1.35rem, 2.1vw, 2rem);
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stPlotlyChart"] {
        box-shadow: var(--glass-shadow);
        overflow: hidden;
    }
    .segment-result {
        padding: 1.35rem;
        margin-bottom: 0.75rem;
        text-align: center;
        border-color: var(--segment-color);
    }
    .segment-result-icon { font-size: 2.3rem; }
    .segment-result-name {
        font-size: 1.8rem;
        font-weight: 750;
        color: var(--segment-color);
    }
    .segment-result-description, .card-detail, .footer { color: var(--muted); }

    .search-card, .product-card { padding: 0.85rem 1rem; }
    .search-card { margin-bottom: 0.75rem; }
    .product-card { margin: 0.4rem 0; }
    .product-card-row, .product-card-stats {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .product-card-stats { flex-wrap: wrap; margin-top: 0.25rem; }
    .product-card-info { flex: 1; min-width: 0; overflow-wrap: anywhere; }
    .product-card-score { text-align: right; }
    .card-title { font-weight: 700; color: var(--ink); }
    .card-detail { font-size: 0.85rem; }
    .product-card .rank, .similarity-value { color: var(--cyan); font-weight: 700; }
    .similarity-track {
        margin-top: 0.65rem;
        height: 0.38rem;
        background: rgba(184, 198, 238, 0.17);
        border-radius: 999px;
        overflow: hidden;
    }
    .similarity-fill {
        height: 100%;
        width: var(--similarity);
        background: var(--accent);
        border-radius: inherit;
    }

    [data-testid="stButton"] button {
        background: var(--accent);
        color: #121b32;
        font-weight: 700;
        border: 1px solid rgba(220, 231, 255, 0.26);
        box-shadow: 0 4px 18px rgba(129, 100, 233, 0.24);
    }
    [data-testid="stButton"] button:hover {
        color: #121b32;
        border-color: var(--cyan);
        box-shadow: 0 4px 22px rgba(105, 217, 239, 0.38);
    }

    .footer {
        text-align: center;
        padding: 1.25rem 0.5rem;
        border-top: 1px solid var(--line);
        margin-top: 1.5rem;
    }
    .footer p + p { font-size: 0.83rem; }
</style>
""", unsafe_allow_html=True)  # unsafe_allow_html=True required for custom CSS

# ============================================================================
# SECTION 3: DATASET LOADER
# ============================================================================

@st.cache_resource  # Cache the dataset to avoid re-downloading on each interaction
def download_dataset():
    """
    Download the online retail dataset from Google Drive if not present locally.
    Uses caching to prevent multiple downloads.
    
    Returns:
        bool: True if dataset is available, False otherwise
    """
    dataset_path = 'online_retail.csv'
    
    # Check if dataset already exists locally
    if os.path.exists(dataset_path):
        st.success("✅ Dataset found locally")
        return True
    
    # Download dataset with progress spinner
    with st.spinner("📥 Downloading dataset (this may take a moment)..."):
        try:
            # Google Drive direct download using file ID
            file_id = '1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-'
            url = f'https://drive.google.com/uc?export=download&id={file_id}'
            
            # Download with streaming for large files
            response = requests.get(url, stream=True, timeout=60)
            
            # Handle Google Drive's confirmation page (for large files)
            if 'confirm' in response.text:
                import re
                confirm_token = re.search(r'confirm=([^&]+)', response.text)
                if confirm_token:
                    confirm_url = f'https://drive.google.com/uc?id={file_id}&confirm={confirm_token.group(1)}'
                    response = requests.get(confirm_url, stream=True, timeout=60)
            
            # Save file with progress tracking
            total_size = int(response.headers.get('content-length', 0))
            with open(dataset_path, 'wb') as f:
                if total_size == 0:
                    f.write(response.content)  # Small file - write directly
                else:
                    downloaded = 0
                    # Write in chunks to handle large files efficiently
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        downloaded += len(chunk)
            
            st.success("✅ Dataset downloaded successfully!")
            return True
            
        except Exception as e:
            # Handle download errors gracefully
            st.error(f"❌ Error downloading dataset: {e}")
            st.info("ℹ️ Please manually download the dataset from:\nhttps://drive.google.com/file/d/1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-/view?usp=sharing")
            return False

# ============================================================================
# SECTION 4: LOAD MODELS
# ============================================================================

@st.cache_resource  # Cache models to avoid reloading on each interaction
def load_models():
    """
    Load all saved machine learning models and preprocessed data.
    This function handles both segmentation and recommendation models.
    
    Returns:
        dict: Dictionary containing all models and data, or None if loading fails
    """
    models_dir = 'models'  # Directory where models are stored
    
    # Ensure dataset exists before loading models
    if not os.path.exists('online_retail.csv'):
        if not download_dataset():
            return None
    
    try:
        # Load segmentation model package (main model)
        with open(f'{models_dir}/streamlit_model_package.pkl', 'rb') as file:
            segmentation_model = pickle.load(file)
        
        # Attempt to load recommendation model if available
        recommendation_model = None
        try:
            if os.path.exists(f'{models_dir}/recommendation_model.pkl'):
                with open(f'{models_dir}/recommendation_model.pkl', 'rb') as file:
                    recommendation_model = pickle.load(file)
                print("✅ Recommendation model loaded successfully")
        except Exception as e:
            print(f"⚠️ Error loading recommendation model: {e}")
        
        # Extract data from model package
        rfm_data = segmentation_model.get('rfm_data', None)
        cluster_summary = segmentation_model.get('cluster_summary', None)
        segment_labels = segmentation_model.get('segment_labels', None)
        segment_colors = segmentation_model.get('segment_colors', None)
        segment_descriptions = segmentation_model.get('segment_descriptions', None)
        
        # If cluster_summary is missing, create it from RFM data
        if cluster_summary is None and rfm_data is not None:
            try:
                # Calculate cluster statistics
                cluster_stats = rfm_data.groupby('Cluster').agg({
                    'Recency': 'mean',
                    'Frequency': 'mean',
                    'Monetary': 'mean'
                }).reset_index()
                
                # Calculate cluster sizes and percentages
                cluster_sizes = rfm_data['Cluster'].value_counts().reset_index()
                cluster_sizes.columns = ['Cluster', 'Size']
                cluster_sizes['Percentage'] = (cluster_sizes['Size'] / len(rfm_data) * 100).round(1)
                
                # Merge statistics with sizes
                cluster_summary = cluster_stats.merge(cluster_sizes, on='Cluster')
                cluster_summary['Segment_Label'] = cluster_summary['Cluster'].map(segment_labels)
                
                # Rename columns for consistency
                cluster_summary = cluster_summary.rename(columns={
                    'Recency': 'Avg_Recency',
                    'Frequency': 'Avg_Frequency',
                    'Monetary': 'Avg_Monetary'
                })
                
                # Add descriptions if available
                if segment_descriptions:
                    cluster_summary['Characteristics'] = cluster_summary['Segment_Label'].map(segment_descriptions)
                
                print("✅ Created cluster summary from RFM data")
                
            except Exception as e:
                print(f"⚠️ Could not create cluster summary: {e}")
        
        # Load and process product data for recommendations
        try:
            # Read and clean the dataset
            df_clean = pd.read_csv('online_retail.csv')
            df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'], errors='coerce')
            df_clean = df_clean.dropna(subset=['CustomerID'])
            df_clean = df_clean[~df_clean['InvoiceNo'].astype(str).str.startswith('C')]
            df_clean = df_clean[df_clean['Quantity'] > 0]
            df_clean = df_clean[df_clean['UnitPrice'] > 0]
            df_clean['TotalAmount'] = df_clean['Quantity'] * df_clean['UnitPrice']
            
            # Get unique product descriptions
            product_descriptions = df_clean[['StockCode', 'Description']].drop_duplicates(subset=['StockCode'])
            product_descriptions = product_descriptions.dropna(subset=['Description'])
            
            # Create user-item matrix for collaborative filtering
            user_item_matrix = df_clean.pivot_table(
                index='CustomerID',
                columns='StockCode',
                values='Quantity',
                fill_value=0,
                aggfunc='sum'
            )
            
            # Load or calculate item similarity matrix
            if recommendation_model is not None:
                # Try to find similarity matrix in recommendation model
                if 'item_similarity_matrix' in recommendation_model:
                    item_similarity_df = recommendation_model['item_similarity_matrix']
                elif 'item_similarity' in recommendation_model:
                    item_similarity_df = recommendation_model['item_similarity']
                else:
                    # Search for any similarity matrix
                    for key in recommendation_model.keys():
                        if 'similarity' in key.lower() or 'sim' in key.lower():
                            item_similarity_df = recommendation_model[key]
                            break
                    else:
                        item_similarity_df = None
            else:
                # Calculate similarity on subset if model not available
                if len(user_item_matrix.columns) <= 500:
                    from sklearn.metrics.pairwise import cosine_similarity
                    item_similarity = cosine_similarity(user_item_matrix.T)
                    item_similarity_df = pd.DataFrame(
                        item_similarity,
                        index=user_item_matrix.columns,
                        columns=user_item_matrix.columns
                    )
                else:
                    # Use top 500 products for efficiency
                    top_products = df_clean.groupby('StockCode')['Quantity'].sum().sort_values(ascending=False).head(500).index
                    user_item_subset = user_item_matrix[top_products]
                    from sklearn.metrics.pairwise import cosine_similarity
                    item_similarity = cosine_similarity(user_item_subset.T)
                    item_similarity_df = pd.DataFrame(
                        item_similarity,
                        index=user_item_subset.columns,
                        columns=user_item_subset.columns
                    )
            
            # Return all models and data as a dictionary
            return {
                'segmentation': segmentation_model,
                'cluster_summary': cluster_summary,
                'product_descriptions': product_descriptions,
                'item_similarity': item_similarity_df,
                'df_clean': df_clean,
                'user_item_matrix': user_item_matrix,
                'recommendation_model': recommendation_model,
                'rfm_data': rfm_data,
                'segment_labels': segment_labels,
                'segment_colors': segment_colors,
                'segment_descriptions': segment_descriptions
            }
            
        except Exception as e:
            st.error(f"❌ Error processing data: {e}")
            return None
        
    except FileNotFoundError as e:
        st.error(f"❌ Model file not found: {e}")
        st.info("Please run the preprocessing script first to generate the models.")
        return None
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        import traceback
        st.error(traceback.format_exc())
        return None

# ============================================================================
# SECTION 5: HELPER FUNCTIONS
# ============================================================================

def get_segment_color(segment):
    """
    Get color for a customer segment for consistent visualization.
    
    Args:
        segment (str): Segment name (e.g., 'High-Value')
    
    Returns:
        str: Hex color code
    """
    # Use colors from model package if available
    if models and models.get('segment_colors'):
        return models['segment_colors'].get(segment, '#95a5a6')
    
    # Fallback color mapping
    colors = {
        'High-Value': '#2ecc71',
        'Regular': '#3498db',
        'Occasional': '#f39c12',
        'At-Risk': '#e74c3c',
        'Loyal': '#9b59b6',
        'Dormant': '#95a5a6',
        'Active': '#1abc9c'
    }
    return colors.get(segment, '#95a5a6')

def get_segment_emoji(segment):
    """
    Get emoji for a customer segment.
    
    Args:
        segment (str): Segment name
    
    Returns:
        str: Emoji character
    """
    emojis = {
        'High-Value': '👑',
        'Regular': '⭐',
        'Occasional': '🔄',
        'At-Risk': '⚠️',
        'Loyal': '💎',
        'Dormant': '💤',
        'Active': '✅'
    }
    return emojis.get(segment, '📌')

def get_segment_description(segment):
    """
    Get description for a customer segment.
    
    Args:
        segment (str): Segment name
    
    Returns:
        str: Human-readable description
    """
    # Use descriptions from model package if available
    if models and models.get('segment_descriptions'):
        return models['segment_descriptions'].get(segment, 'Active customer with mixed behavior')
    
    # Fallback descriptions
    descriptions = {
        'High-Value': 'Premium customers who purchase frequently and spend the most',
        'Regular': 'Steady purchasers with consistent buying behavior',
        'Occasional': 'Infrequent buyers who purchase occasionally',
        'At-Risk': 'Customers who haven\'t purchased recently - need re-engagement',
        'Loyal': 'Loyal customers with strong engagement',
        'Dormant': 'Inactive customers needing re-activation',
        'Active': 'Active customers with mixed behavior'
    }
    return descriptions.get(segment, 'Active customer with mixed behavior')

def get_product_recommendations(product_input, n_recommendations=5):
    """
    Get product recommendations based on similarity search.
    Uses collaborative filtering to find products similar to the input.
    
    Args:
        product_input (str): Product name or StockCode to search for
        n_recommendations (int): Number of recommendations to return
    
    Returns:
        DataFrame: Recommended products with similarity scores, or None
    """
    # Validate input and model availability
    if not product_input or models is None:
        return None
    
    try:
        # Clean and prepare search term
        search_term = product_input.strip().lower()
        
        # Search by product description (case-insensitive, partial match)
        matches = models['product_descriptions'][
            models['product_descriptions']['Description'].str.lower().str.contains(
                search_term, na=False
            )
        ]
        
        # If no matches by description, try searching by stock code
        if len(matches) == 0:
            matches = models['product_descriptions'][
                models['product_descriptions']['StockCode'].str.lower().str.contains(
                    search_term, na=False
                )
            ]
        
        # If still no matches, try fuzzy matching on description
        if len(matches) == 0:
            # Split search term into words
            search_words = search_term.split()
            if len(search_words) > 1:
                # Find products containing at least 2 of the search words
                mask = pd.Series(False, index=models['product_descriptions'].index)
                for word in search_words:
                    if len(word) > 2:  # Ignore very short words
                        word_mask = models['product_descriptions']['Description'].str.lower().str.contains(
                            word, na=False
                        )
                        mask = mask | word_mask
                
                # Apply threshold based on number of search words
                word_counts = mask.astype(int)
                if len(search_words) > 2:
                    matches = models['product_descriptions'][word_counts >= 2]
                else:
                    matches = models['product_descriptions'][mask]
        
        # If no matches found, return None
        if len(matches) == 0:
            return None
        
        # Try each matching product to find recommendations
        all_recommendations = []
        
        # Iterate through top 5 matches
        for idx, (_, match_row) in enumerate(matches.head(5).iterrows()):
            product_code = match_row['StockCode']
            
            # Check if product exists in similarity matrix
            if models['item_similarity'] is None:
                continue
                
            if product_code not in models['item_similarity'].index:
                continue
            
            # Get similarity scores for this product
            similarities = models['item_similarity'][product_code].sort_values(ascending=False)
            similarities = similarities.drop(product_code, errors='ignore')
            top_similar = similarities.head(n_recommendations * 2)  # Get extra to filter
            
            if len(top_similar) == 0:
                continue
            
            # Get product details for each recommendation
            for code, score in top_similar.items():
                # Skip products with low similarity
                if score < 0.1:  # Minimum similarity threshold
                    continue
                    
                # Get product description
                desc_match = models['product_descriptions'][
                    models['product_descriptions']['StockCode'] == code
                ]
                desc = desc_match['Description'].iloc[0] if len(desc_match) > 0 else f'Product_{code}'
                
                # Get additional product statistics
                df = models['df_clean']
                total_sold = df[df['StockCode'] == code]['Quantity'].sum()
                unique_buyers = df[df['StockCode'] == code]['CustomerID'].nunique()
                
                # Add to recommendations list
                all_recommendations.append({
                    'StockCode': code,
                    'Description': desc,
                    'Similarity_Score': round(score, 4),
                    'Total_Quantity_Sold': int(total_sold),
                    'Unique_Buyers': int(unique_buyers)
                })
            
            # If we found recommendations, break
            if len(all_recommendations) > 0:
                break
        
        # If no recommendations found, use popular products as fallback
        if len(all_recommendations) == 0:
            df = models['df_clean']
            popular = df.groupby('StockCode').agg({
                'Description': 'first',
                'Quantity': 'sum',
                'CustomerID': 'nunique'
            }).reset_index()
            popular.columns = ['StockCode', 'Description', 'Total_Quantity_Sold', 'Unique_Buyers']
            popular = popular.sort_values('Total_Quantity_Sold', ascending=False).head(n_recommendations)
            
            for _, row in popular.iterrows():
                all_recommendations.append({
                    'StockCode': row['StockCode'],
                    'Description': row['Description'],
                    'Similarity_Score': 0.5,  # Default similarity score
                    'Total_Quantity_Sold': int(row['Total_Quantity_Sold']),
                    'Unique_Buyers': int(row['Unique_Buyers'])
                })
            
            # Return popular products
            if len(all_recommendations) > 0:
                df_recs = pd.DataFrame(all_recommendations)
                return df_recs.head(n_recommendations)
        
        # Remove duplicates and sort by similarity
        if len(all_recommendations) > 0:
            df_recs = pd.DataFrame(all_recommendations)
            df_recs = df_recs.drop_duplicates(subset=['StockCode'])
            df_recs = df_recs.sort_values('Similarity_Score', ascending=False)
            
            return df_recs.head(n_recommendations)
        
        return None
        
    except Exception as e:
        print(f"Error in get_recommendations: {e}")
        import traceback
        traceback.print_exc()
        return None

def predict_customer_segment(recency, frequency, monetary):
    """
    Predict customer segment based on RFM values.
    Uses the trained K-Means model and scaler.
    
    Args:
        recency (int): Days since last purchase
        frequency (int): Number of purchases
        monetary (float): Total amount spent
    
    Returns:
        dict: Prediction results including segment, cluster stats, etc.
    """
    # Validate model availability
    if models is None:
        return None
    
    try:
        # Extract segmentation components
        segmentation = models['segmentation']
        scaler = segmentation['scaler']  # StandardScaler for normalization
        model = segmentation['model']    # K-Means model
        segment_labels = models.get('segment_labels', {})
        
        # Scale customer data using the same scaler used in training
        scaled_data = scaler.transform([[recency, frequency, monetary]])
        
        # Predict cluster
        cluster = model.predict(scaled_data)[0]
        segment = segment_labels.get(cluster, 'Unknown')
        
        # Get cluster statistics from summary
        if models['cluster_summary'] is not None:
            stats = models['cluster_summary'][models['cluster_summary']['Cluster'] == cluster]
            avg_recency = float(stats['Avg_Recency'].values[0]) if len(stats) > 0 else None
            avg_frequency = float(stats['Avg_Frequency'].values[0]) if len(stats) > 0 else None
            avg_monetary = float(stats['Avg_Monetary'].values[0]) if len(stats) > 0 else None
            cluster_size = int(stats['Size'].values[0]) if len(stats) > 0 else None
            cluster_percentage = float(stats['Percentage'].values[0]) if len(stats) > 0 else None
        else:
            avg_recency = avg_frequency = avg_monetary = cluster_size = cluster_percentage = None
        
        # Return comprehensive prediction results
        return {
            'cluster': int(cluster),
            'segment': segment,
            'avg_recency': avg_recency,
            'avg_frequency': avg_frequency,
            'avg_monetary': avg_monetary,
            'cluster_size': cluster_size,
            'cluster_percentage': cluster_percentage
        }
    except Exception as e:
        st.error(f"Error predicting segment: {e}")
        return None

# ============================================================================
# SECTION 6: LOAD MODELS (EXECUTION)
# ============================================================================

# Load all models when the app starts
models = load_models()

# Stop execution if models couldn't be loaded
if models is None:
    st.stop()

# ============================================================================
# SECTION 7: SIDEBAR NAVIGATION
# ============================================================================

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <span class="sidebar-logo" aria-hidden="true">🛍️</span>
        <div><strong>Shopper Spectrum</strong><small>Customer Intelligence</small></div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["📊 Dashboard", "🎯 Customer Segmentation", "🔍 Product Recommendations"],
        index=1
    )

    if models['rfm_data'] is not None:
        customer_count = models['rfm_data'].shape[0]
    else:
        customer_count = models['segmentation']['rfm_data'].shape[0]

    legend_items = []
    quick_stats = [
        f"<div><dt>Total Customers</dt><dd>{customer_count:,}</dd></div>",
        f"<div><dt>Clusters</dt><dd>{models['segmentation']['n_clusters']}</dd></div>",
    ]
    if models['cluster_summary'] is not None:
        for _, row in models['cluster_summary'].iterrows():
            segment = row['Segment_Label']
            color = get_segment_color(segment)
            legend_items.append(
                f'<li><span class="segment-dot" style="--segment-color: {color}" '
                f'aria-hidden="true"></span>{segment}</li>'
            )
            quick_stats.append(
                f"<div><dt>{segment}</dt><dd>{row['Size']:,} ({row['Percentage']:.1f}%)</dd></div>"
            )

    if legend_items:
        st.markdown(
            '<section class="sidebar-legend"><h2>Segment Legend</h2>'
            f'<ul>{"".join(legend_items)}</ul></section>',
            unsafe_allow_html=True
        )
    st.markdown(
        '<section class="sidebar-stats"><h2>Quick Stats</h2>'
        f'<dl>{"".join(quick_stats)}</dl></section>',
        unsafe_allow_html=True
    )

# ============================================================================
# SECTION 8: PAGE - CUSTOMER SEGMENTATION
# ============================================================================

if page == "🎯 Customer Segmentation":
    # Page header
    st.markdown('<div class="main-header">🎯 Customer Segmentation</div>', unsafe_allow_html=True)
    st.markdown("Identify customer segments based on Recency, Frequency, and Monetary (RFM) values")
    st.markdown("---")
    
    # Create two columns for input and results
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        # Input section
        st.markdown('<div class="sub-header">📝 Enter Customer Details</div>', unsafe_allow_html=True)
        
        with st.container():
            # Recency input
            st.markdown("### 📅 Recency")
            recency = st.number_input(
                "Days since last purchase",
                min_value=0,
                max_value=730,
                value=30,
                step=1,
                help="Number of days since the customer's last purchase"
            )
            
            # Frequency input
            st.markdown("### 🔄 Frequency")
            frequency = st.number_input(
                "Number of purchases",
                min_value=0,
                max_value=100,
                value=5,
                step=1,
                help="Total number of purchases made by the customer"
            )
            
            # Monetary input
            st.markdown("### 💰 Monetary")
            monetary = st.number_input(
                "Total amount spent ($)",
                min_value=0,
                max_value=100000,
                value=500,
                step=50,
                help="Total amount spent by the customer"
            )
        
        # Predict button
        predict_clicked = st.button("🔮 Predict Customer Segment", width="stretch")
        
        # RFM explanation expander
        with st.expander("📖 Understanding RFM"):
            st.markdown("""
            **Recency** ⏰
            - How recently did the customer purchase?
            - Lower is better (recent purchasers)
            
            **Frequency** 🔄
            - How often does the customer purchase?
            - Higher is better (frequent purchasers)
            
            **Monetary** 💰
            - How much does the customer spend?
            - Higher is better (big spenders)
            """)
    
    with col2:
        # Results section
        if predict_clicked:
            with st.spinner("Analyzing customer data..."):
                result = predict_customer_segment(recency, frequency, monetary)
                
                if result:
                    segment = result['segment']
                    color = get_segment_color(segment)
                    emoji = get_segment_emoji(segment)
                    
                    # Display segment result with styling
                    st.markdown(f"""
                    <div class="segment-result" style="--segment-color: {color}">
                        <div class="segment-result-icon" aria-hidden="true">{emoji}</div>
                        <div class="segment-result-name">{segment}</div>
                        <div class="segment-result-description">{get_segment_description(segment)}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display three metric cards
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric(
                            "👥 Cluster Size",
                            f"{result['cluster_size']:,}" if result['cluster_size'] else "N/A",
                            f"{result['cluster_percentage']:.1f}% of customers" if result['cluster_percentage'] else None
                        )
                    with col_b:
                        st.metric(
                            "📊 Cluster ID",
                            f"#{result['cluster']}"
                        )
                    with col_c:
                        avg_spend = result['avg_monetary']
                        st.metric(
                            "💰 Avg. Spend in Cluster",
                            f"${avg_spend:,.2f}" if avg_spend else "N/A"
                        )
                    
                    # Display comparison chart if cluster stats available
                    if result['avg_recency'] is not None:
                        st.markdown("---")
                        st.markdown("### 📊 How This Customer Compares")
                        
                        # Create radar chart comparing customer vs cluster average
                        fig = go.Figure()
                        
                        # Prepare data for radar chart
                        customer_values = [recency, frequency, monetary]
                        cluster_avg = [
                            result['avg_recency'] if result['avg_recency'] else 0,
                            result['avg_frequency'] if result['avg_frequency'] else 0,
                            result['avg_monetary'] if result['avg_monetary'] else 0
                        ]
                        
                        # Normalize values for visualization
                        max_values = [365, 100, 10000]  # Reasonable maximums
                        customer_norm = [v/max_values[i] for i, v in enumerate(customer_values)]
                        cluster_norm = [v/max_values[i] for i, v in enumerate(cluster_avg)]
                        
                        # Add customer trace
                        fig.add_trace(go.Scatterpolar(
                            r=customer_norm,
                            theta=['Recency', 'Frequency', 'Monetary'],
                            fill='toself',
                            name='Customer',
                            line_color='#667eea',
                            fillcolor='rgba(102, 126, 234, 0.3)'
                        ))
                        
                        # Add cluster average trace
                        fig.add_trace(go.Scatterpolar(
                            r=cluster_norm,
                            theta=['Recency', 'Frequency', 'Monetary'],
                            fill='toself',
                            name=f'Cluster {segment} Avg',
                            line_color='#e74c3c',
                            fillcolor='rgba(231, 76, 60, 0.2)'
                        ))
                        
                        fig.update_layout(
                            polar=dict(
                                radialaxis=dict(
                                    visible=True,
                                    range=[0, 1]
                                )
                            ),
                            showlegend=True,
                            title="Customer vs Cluster Average",
                            height=400
                        )
                        
                        st.plotly_chart(fig, width="stretch")
                else:
                    st.error("❌ Could not predict segment. Please check your input values.")

# ============================================================================
# SECTION 9: PAGE - PRODUCT RECOMMENDATIONS
# ============================================================================

elif page == "🔍 Product Recommendations":
    # Page header
    st.markdown('<div class="main-header">🔍 Product Recommendations</div>', unsafe_allow_html=True)
    st.markdown("Find similar products based on collaborative filtering")
    st.markdown("---")
    
    # Check recommendation system availability
    if models['item_similarity'] is None:
        st.warning("⚠️ Recommendation system is not fully available. Please run the preprocessing script with the full recommendation system.")
    else:
        st.success("✅ Recommendation system is ready!")
    
    # Create two columns for search and results
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Search section
        st.markdown('<div class="sub-header">🔎 Search for a Product</div>', unsafe_allow_html=True)
        
        product_input = st.text_input(
            "Enter product name or code",
            placeholder="e.g., 'WHITE HANGING HEART T-LIGHT HOLDER' or '85123A'",
            help="Type a product name or StockCode to find similar products"
        )
        
        n_recs = st.slider(
            "Number of recommendations",
            min_value=1,
            max_value=10,
            value=5,
            step=1
        )
        
        search_clicked = st.button("🔍 Find Similar Products", width="stretch")
        
        # Show matching products as user types (autocomplete-like)
        if product_input and not search_clicked:
            matches = models['product_descriptions'][
                models['product_descriptions']['Description'].str.contains(product_input, case=False, na=False)
            ].head(10)
            
            if len(matches) > 0:
                with st.expander("💡 Did you mean:"):
                    for _, row in matches.iterrows():
                        st.markdown(f"- {row['Description']} (Code: {row['StockCode']})")
        
        # Popular products section
        with st.expander("🔥 Popular Products"):
            try:
                df = models['df_clean']
                popular = df.groupby('StockCode').agg({
                    'Description': 'first',
                    'Quantity': 'sum',
                    'CustomerID': 'nunique'
                }).reset_index()
                popular.columns = ['StockCode', 'Description', 'Total_Sold', 'Unique_Buyers']
                popular = popular.sort_values('Total_Sold', ascending=False).head(10)
                
                for _, row in popular.iterrows():
                    st.markdown(f"• {row['Description']} (Sold: {row['Total_Sold']:,})")
            except:
                pass
    
    with col2:
        # Results section
        if search_clicked and product_input:
            with st.spinner("Finding similar products..."):
                recommendations = get_product_recommendations(product_input, n_recs)
                
                if recommendations is not None and len(recommendations) > 0:
                    # Show the original product searched for
                    original = models['product_descriptions'][
                        models['product_descriptions']['Description'].str.contains(product_input, case=False, na=False)
                    ].iloc[0] if len(models['product_descriptions'][
                        models['product_descriptions']['Description'].str.contains(product_input, case=False, na=False)
                    ]) > 0 else None
                    
                    if original is not None:
                        st.markdown(f"""
                        <div class="search-card">
                            <div class="card-detail">🔍 You searched for:</div>
                            <div class="card-title">{original['Description']}</div>
                            <div class="card-detail">Stock Code: {original['StockCode']}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Display recommendations
                    st.markdown("### 🎯 Recommended Products")
                    
                    for idx, (_, row) in enumerate(recommendations.iterrows(), 1):
                        score = row['Similarity_Score']
                        similarity_pct = score * 100
                        
                        # Each recommendation as a card
                        st.markdown(f"""
                        <div class="product-card">
                            <div class="product-card-row">
                                <div class="rank">#{idx}</div>
                                <div class="product-card-info">
                                    <div class="card-title">{row['Description']}</div>
                                    <div class="product-card-stats card-detail">
                                        <span>📦 {row['Total_Quantity_Sold']:,} sold</span>
                                        <span>👤 {row['Unique_Buyers']:,} buyers</span>
                                    </div>
                                </div>
                                <div class="product-card-score">
                                    <div class="similarity-value">{similarity_pct:.1f}%</div>
                                    <div class="card-detail">similar</div>
                                </div>
                            </div>
                            <div class="similarity-track" aria-hidden="true">
                                <div class="similarity-fill" style="--similarity: {similarity_pct}%"></div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Option to view as table
                    with st.expander("📊 View All Recommendations as Table"):
                        st.dataframe(
                            recommendations,
                            width="stretch",
                            hide_index=True
                        )
                else:
                    st.warning("❌ No similar products found. Please try a different product name or code.")
        elif search_clicked and not product_input:
            st.warning("⚠️ Please enter a product name or code.")

# ============================================================================
# SECTION 10: PAGE - DASHBOARD
# ============================================================================

else:
    # Page header
    st.markdown('<div class="main-header">📊 Dashboard</div>', unsafe_allow_html=True)
    st.markdown("Overview of customer segments and system statistics")
    st.markdown("---")
    
    # Get RFM data (from models or segmentation package)
    rfm_data = models['rfm_data'] if models['rfm_data'] is not None else models['segmentation']['rfm_data']
    
    # Four key metrics in a row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>👥 Total Customers</h3>
            <h2>{rfm_data.shape[0]:,}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        total_revenue = rfm_data['Monetary'].sum()
        st.markdown(f"""
        <div class="metric-card">
            <h3>💰 Total Revenue</h3>
            <h2>${total_revenue:,.0f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        avg_spend = rfm_data['Monetary'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>💵 Avg. Customer Spend</h3>
            <h2>${avg_spend:,.2f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        total_products = len(models['product_descriptions'])
        st.markdown(f"""
        <div class="metric-card">
            <h3>📦 Total Products</h3>
            <h2>{total_products:,}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Two columns for charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Segment distribution pie chart
        if models['cluster_summary'] is not None:
            st.markdown("### 📊 Segment Distribution")
            
            fig = px.pie(
                models['cluster_summary'],
                values='Size',
                names='Segment_Label',
                title='Customer Segment Distribution',
                color='Segment_Label',
                color_discrete_map={
                    'High-Value': '#2ecc71',
                    'Regular': '#3498db',
                    'Occasional': '#f39c12',
                    'At-Risk': '#e74c3c',
                    'Loyal': '#9b59b6',
                    'Dormant': '#95a5a6',
                    'Active': '#1abc9c'
                }
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(height=400)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Cluster summary not available")
    
    with col2:
        # Segment details table
        if models['cluster_summary'] is not None:
            st.markdown("### 📊 Segment Details")
            
            # Format data for display
            display_df = models['cluster_summary'].copy()
            display_df['Percentage'] = display_df['Percentage'].apply(lambda x: f"{x:.1f}%")
            display_df['Avg_Recency'] = display_df['Avg_Recency'].apply(lambda x: f"{x:.1f} days")
            display_df['Avg_Frequency'] = display_df['Avg_Frequency'].apply(lambda x: f"{x:.1f}")
            display_df['Avg_Monetary'] = display_df['Avg_Monetary'].apply(lambda x: f"${x:,.2f}")
            
            st.dataframe(
                display_df[['Segment_Label', 'Size', 'Percentage', 'Avg_Recency', 'Avg_Frequency', 'Avg_Monetary']],
                width="stretch",
                hide_index=True,
                column_config={
                    'Segment_Label': 'Segment',
                    'Size': 'Customers',
                    'Percentage': '%',
                    'Avg_Recency': 'Avg Recency',
                    'Avg_Frequency': 'Avg Frequency',
                    'Avg_Monetary': 'Avg Spend'
                }
            )
        else:
            st.info("Cluster summary not available")
    
    st.markdown("---")
    
    # RFM distributions
    st.markdown("### 📈 RFM Distributions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Recency distribution
        fig = px.histogram(
            rfm_data,
            x='Recency',
            nbins=30,
            title='Recency Distribution',
            color_discrete_sequence=['#667eea']
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, width="stretch")
    
    with col2:
        # Frequency distribution
        fig = px.histogram(
            rfm_data,
            x='Frequency',
            nbins=30,
            title='Frequency Distribution',
            color_discrete_sequence=['#2ecc71']
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, width="stretch")
    
    with col3:
        # Monetary distribution
        fig = px.histogram(
            rfm_data,
            x='Monetary',
            nbins=30,
            title='Monetary Distribution',
            color_discrete_sequence=['#e74c3c']
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, width="stretch")

# ============================================================================
# SECTION 11: FOOTER
# ============================================================================

# App footer
st.markdown("""
<div class="footer">
    <p>🛍️ Shopper Spectrum - Customer Intelligence Platform</p>
    <p>
        Powered by Machine Learning | RFM Analysis | Collaborative Filtering
    </p>
</div>
""", unsafe_allow_html=True)
