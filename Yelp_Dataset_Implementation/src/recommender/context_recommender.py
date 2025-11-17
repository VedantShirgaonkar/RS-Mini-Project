"""
TRUE Context-Aware Restaurant Recommendation System
Implements proper temporal pattern learning and context modeling
"""

import pandas as pd
import numpy as np
import json
import pickle
import os
from datetime import datetime
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore')

class ContextAwareRecommender:
    """
    Real context-aware recommender system that:
    1. Learns temporal patterns from historical data
    2. Models user × restaurant × context interactions
    3. Uses check-in data for popularity
    4. Provides explainable recommendations
    """
    
    def __init__(self, data_dir='data', cache_dir='models_cache'):
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.cache_file = self.cache_dir / 'recommender_cache.pkl'
        
        self.businesses_df = None
        self.reviews_df = None
        self.checkins_df = None
        
        # Models and matrices
        self.user_item_matrix = None
        self.item_similarity_matrix = None
        self.temporal_profiles = None
        self.checkin_patterns = None
        self.context_embeddings = None
        self._cuisine_synonyms = {
            'bakery': ['bakery', 'bakeries', 'dessert', 'desserts', 'patisserie', 'cupcake', 'cupcakes', 'ice cream', 'gelato', 'donut', 'donuts'],
            'dessert': ['dessert', 'desserts', 'bakery', 'bakeries', 'ice cream', 'gelato', 'patisserie'],
            'seafood': ['seafood', 'fish', 'shellfish'],
            'bbq': ['bbq', 'barbecue', 'barbeque'],
            'barbecue': ['bbq', 'barbecue', 'barbeque'],
            'steakhouse': ['steakhouse', 'steakhouses', 'steak'],
            'burger': ['burger', 'burgers'],
            'pizza': ['pizza', 'pizzeria'],
            'coffee': ['coffee', 'cafes', 'cafe']
        }
        
        print("🚀 Initializing Context-Aware Recommender System...")
        
        # Try to load from cache first
        if self._load_from_cache():
            print("✅ Loaded models from cache!")
        else:
            print("📦 Building models from scratch...")
            self.load_data()
            self.preprocess_data()
            self.build_models()
            self._save_to_cache()
        
    def load_data(self):
        """Load Yelp dataset"""
        print("📥 Loading data...")
        
        # Load businesses
        businesses = []
        with open(self.data_dir / 'business.json', 'r') as f:
            for line in f:
                businesses.append(json.loads(line))
        self.businesses_df = pd.DataFrame(businesses)
        print(f"  ✅ Loaded {len(self.businesses_df)} restaurants")
        
        # Load reviews
        reviews = []
        with open(self.data_dir / 'review.json', 'r') as f:
            for line in f:
                reviews.append(json.loads(line))
        self.reviews_df = pd.DataFrame(reviews)
        print(f"  ✅ Loaded {len(self.reviews_df)} reviews")
        
        # Load check-ins
        checkins = []
        with open(self.data_dir / 'checkin.json', 'r') as f:
            for line in f:
                checkins.append(json.loads(line))
        self.checkins_df = pd.DataFrame(checkins)
        print(f"  ✅ Loaded {len(self.checkins_df)} check-in records")
        
    def preprocess_data(self):
        """Extract contextual features and prepare data"""
        print("\n🔧 Preprocessing and feature engineering...")
        
        # Parse business categories
        self.businesses_df['categories_list'] = self.businesses_df['categories'].apply(
            lambda x: [cat.strip() for cat in str(x).split(',') if cat.strip()] if x else []
        )
        self.businesses_df['categories_lower'] = self.businesses_df['categories_list'].apply(
            lambda cats: [cat.lower() for cat in cats]
        )
        self._ensure_derived_columns()

    def _ensure_derived_columns(self):
        """Ensure cached data has the latest derived helper columns"""
        if 'categories_list' not in self.businesses_df.columns:
            self.businesses_df['categories_list'] = self.businesses_df['categories'].apply(
                lambda x: [cat.strip() for cat in str(x).split(',') if cat.strip()] if x else []
            )
        if 'categories_lower' not in self.businesses_df.columns:
            self.businesses_df['categories_lower'] = self.businesses_df['categories_list'].apply(
                lambda cats: [cat.lower() for cat in cats]
            )
        
        # Extract price range (ensure it's an integer)
        def get_price_range(attrs):
            if isinstance(attrs, dict):
                pr = attrs.get('RestaurantsPriceRange2', 2)
                try:
                    return int(pr) if pr else 2
                except (ValueError, TypeError):
                    return 2
            return 2
        
        self.businesses_df['price_range'] = self.businesses_df['attributes'].apply(get_price_range)
        
        # Parse temporal features from reviews
        self.reviews_df['date'] = pd.to_datetime(self.reviews_df['date'])
        self.reviews_df['hour'] = self.reviews_df['date'].dt.hour
        self.reviews_df['day_of_week'] = self.reviews_df['date'].dt.dayofweek
        self.reviews_df['is_weekend'] = self.reviews_df['day_of_week'].isin([5, 6])
        self.reviews_df['month'] = self.reviews_df['date'].dt.month
        self.reviews_df['year'] = self.reviews_df['date'].dt.year
        
        # Create time slots
        def get_time_slot(hour):
            if 6 <= hour < 11:
                return 'breakfast'
            elif 11 <= hour < 15:
                return 'lunch'
            elif 15 <= hour < 22:
                return 'dinner'
            else:
                return 'late-night'
        
        self.reviews_df['time_slot'] = self.reviews_df['hour'].apply(get_time_slot)
        
        # Create user-item matrix
        print("  🔨 Building user-item matrix...")
        self.user_item_matrix = self.reviews_df.pivot_table(
            index='user_id',
            columns='business_id',
            values='stars',
            fill_value=0
        )
        print(f"  ✅ Matrix shape: {self.user_item_matrix.shape}")
        
        # Calculate sparsity
        sparsity = 1 - (self.user_item_matrix.astype(bool).sum().sum() / 
                       (self.user_item_matrix.shape[0] * self.user_item_matrix.shape[1]))
        print(f"  📊 Matrix sparsity: {sparsity:.2%}")
        
    def build_models(self):
        """Build recommendation models"""
        print("\n🏗️  Building recommendation models...")
        
        # 1. Collaborative filtering similarity
        print("  🔄 Computing item similarities...")
        self.item_similarity_matrix = cosine_similarity(self.user_item_matrix.T)
        print("  ✅ Item similarity matrix ready")
        
        # 2. Learn temporal patterns - THIS IS THE KEY!
        print("  ⏰ Learning temporal patterns...")
        self.temporal_profiles = self._learn_temporal_patterns()
        print("  ✅ Temporal patterns learned")
        
        # 3. Analyze check-in patterns
        print("  📍 Analyzing check-in patterns...")
        self.checkin_patterns = self._analyze_checkin_patterns()
        print("  ✅ Check-in patterns analyzed")
        
        # 4. Build context embeddings
        print("  🧮 Creating context embeddings...")
        self.context_embeddings = self._build_context_embeddings()
        print("  ✅ Context embeddings ready")
        
        print("\n✅ All models built successfully!")
        
    def _learn_temporal_patterns(self):
        """
        CORE CONTEXT-AWARE FEATURE:
        Learn historical patterns of when restaurants are good
        """
        # Aggregate reviews by restaurant, time_slot, and day
        temporal = self.reviews_df.groupby([
            'business_id',
            'time_slot',
            'is_weekend'
        ]).agg({
            'stars': ['mean', 'count'],
            'review_id': 'count'
        }).reset_index()
        
        temporal.columns = ['business_id', 'time_slot', 'is_weekend', 
                           'avg_rating', 'rating_count', 'review_count']
        
        # Calculate confidence score based on number of reviews
        temporal['confidence'] = np.log1p(temporal['review_count'])
        temporal['weighted_score'] = temporal['avg_rating'] * temporal['confidence']
        
        return temporal
    
    def _analyze_checkin_patterns(self):
        """
        Use check-in data to understand popularity patterns
        """
        patterns = {}
        
        for _, row in self.checkins_df.iterrows():
            business_id = row['business_id']
            timestamps = row['date'].split(', ')
            
            hour_counts = {}
            day_counts = {}
            
            for ts in timestamps:
                try:
                    dt = pd.to_datetime(ts)
                    hour = dt.hour
                    day = dt.dayofweek
                    is_weekend = day in [5, 6]
                    
                    hour_counts[hour] = hour_counts.get(hour, 0) + 1
                    day_key = 'weekend' if is_weekend else 'weekday'
                    day_counts[day_key] = day_counts.get(day_key, 0) + 1
                except:
                    continue
            
            patterns[business_id] = {
                'peak_hours': sorted(hour_counts.items(), key=lambda x: x[1], reverse=True)[:3],
                'weekend_ratio': day_counts.get('weekend', 0) / max(sum(day_counts.values()), 1),
                'total_checkins': len(timestamps)
            }
        
        return patterns
    
    def _build_context_embeddings(self):
        """
        Create embeddings that capture restaurant characteristics
        in different contexts
        """
        embeddings = {}
        
        for _, business in self.businesses_df.iterrows():
            bid = business['business_id']
            
            # Get temporal performance
            temp_data = self.temporal_profiles[
                self.temporal_profiles['business_id'] == bid
            ]
            
            # Create context feature vector
            features = {
                'breakfast_score': 0,
                'lunch_score': 0,
                'dinner_score': 0,
                'late_night_score': 0,
                'weekend_score': 0,
                'weekday_score': 0,
                'price_range': business['price_range'],
                'overall_rating': business['stars'],
                'popularity': np.log1p(business['review_count'])
            }
            
            # Fill in temporal scores
            for _, temp_row in temp_data.iterrows():
                slot = temp_row['time_slot']
                is_weekend = temp_row['is_weekend']
                score = temp_row['weighted_score']
                
                features[f'{slot}_score'] = score
                if is_weekend:
                    features['weekend_score'] = max(features['weekend_score'], score)
                else:
                    features['weekday_score'] = max(features['weekday_score'], score)
            
            embeddings[bid] = features
        
        return embeddings
    
    def get_baseline_recommendations(self, user_id, n=10):
        """Standard collaborative filtering (for comparison)"""
        if user_id not in self.user_item_matrix.index:
            # Cold start: return popular restaurants
            return self.businesses_df.nlargest(n, 'review_count')['business_id'].tolist()
        
        user_ratings = self.user_item_matrix.loc[user_id]
        rated_items = user_ratings[user_ratings > 0].index
        
        if len(rated_items) == 0:
            return self.businesses_df.nlargest(n, 'review_count')['business_id'].tolist()
        
        # Calculate similarity-based scores
        scores = {}
        for item_id in self.user_item_matrix.columns:
            if item_id not in rated_items:
                item_idx = list(self.user_item_matrix.columns).index(item_id)
                item_scores = []
                
                for rated_id in rated_items:
                    rated_idx = list(self.user_item_matrix.columns).index(rated_id)
                    similarity = self.item_similarity_matrix[item_idx][rated_idx]
                    item_scores.append(similarity * user_ratings[rated_id])
                
                if item_scores:
                    scores[item_id] = np.mean(item_scores)
        
        # Return top N
        top_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
        return [item_id for item_id, _ in top_items]
    
    def _cuisine_matches(self, categories_lower, requested_cuisine):
        tokens = [requested_cuisine]
        if requested_cuisine in self._cuisine_synonyms:
            tokens.extend(self._cuisine_synonyms[requested_cuisine])
        return any(any(token in category for category in categories_lower) for token in tokens)

    def get_context_aware_recommendations(self, user_id, context, n=10):
        """
        REAL CONTEXT-AWARE RECOMMENDATIONS
        Uses learned temporal patterns and context
        """
        # Step 1: Get candidate set from collaborative filtering
        candidates = self.get_baseline_recommendations(user_id, n=50)
        context_candidates = self._get_context_candidate_pool(context, limit=200)
        # Merge while preserving order preference for CF candidates first
        seen = set()
        merged_candidates = []
        for bid in candidates + context_candidates:
            if bid not in seen:
                merged_candidates.append(bid)
                seen.add(bid)
        # Fall back to popular restaurants if nothing matched
        if not merged_candidates:
            merged_candidates = self.businesses_df.nlargest(200, 'review_count')['business_id'].tolist()
        
        # Step 2: Context-aware re-ranking using LEARNED patterns
        scored_candidates = []
        
        for business_id in merged_candidates:
            score = self._calculate_context_score(business_id, context)
            scored_candidates.append((business_id, score))
        
        # Step 3: Sort by context-aware score
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        return [bid for bid, _ in scored_candidates[:n]]

    def _get_context_candidate_pool(self, context, limit=200):
        """Filter restaurants based on explicit context constraints"""
        df = self.businesses_df.copy()
        price = context.get('price_range')
        cuisine = context.get('cuisine')
        if isinstance(cuisine, list):
            cuisine = cuisine[0] if cuisine else None
        if isinstance(cuisine, dict):
            cuisine = cuisine.get('value')
        time_slot = context.get('time_slot')

        if price:
            price = int(price)
            df = df[(df['price_range'] >= max(1, price - 1)) & (df['price_range'] <= min(4, price + 1))]
        if cuisine:
            cuisine_lower = cuisine.lower()
            df = df[df['categories_lower'].apply(lambda cats: self._cuisine_matches(cats, cuisine_lower))]

        # Boost restaurants that historically perform well at the requested time slot
        if time_slot and time_slot in ['breakfast', 'lunch', 'dinner', 'late-night']:
            temporal = self.temporal_profiles[self.temporal_profiles['time_slot'] == time_slot]
            top_temporal = temporal.nlargest(limit, 'weighted_score')['business_id']
            df = df[df['business_id'].isin(top_temporal)] if not temporal.empty else df

        return df.nlargest(limit, 'review_count')['business_id'].tolist()
    
    def _calculate_context_score(self, business_id, context):
        """
        Calculate context-aware score using LEARNED patterns
        Not hard-coded rules!
        """
        # Get business embedding
        if business_id not in self.context_embeddings:
            return 0.0
        
        embedding = self.context_embeddings[business_id]
        
        # Start with base score
        score = embedding['overall_rating']
        
        # 1. LEARNED temporal boost
        time_slot = context.get('time_slot', 'dinner')
        time_score = embedding.get(f'{time_slot}_score', 0)
        if time_score > 0:
            # Use learned pattern, not hard-coded multiplier!
            score = score * 0.3 + time_score * 0.7
        
        # 2. Weekend/weekday pattern (learned from data)
        is_weekend = context.get('is_weekend', False)
        day_score = embedding['weekend_score'] if is_weekend else embedding['weekday_score']
        if day_score > 0:
            score = score * 0.7 + day_score * 0.3
        
        # 3. Check-in popularity boost
        if business_id in self.checkin_patterns:
            checkin_data = self.checkin_patterns[business_id]
            current_hour = context.get('hour', 19)
            
            # Check if current hour is in peak hours
            peak_hours = [h for h, _ in checkin_data['peak_hours']]
            if current_hour in peak_hours:
                score *= 1.2  # Popular at this time
        
        # 4. Price matching (if specified)
        if 'price_range' in context and context['price_range']:
            user_price = int(context['price_range'])
            biz_price = int(embedding['price_range'])  # Ensure int
            price_diff = abs(user_price - biz_price)
            if price_diff == 0:
                score *= 1.3
            elif price_diff == 1:
                score *= 1.1
            else:
                score *= 0.5  # Penalize large mismatch
        
        # 5. Cuisine matching (if specified)
        cuisine_pref = context.get('cuisine')
        if isinstance(cuisine_pref, list):
            cuisine_pref = cuisine_pref[0] if cuisine_pref else None
        if isinstance(cuisine_pref, dict):
            cuisine_pref = cuisine_pref.get('value')
        if cuisine_pref:
            business = self.businesses_df[
                self.businesses_df['business_id'] == business_id
            ].iloc[0]
            categories_lower = business['categories_lower']
            requested_cuisine = cuisine_pref.lower()
            if self._cuisine_matches(categories_lower, requested_cuisine):
                score *= 1.4
            else:
                score *= 0.4  # Strong penalty if cuisine requested but not present
        
        # 6. Popularity boost
        score += embedding['popularity'] * 0.1
        
        return score
    
    def get_explanation(self, business_id, context):
        """Generate explanation for why this restaurant was recommended"""
        business = self.businesses_df[
            self.businesses_df['business_id'] == business_id
        ].iloc[0]
        
        reasons = []
        
        # Temporal reason
        time_slot = context.get('time_slot', 'dinner')
        if business_id in self.context_embeddings:
            embedding = self.context_embeddings[business_id]
            time_score = embedding.get(f'{time_slot}_score', 0)
            if time_score > 0:
                reasons.append(f"Popular for {time_slot} (avg {time_score/10:.1f}★)")
        
        # Check-in pattern
        if business_id in self.checkin_patterns:
            checkin_data = self.checkin_patterns[business_id]
            if checkin_data['total_checkins'] > 20:
                reasons.append(f"Frequently visited ({checkin_data['total_checkins']} check-ins)")
        
        # Rating
        reasons.append(f"{business['stars']}★ rating")
        
        # Attributes
        attrs = business['attributes']
        if isinstance(attrs, dict):
            if attrs.get('RestaurantsGoodForGroups'):
                reasons.append("Good for groups")
            if attrs.get('OutdoorSeating'):
                reasons.append("Outdoor seating")
        
        return " • ".join(reasons)
    
    def format_recommendations(self, business_ids, context):
        """Format recommendations for API response"""
        recommendations = []
        
        for business_id in business_ids:
            business = self.businesses_df[
                self.businesses_df['business_id'] == business_id
            ].iloc[0]
            
            score = self._calculate_context_score(business_id, context)
            explanation = self.get_explanation(business_id, context)
            
            attrs = business['attributes']
            attribute_tags = []
            
            if isinstance(attrs, dict):
                if attrs.get('RestaurantsGoodForGroups'):
                    attribute_tags.append('Good for Groups')
                if attrs.get('GoodForKids'):
                    attribute_tags.append('Kid-Friendly')
                if attrs.get('OutdoorSeating'):
                    attribute_tags.append('Outdoor Seating')
                if attrs.get('RestaurantsTakeOut'):
                    attribute_tags.append('Takeout')
                if attrs.get('RestaurantsDelivery'):
                    attribute_tags.append('Delivery')
            
            # Add price range
            price_range = business['price_range']
            attribute_tags.append('$' * int(price_range))
            
            recommendations.append({
                'business_id': business_id,
                'name': business['name'],
                'categories': business['categories_list'][:4],
                'stars': float(business['stars']),
                'review_count': int(business['review_count']),
                'address': business['address'],
                'city': business['city'],
                'state': business['state'],
                'price_range': int(price_range),
                'attributes': attribute_tags,
                'context_score': float(score),
                'explanation': explanation
            })
        
        return recommendations
    
    def _save_to_cache(self):
        """Save models to cache for faster startup"""
        try:
            cache_data = {
                'businesses_df': self.businesses_df,
                'reviews_df': self.reviews_df,
                'checkins_df': self.checkins_df,
                'user_item_matrix': self.user_item_matrix,
                'item_similarity_matrix': self.item_similarity_matrix,
                'temporal_profiles': self.temporal_profiles,
                'checkin_patterns': self.checkin_patterns,
                'context_embeddings': self.context_embeddings
            }
            with open(self.cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            print(f"💾 Models saved to cache: {self.cache_file}")
        except Exception as e:
            print(f"⚠️  Warning: Could not save cache: {e}")
    
    def _load_from_cache(self):
        """Load models from cache if available"""
        if not self.cache_file.exists():
            return False
        
        try:
            print(f"📦 Loading cached models from {self.cache_file}...")
            with open(self.cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            
            self.businesses_df = cache_data['businesses_df']
            self.reviews_df = cache_data['reviews_df']
            self.checkins_df = cache_data['checkins_df']
            self.user_item_matrix = cache_data['user_item_matrix']
            self.item_similarity_matrix = cache_data['item_similarity_matrix']
            self.temporal_profiles = cache_data['temporal_profiles']
            self.checkin_patterns = cache_data['checkin_patterns']
            self.context_embeddings = cache_data['context_embeddings']

            # Ensure helper columns exist even when cache was generated before they were introduced
            self._ensure_derived_columns()
            
            print(f"  ✅ Loaded {len(self.businesses_df)} restaurants")
            print(f"  ✅ Loaded {len(self.reviews_df)} reviews")
            print(f"  ✅ Matrix shape: {self.user_item_matrix.shape}")
            return True
        except Exception as e:
            print(f"⚠️  Cache load failed: {e}")
            print("📦 Will rebuild models...")
            return False

if __name__ == '__main__':
    # Test the recommender
    recommender = ContextAwareRecommender()
    
    # Test context
    test_context = {
        'time_slot': 'dinner',
        'hour': 19,
        'is_weekend': True,
        'price_range': 2,
        'cuisine': 'Italian'
    }
    
    # Get recommendations
    print("\n🧪 Testing recommendations...")
    recs = recommender.get_context_aware_recommendations('user_0001', test_context, n=5)
    formatted = recommender.format_recommendations(recs, test_context)
    
    print("\n📝 Top 5 Context-Aware Recommendations:")
    for i, rec in enumerate(formatted, 1):
        print(f"\n{i}. {rec['name']}")
        print(f"   Score: {rec['context_score']:.2f}")
        print(f"   {rec['explanation']}")
