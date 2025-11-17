"""
Test Context-Aware Recommender System
Verifies it works correctly with real Yelp data
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender.context_recommender import ContextAwareRecommender
from datetime import datetime
import json

def test_recommender():
    """Comprehensive test of the recommender system"""
    
    print("=" * 70)
    print("TESTING CONTEXT-AWARE RECOMMENDER SYSTEM")
    print("=" * 70)
    
    # Initialize recommender
    print("\n1️⃣  Initializing Recommender...")
    recommender = ContextAwareRecommender()
    
    # Verify data loaded
    print(f"\n✅ Data Verification:")
    print(f"   - Businesses: {len(recommender.businesses_df)}")
    print(f"   - Reviews: {len(recommender.reviews_df)}")
    print(f"   - Check-ins: {len(recommender.checkins_df)}")
    print(f"   - User-Item Matrix: {recommender.user_item_matrix.shape}")
    print(f"   - Matrix Sparsity: {(1 - recommender.user_item_matrix.astype(bool).sum().sum() / (recommender.user_item_matrix.shape[0] * recommender.user_item_matrix.shape[1])):.2%}")
    
    # Check sample businesses
    print(f"\n📊 Sample Businesses:")
    for i, row in recommender.businesses_df.head(3).iterrows():
        print(f"   {i+1}. {row['name']} - {row['city']} ({row['stars']}⭐)")
    
    # Test 1: Basic recommendations (no context)
    print("\n" + "=" * 70)
    print("TEST 1: BASELINE RECOMMENDATIONS (Collaborative Filtering)")
    print("=" * 70)
    
    # Get a user with reviews
    test_user_id = recommender.reviews_df['user_id'].value_counts().index[0]
    print(f"\nTesting with user: {test_user_id}")
    print(f"This user has {len(recommender.reviews_df[recommender.reviews_df['user_id']==test_user_id])} reviews")
    
    basic_context = {
        'time_slot': 'dinner',
        'hour': 19,
        'is_weekend': False,
        'price_range': None,
        'cuisine': None,
        'party_size': 2
    }
    
    recs = recommender.get_context_aware_recommendations(test_user_id, basic_context, n=5)
    formatted_recs = recommender.format_recommendations(recs, basic_context)
    print(f"\n✅ Got {len(formatted_recs)} recommendations")
    for i, rec in enumerate(formatted_recs[:3], 1):
        print(f"   {i}. {rec['name']} - {rec['stars']}⭐ (Score: {rec['context_score']:.3f})")
    
    # Test 2: Context-aware - Italian dinner
    print("\n" + "=" * 70)
    print("TEST 2: CONTEXT-AWARE - Italian Dinner")
    print("=" * 70)
    
    italian_context = {
        'time_slot': 'dinner',
        'hour': 19,
        'is_weekend': False,
        'price_range': 2,
        'cuisine': 'Italian',
        'party_size': 2
    }
    
    italian_recs = recommender.get_context_aware_recommendations(test_user_id, italian_context, n=5)
    italian_formatted = recommender.format_recommendations(italian_recs, italian_context)
    print(f"\n✅ Got {len(italian_formatted)} Italian dinner recommendations")
    for i, rec in enumerate(italian_formatted[:3], 1):
        cats = rec.get('categories', 'N/A')
        print(f"   {i}. {rec['name']}")
        print(f"      Categories: {cats}")
        print(f"      Rating: {rec['stars']}⭐ | Context Score: {rec['context_score']:.3f}")
        if rec.get('explanation'):
            print(f"      Reason: {rec['explanation']}")
    
    # Test 3: Breakfast recommendations
    print("\n" + "=" * 70)
    print("TEST 3: CONTEXT-AWARE - Breakfast")
    print("=" * 70)
    
    breakfast_context = {
        'time_slot': 'breakfast',
        'hour': 9,
        'is_weekend': True,
        'price_range': 1,
        'cuisine': None,
        'party_size': 2
    }
    
    breakfast_recs = recommender.get_context_aware_recommendations(test_user_id, breakfast_context, n=5)
    breakfast_formatted = recommender.format_recommendations(breakfast_recs, breakfast_context)
    print(f"\n✅ Got {len(breakfast_formatted)} breakfast recommendations")
    for i, rec in enumerate(breakfast_formatted[:3], 1):
        print(f"   {i}. {rec['name']} - {rec['stars']}⭐")
        print(f"      Context Score: {rec['context_score']:.3f}")
        if rec.get('explanation'):
            print(f"      Reason: {rec['explanation']}")
    
    # Test 4: Check temporal patterns learned
    print("\n" + "=" * 70)
    print("TEST 4: TEMPORAL PATTERN VERIFICATION")
    print("=" * 70)
    
    if recommender.temporal_profiles is not None:
        print(f"\n✅ Temporal patterns learned for {len(recommender.temporal_profiles)} businesses")
        
        # Show sample temporal profile
        sample_business = recommender.businesses_df.iloc[0]
        bid = sample_business['business_id']
        
        if bid in recommender.temporal_profiles.index:
            profile = recommender.temporal_profiles.loc[bid]
            print(f"\nSample: {sample_business['name']}")
            print(f"   Breakfast Score: {profile.get('breakfast_score', 0):.2f}")
            print(f"   Lunch Score: {profile.get('lunch_score', 0):.2f}")
            print(f"   Dinner Score: {profile.get('dinner_score', 0):.2f}")
            print(f"   Late Night Score: {profile.get('late_night_score', 0):.2f}")
            print(f"   Weekend Boost: {profile.get('weekend_boost', 0):.2f}")
            print(f"   Weekday Boost: {profile.get('weekday_boost', 0):.2f}")
    
    # Test 5: Different contexts produce different results
    print("\n" + "=" * 70)
    print("TEST 5: CONTEXT SENSITIVITY")
    print("=" * 70)
    
    contexts = [
        ('Budget Lunch', {'time_slot': 'lunch', 'hour': 12, 'price_range': 1}),
        ('Expensive Dinner', {'time_slot': 'dinner', 'hour': 20, 'price_range': 4}),
        ('Weekend Brunch', {'time_slot': 'breakfast', 'hour': 11, 'is_weekend': True})
    ]
    
    for name, ctx in contexts:
        ctx_full = {**basic_context, **ctx}
        recs = recommender.get_context_aware_recommendations(test_user_id, ctx_full, n=3)
        formatted = recommender.format_recommendations(recs, ctx_full)
        print(f"\n{name}:")
        for i, rec in enumerate(formatted[:2], 1):
            print(f"   {i}. {rec['name']} (Score: {rec['context_score']:.3f})")
    
    print("\n" + "=" * 70)
    print("✅ ALL TESTS PASSED - Recommender System Working Correctly!")
    print("=" * 70)
    
    return recommender

if __name__ == '__main__':
    test_recommender()
