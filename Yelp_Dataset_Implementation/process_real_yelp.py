"""
Process Real Yelp Academic Dataset
Filters and creates a manageable subset focused on restaurants
"""

import json
import random
from pathlib import Path
from collections import defaultdict
import sys

def process_yelp_dataset(source_dir, target_cities=['Philadelphia', 'Nashville', 'Tampa'], max_businesses=1000, max_reviews_per_business=100):
    """
    Process full Yelp academic dataset into a restaurant-focused subset
    
    Args:
        source_dir: Directory containing yelp_academic_dataset_*.json files
        target_cities: Cities to include
        max_businesses: Maximum number of restaurants to include
        max_reviews_per_business: Maximum reviews per restaurant
    """
    
    source_path = Path(source_dir)
    data_dir = Path('data')
    data_dir.mkdir(exist_ok=True)
    
    print("🔍 Processing Real Yelp Academic Dataset...")
    print("=" * 60)
    
    # Step 1: Filter restaurants from businesses
    print("\n📊 Step 1: Filtering restaurants from businesses...")
    business_file = source_path / 'yelp_academic_dataset_business.json'
    
    if not business_file.exists():
        print(f"❌ File not found: {business_file}")
        print("\nPlease download Yelp dataset from:")
        print("https://www.yelp.com/dataset")
        return False
    
    restaurants = []
    restaurant_ids = set()
    
    with open(business_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i % 10000 == 0:
                print(f"  Processed {i} businesses, found {len(restaurants)} restaurants...")
            
            try:
                business = json.loads(line)
                
                # Filter: must be restaurant in target cities
                if business.get('categories'):
                    categories = business['categories'].lower() if business['categories'] else ''
                    city = business.get('city', '')
                    
                    is_restaurant = any(keyword in categories for keyword in 
                                       ['restaurant', 'food', 'cafe', 'pizza', 'bar', 'grill'])
                    is_target_city = city in target_cities
                    is_open = business.get('is_open', 0) == 1
                    has_reviews = business.get('review_count', 0) > 5
                    
                    if is_restaurant and is_target_city and is_open and has_reviews:
                        restaurants.append(business)
                        restaurant_ids.add(business['business_id'])
                        
                        if len(restaurants) >= max_businesses:
                            break
                            
            except json.JSONDecodeError:
                continue
    
    print(f"\n✅ Found {len(restaurants)} restaurants")
    
    # Save businesses
    with open(data_dir / 'yelp_businesses.json', 'w', encoding='utf-8') as f:
        for resto in restaurants:
            f.write(json.dumps(resto) + '\n')
    
    print(f"💾 Saved to data/yelp_businesses.json")
    
    # Step 2: Filter reviews for these restaurants
    print("\n📊 Step 2: Filtering reviews for selected restaurants...")
    review_file = source_path / 'yelp_academic_dataset_review.json'
    
    if not review_file.exists():
        print(f"❌ File not found: {review_file}")
        return False
    
    reviews_by_business = defaultdict(list)
    
    with open(review_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i % 50000 == 0:
                print(f"  Processed {i} reviews, kept {sum(len(v) for v in reviews_by_business.values())}...")
            
            try:
                review = json.loads(line)
                business_id = review.get('business_id')
                
                if business_id in restaurant_ids:
                    if len(reviews_by_business[business_id]) < max_reviews_per_business:
                        reviews_by_business[business_id].append(review)
                        
            except json.JSONDecodeError:
                continue
    
    # Flatten and save reviews
    all_reviews = []
    for reviews in reviews_by_business.values():
        all_reviews.extend(reviews)
    
    with open(data_dir / 'yelp_reviews.json', 'w', encoding='utf-8') as f:
        for review in all_reviews:
            f.write(json.dumps(review) + '\n')
    
    print(f"\n✅ Found {len(all_reviews)} reviews")
    print(f"💾 Saved to data/yelp_reviews.json")
    
    # Step 3: Filter check-ins
    print("\n📊 Step 3: Filtering check-ins...")
    checkin_file = source_path / 'yelp_academic_dataset_checkin.json'
    
    checkins = []
    if checkin_file.exists():
        with open(checkin_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    checkin = json.loads(line)
                    if checkin.get('business_id') in restaurant_ids:
                        checkins.append(checkin)
                except json.JSONDecodeError:
                    continue
        
        with open(data_dir / 'yelp_checkins.json', 'w', encoding='utf-8') as f:
            for checkin in checkins:
                f.write(json.dumps(checkin) + '\n')
        
        print(f"✅ Found {len(checkins)} check-in records")
        print(f"💾 Saved to data/yelp_checkins.json")
    else:
        print("⚠️  Check-in file not found, skipping...")
    
    print("\n" + "=" * 60)
    print("✅ Dataset processing complete!")
    print(f"📊 Summary:")
    print(f"   - Restaurants: {len(restaurants)}")
    print(f"   - Reviews: {len(all_reviews)}")
    print(f"   - Check-ins: {len(checkins)}")
    print(f"   - Cities: {', '.join(target_cities)}")
    
    return True

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 process_real_yelp.py <path_to_yelp_dataset>")
        print("\nExample:")
        print("  python3 process_real_yelp.py ~/Downloads/yelp_dataset")
        print("\nDownload Yelp dataset from: https://www.yelp.com/dataset")
        sys.exit(1)
    
    source_dir = sys.argv[1]
    process_yelp_dataset(source_dir)
