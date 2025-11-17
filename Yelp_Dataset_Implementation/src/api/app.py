"""
Restaurant Recommendation System - Main Flask Application
TRUE Context-Aware System with LLM Conversational Interface

Architecture:
- Context-aware recommendation engine (learned temporal patterns)
- GROQ Llama 3.3 70B conversational interface
- Natural language preference extraction
- Explainable recommendations
"""

from flask import Flask, request, jsonify, session, send_from_directory
from flask_cors import CORS
from datetime import datetime
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
import secrets

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import our modules
from recommender.context_recommender import ContextAwareRecommender
from chatbot.llm_chatbot import RestaurantChatbot

# Load environment variables
load_dotenv()

# Get paths
BASE_DIR = Path(__file__).parent.parent.parent
TEMPLATE_DIR = BASE_DIR / 'templates'
STATIC_DIR = BASE_DIR / 'static'
DATA_DIR = BASE_DIR / 'data'
CACHE_DIR = BASE_DIR / 'models_cache'

app = Flask(__name__, 
            template_folder=str(TEMPLATE_DIR),
            static_folder=str(STATIC_DIR),
            static_url_path='/static')
app.secret_key = os.getenv('SECRET_KEY', secrets.token_hex(32))
CORS(app, supports_credentials=True)

# Initialize systems
print("🚀 Initializing Restaurant Recommendation System...")
recommender = ContextAwareRecommender(data_dir=str(DATA_DIR), cache_dir=str(CACHE_DIR))
chatbot = RestaurantChatbot()
print("✅ System ready!\n")

# Store conversation sessions
user_sessions = {}

def _quick_match_preferences(message):
    """Fast pattern matching for common queries - bypasses LLM"""
    import re
    message_lower = message.lower()
    normalized = re.sub(r"\s+", " ", message_lower)

    def mentions_no_budget(text: str) -> bool:
        negative_budget_phrases = [
            'no budget',
            'no specific budget',
            'no particular budget',
            "don't have a budget",
            "don't care about budget",
            'any budget',
            'whatever budget'
        ]
        return any(phrase in text for phrase in negative_budget_phrases)

    # Extract cuisine
    cuisines = ['italian', 'chinese', 'mexican', 'indian', 'american', 'japanese', 'thai', 'french', 'korean', 'vietnamese']
    cuisine = next((c for c in cuisines if c in message_lower), None)
    
    # Extract meal time
    time_slot = 'dinner'  # default
    if any(word in message_lower for word in ['breakfast', 'morning']):
        time_slot = 'breakfast'
    elif any(word in message_lower for word in ['lunch', 'noon']):
        time_slot = 'lunch'
    elif any(word in message_lower for word in ['late night', 'late-night', 'nightcap', 'midnight']):
        time_slot = 'late-night'
    elif any(word in message_lower for word in ['dinner', 'evening', 'tonight']):
        time_slot = 'dinner'
    
    # Extract party size (defaults to 2)
    party_size = 2
    solo_patterns = ['dine alone', 'eating alone', 'just me', 'by myself', 'solo']
    if any(phrase in normalized for phrase in solo_patterns):
        party_size = 1
    else:
        match = re.search(r"(\d+)\s+(people|persons|guests|friends)", message_lower)
        if match:
            try:
                party_size = max(1, int(match.group(1)))
            except ValueError:
                party_size = 2

    # Extract price range
    price_range = None
    if not mentions_no_budget(normalized):
        if '$$$$' in message_lower or 'fine dining' in message_lower:
            price_range = 4
        elif '$$$' in message_lower or 'upscale' in message_lower or 'expensive' in message_lower:
            price_range = 3
        elif '$$' in message_lower or 'moderate' in message_lower or 'mid-range' in message_lower:
            price_range = 2
        elif any(word in message_lower for word in ['budget-friendly', 'budget friendly', 'cheap', 'cheaper', 'affordable', 'inexpensive', 'less expensive', '$']):
            price_range = 1

    # Only return quick match if we captured useful preferences
    has_actionable_preference = any([
        cuisine is not None,
        price_range is not None,
        time_slot != 'dinner'
    ])
    
    if has_actionable_preference:
        from datetime import datetime
        now = datetime.now()
        
        context = {
            'time_slot': time_slot,
            'hour': now.hour,
            'is_weekend': now.weekday() >= 5,
            'price_range': price_range,
            'cuisine': cuisine,
            'party_size': party_size
        }
        
        # Generate response message
        parts = []
        if cuisine:
            parts.append(f"{cuisine.capitalize()} cuisine")
        if price_range:
            price_str = '$' * price_range
            parts.append(f"{price_str} price range")
        if time_slot != 'dinner':
            parts.append(f"{time_slot}")
        
        message_text = "Great! I found some {} restaurants for you:".format(' '.join(parts) if parts else '')
        
        return {
            'context': context,
            'message': message_text
        }
    
    return None

# Serve frontend files
@app.route('/')
def index():
    """Serve the main HTML page"""
    return send_from_directory(TEMPLATE_DIR, 'index.html')

@app.route('/static/<path:path>')
def serve_static(path):
    """Serve static files (CSS, JS, etc.)"""
    return send_from_directory(STATIC_DIR, path)

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'message': 'Context-Aware Restaurant Recommendation System',
        'dataset': {
            'restaurants': len(recommender.businesses_df),
            'reviews': len(recommender.reviews_df),
            'users': len(recommender.user_item_matrix.index),
            'sparsity': f"{(1 - recommender.user_item_matrix.astype(bool).sum().sum() / (recommender.user_item_matrix.shape[0] * recommender.user_item_matrix.shape[1])):.2%}"
        },
        'features': [
            'Context-aware recommendations',
            'Temporal pattern learning',
            'Check-in analysis',
            'LLM conversational interface',
            'Explainable recommendations'
        ]
    })

@app.route('/api/chat', methods=['POST'])
def chat():
    """
    Conversational interface endpoint
    Handles natural language queries about restaurants
    """
    import time
    import re
    start_time = time.time()
    
    try:
        data = request.json
        user_message = data.get('message', '')
        session_id = data.get('session_id', 'default')
        
        if not user_message:
            return jsonify({'error': 'No message provided'}), 400
        
        print(f"\n⏱️  [TIMING] Chat request received: '{user_message[:50]}...'")
        
        # Quick pattern matching for common queries - BYPASS LLM for speed
        quick_response = _quick_match_preferences(user_message)
        
        if quick_response:
            print(f"⚡ [FAST PATH] Using quick pattern matching")
            context = quick_response['context']
            
            # Get recommendations immediately
            rec_start = time.time()
            user_id = data.get('user_id', 'user_0001')
            recommendations = recommender.get_context_aware_recommendations(
                user_id, context, n=5
            )
            formatted_recs = recommender.format_recommendations(recommendations, context)
            rec_time = time.time() - rec_start
            print(f"⏱️  [TIMING] Recommendations took: {rec_time:.2f}s")
            
            total_time = time.time() - start_time
            print(f"⏱️  [TIMING] Total request time: {total_time:.2f}s\n")
            
            return jsonify({
                'response': quick_response['message'],
                'recommendations': formatted_recs,
                'context': context,
                'is_restaurant_query': True,
                'session_id': session_id
            })
        
        # Fallback to LLM for complex queries
        print(f"🤖 [LLM PATH] Using LLM for complex query")
        
        # Get or create chatbot for this session
        if session_id not in user_sessions:
            user_sessions[session_id] = RestaurantChatbot()
        
        session_chatbot = user_sessions[session_id]
        
        # Process message
        llm_start = time.time()
        result = session_chatbot.chat(user_message)
        llm_time = time.time() - llm_start
        print(f"⏱️  [TIMING] LLM response took: {llm_time:.2f}s")
        
        response = {
            'response': result['response'],  # Frontend expects 'response' key
            'is_restaurant_query': result['is_restaurant_query'],
            'session_id': session_id
        }
        
        # If preferences were extracted, get recommendations
        if result['preferences'] and result['is_restaurant_query']:
            rec_start = time.time()
            
            # Build context from extracted preferences
            context = build_context_from_preferences(result['preferences'])
            
            # Get context-aware recommendations
            user_id = data.get('user_id', 'user_0001')  # Default user for demo
            recommendations = recommender.get_context_aware_recommendations(
                user_id, context, n=10
            )
            
            # Format recommendations
            formatted_recs = recommender.format_recommendations(recommendations, context)
            
            rec_time = time.time() - rec_start
            print(f"⏱️  [TIMING] Recommendations took: {rec_time:.2f}s")
            
            response['recommendations'] = formatted_recs
            response['context'] = context
        
        total_time = time.time() - start_time
        print(f"⏱️  [TIMING] Total request time: {total_time:.2f}s\n")
        
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Error in chat endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommendations', methods=['POST'])
def get_recommendations():
    """
    Direct recommendation endpoint (non-conversational)
    For structured queries with explicit preferences
    """
    try:
        data = request.json
        user_id = data.get('user_id', 'user_0001')
        
        # Build context from request
        context = {
            'time_slot': data.get('time_slot', 'dinner'),
            'hour': data.get('hour', datetime.now().hour),
            'is_weekend': data.get('is_weekend', datetime.now().weekday() >= 5),
            'price_range': data.get('price_range'),
            'cuisine': data.get('cuisine'),
            'occasion': data.get('occasion'),
            'party_size': data.get('party_size', 2)
        }
        
        # Get recommendations
        model_type = data.get('model', 'context-aware')
        
        if model_type == 'baseline':
            # Baseline collaborative filtering
            recommendations = recommender.get_baseline_recommendations(user_id, n=10)
        else:
            # Context-aware recommendations
            recommendations = recommender.get_context_aware_recommendations(
                user_id, context, n=10
            )
        
        # Format recommendations
        formatted_recs = recommender.format_recommendations(recommendations, context)
        
        return jsonify({
            'recommendations': formatted_recs,
            'context': context,
            'model': model_type
        })
        
    except Exception as e:
        print(f"❌ Error in recommendations endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/compare', methods=['POST'])
def compare_models():
    """
    Compare baseline vs context-aware recommendations
    Shows the improvement from context-awareness
    """
    try:
        data = request.json
        user_id = data.get('user_id', 'user_0001')
        
        # Build context
        context = {
            'time_slot': data.get('time_slot', 'dinner'),
            'hour': data.get('hour', datetime.now().hour),
            'is_weekend': data.get('is_weekend', datetime.now().weekday() >= 5),
            'price_range': data.get('price_range'),
            'cuisine': data.get('cuisine'),
            'occasion': data.get('occasion'),
            'party_size': data.get('party_size', 2)
        }
        
        # Get baseline recommendations
        baseline_recs = recommender.get_baseline_recommendations(user_id, n=10)
        baseline_formatted = recommender.format_recommendations(baseline_recs, context)
        
        # Get context-aware recommendations
        context_recs = recommender.get_context_aware_recommendations(user_id, context, n=10)
        context_formatted = recommender.format_recommendations(context_recs, context)
        
        return jsonify({
            'baseline': {
                'recommendations': baseline_formatted,
                'description': 'Standard collaborative filtering (no context)'
            },
            'context_aware': {
                'recommendations': context_formatted,
                'description': 'Context-aware with learned temporal patterns'
            },
            'context': context,
            'improvements': {
                'note': 'Context-aware model considers time patterns, check-in data, and learned preferences',
                'benefits': [
                    'Recommendations appropriate for current time',
                    'Uses historical popularity patterns',
                    'Considers occasion and party size',
                    'Explainable with reasons'
                ]
            }
        })
        
    except Exception as e:
        print(f"❌ Error in compare endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/restaurant/<business_id>', methods=['GET'])
def get_restaurant_details(business_id):
    """Get detailed information about a specific restaurant"""
    try:
        business = recommender.businesses_df[
            recommender.businesses_df['business_id'] == business_id
        ]
        
        if len(business) == 0:
            return jsonify({'error': 'Restaurant not found'}), 404
        
        business = business.iloc[0]
        
        # Get temporal profile
        temporal_profile = recommender.temporal_profiles[
            recommender.temporal_profiles['business_id'] == business_id
        ].to_dict('records')
        
        # Get check-in pattern
        checkin_pattern = recommender.checkin_patterns.get(business_id, {})
        
        return jsonify({
            'business_id': business_id,
            'name': business['name'],
            'categories': business['categories_list'],
            'stars': float(business['stars']),
            'review_count': int(business['review_count']),
            'address': business['address'],
            'city': business['city'],
            'state': business['state'],
            'price_range': int(business['price_range']),
            'attributes': business['attributes'],
            'temporal_profile': temporal_profile,
            'checkin_pattern': checkin_pattern
        })
        
    except Exception as e:
        print(f"❌ Error in restaurant details: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/reset', methods=['POST'])
def reset_conversation():
    """Reset conversation for a session"""
    try:
        data = request.json
        session_id = data.get('session_id', 'default')
        
        if session_id in user_sessions:
            user_sessions[session_id].reset_conversation()
        
        return jsonify({'message': 'Conversation reset', 'session_id': session_id})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def build_context_from_preferences(preferences):
    """Convert extracted preferences to context dict"""
    current_time = datetime.now()
    
    def _normalize_time_slot(prefs):
        for key in ['time_slot', 'time', 'meal']:
            value = prefs.get(key)
            if value:
                normalized = value.lower()
                if 'breakfast' in normalized:
                    return 'breakfast'
                if 'lunch' in normalized or 'noon' in normalized:
                    return 'lunch'
                if 'late' in normalized or 'night' in normalized:
                    return 'late-night'
                return 'dinner'
        return 'dinner'

    context = {
        'time_slot': _normalize_time_slot(preferences),
        'hour': current_time.hour,
        'is_weekend': current_time.weekday() >= 5,
        'price_range': preferences.get('price_range'),
        'cuisine': preferences.get('cuisine'),
        'occasion': preferences.get('occasion'),
        'party_size': preferences.get('party_size', 2)
    }

    # Normalize party size when it is a string like "1-2" or "solo"
    party_size_value = context.get('party_size')
    if isinstance(party_size_value, str):
        import re
        digits = re.findall(r'\d+', party_size_value)
        if digits:
            context['party_size'] = max(1, int(digits[0]))
        elif 'solo' in party_size_value.lower() or 'alone' in party_size_value.lower():
            context['party_size'] = 1
        else:
            context['party_size'] = 2

    
    # Handle price range conversion
    if isinstance(context['price_range'], str):
        price_map = {'$': 1, '$$': 2, '$$$': 3, '$$$$': 4}
        raw_value = context['price_range'].strip()
        normalized = raw_value.lower()
        context['price_range'] = price_map.get(raw_value) or price_map.get(raw_value.upper())
        if context['price_range'] is None:
            descriptor_map = {
                'cheap': 1,
                'budget': 1,
                'affordable': 1,
                'moderate': 2,
                'mid': 2,
                'expensive': 3,
                'upscale': 3,
                'fine dining': 4,
                'luxury': 4
            }
            context['price_range'] = descriptor_map.get(normalized, 2)
    
    cuisine_value = context.get('cuisine')
    if isinstance(cuisine_value, list):
        cuisine_value = cuisine_value[0] if cuisine_value else None
    elif isinstance(cuisine_value, dict):
        cuisine_value = cuisine_value.get('value')
    if isinstance(cuisine_value, str):
        context['cuisine'] = cuisine_value.strip()
    else:
        context['cuisine'] = cuisine_value
    
    return context

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🍽️  RESTAURANT RECOMMENDATION SYSTEM")
    print("="*60)
    print("🧠 Context-Aware Engine: ACTIVE")
    print("💬 LLM Chatbot (Llama 3.3 70B): ACTIVE")
    print("📊 Dataset: 3000 restaurants, 166K reviews")
    print("="*60)
    print("\n🌐 Starting server on http://localhost:8080")
    print("📖 API Documentation:")
    print("  - GET  /api/health          - System status")
    print("  - POST /api/chat            - Conversational interface")
    print("  - POST /api/recommendations - Direct recommendations")
    print("  - POST /api/compare         - Compare models")
    print("  - GET  /api/restaurant/:id  - Restaurant details")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=8080)
