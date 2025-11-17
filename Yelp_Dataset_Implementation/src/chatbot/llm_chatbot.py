"""
LLM-Powered Conversational Interface for Restaurant Recommendations
Uses GROQ Llama 3.3 70B for natural language understanding
"""

import os
import json
from typing import Dict, List, Optional
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

class RestaurantChatbot:
    """
    Conversational AI for restaurant recommendations
    - Extracts preferences from natural language
    - Guards against off-topic queries
    - Generates natural explanations
    """
    
    def __init__(self):
        self.api_key = os.getenv('GROQ_API_KEY')
        if not self.api_key or self.api_key == 'your_groq_api_key_here':
            print("⚠️  WARNING: GROQ_API_KEY not set!")
            print("   Create a .env file with your GROQ API key")
            print("   Get it from: https://console.groq.com/keys")
            self.client = None
        else:
            self.client = Groq(api_key=self.api_key)
        
        self.conversation_history = []
        self.system_prompt = self._build_system_prompt()
        
    def _build_system_prompt(self):
        """Build the system prompt with restaurant-only guardrails"""
        return """You are a helpful restaurant recommendation assistant. Your ONLY purpose is to help users find restaurants based on their preferences and context.

STRICT RULES:
1. ONLY discuss restaurants, dining, food, and related topics
2. If asked about ANYTHING else (weather, sports, news, math, etc.), politely decline and redirect to restaurants
3. Extract key dining preferences from conversations:
   - Cuisine type (Italian, Chinese, Mexican, etc.)
   - Price range ($, $$, $$$, $$$$)
   - Occasion (casual, romantic, business, family, celebration)
   - Time/meal (breakfast, lunch, dinner, late-night)
   - Party size and special needs (kids, dietary restrictions, accessibility)
   - Ambience preferences (quiet, lively, outdoor, etc.)

4. Be conversational but stay focused on restaurants
5. Ask clarifying questions if preferences are unclear
6. When you have enough information, respond with: "EXTRACT_PREFERENCES: {json_object}"

EXAMPLE RESPONSES:

User: "I want Italian food tonight"
You: "Great choice! I can help with Italian restaurants. A few quick questions:
- What's your budget? ($, $$, $$$, or $$$$)
- How many people?
- Any preference for ambience (romantic, casual, lively)?"

User: "What's the weather today?"
You: "I'm specifically designed to help you find great restaurants! I can't check the weather, but if you're concerned about it, I can recommend restaurants with:
- Covered outdoor seating
- Indoor dining
- Quick takeout options
What type of food are you interested in?"

User: "Solve this math problem: 2+2"
You: "I'm here specifically for restaurant recommendations! I can't help with math problems, but I can help you find:
- Quick lunch spots
- Dinner reservations
- Late-night eats
What kind of restaurant are you looking for?"

Remember: ONLY restaurants. Be helpful but firm about staying on topic."""

    def chat(self, user_message: str, context: Optional[Dict] = None) -> Dict:
        """
        Process user message and return response
        Returns: {
            'response': str,  # Bot response
            'preferences': dict or None,  # Extracted preferences if ready
            'is_restaurant_query': bool  # Whether query is restaurant-related
        }
        """
        if not self.client:
            return {
                'response': "⚠️ GROQ API not configured. Please set GROQ_API_KEY in .env file.",
                'preferences': None,
                'is_restaurant_query': False
            }
        
        # Add user message to history
        self.conversation_history.append({
            'role': 'user',
            'content': user_message
        })
        
        # Build messages for API
        messages = [
            {'role': 'system', 'content': self.system_prompt}
        ] + self.conversation_history[-10:]  # Keep last 10 messages for context
        
        try:
            import time
            api_start = time.time()
            
            # Call GROQ API
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                temperature=0.5,  # Lower temperature for more focused responses
                max_tokens=150,  # Even shorter for faster responses
                top_p=0.9
            )
            
            api_time = time.time() - api_start
            print(f"  ⏱️  GROQ API call took: {api_time:.2f}s")
            
            bot_response = response.choices[0].message.content
            
            # Add to history
            self.conversation_history.append({
                'role': 'assistant',
                'content': bot_response
            })
            
            # Check if preferences should be extracted
            preferences = self._extract_preferences(bot_response, user_message)
            is_restaurant_query = self._is_restaurant_query(user_message, bot_response)
            
            return {
                'response': bot_response,
                'preferences': preferences,
                'is_restaurant_query': is_restaurant_query
            }
            
        except TimeoutError:
            return {
                'response': "⏱️ Request timed out. Please try again with a shorter message.",
                'preferences': None,
                'is_restaurant_query': False
            }
        except Exception as e:
            error_msg = str(e)
            if "rate_limit" in error_msg.lower():
                return {
                    'response': "⚠️ API rate limit reached. Please wait a moment and try again.",
                    'preferences': None,
                    'is_restaurant_query': False
                }
            elif "api_key" in error_msg.lower() or "authentication" in error_msg.lower():
                return {
                    'response': "⚠️ API authentication error. Please check your GROQ API key.",
                    'preferences': None,
                    'is_restaurant_query': False
                }
            else:
                return {
                    'response': f"Sorry, I encountered an error. Please try again. (Error: {error_msg[:100]})",
                    'preferences': None,
                    'is_restaurant_query': False
                }
    
    def _extract_preferences(self, bot_response: str, user_message: str) -> Optional[Dict]:
        """Extract structured preferences from conversation"""
        # Check if bot signaled to extract
        if 'EXTRACT_PREFERENCES:' in bot_response:
            try:
                json_str = bot_response.split('EXTRACT_PREFERENCES:')[1].strip()
                return json.loads(json_str)
            except:
                pass
        
        # Fallback: Simple keyword extraction
        preferences = {}
        
        user_lower = user_message.lower()
        
        # Cuisine detection
        cuisines = [
            'italian', 'chinese', 'mexican', 'japanese', 'indian', 'american',
            'thai', 'french', 'korean', 'vietnamese', 'greek', 'mediterranean',
            'bakery', 'dessert', 'seafood', 'pizza', 'bbq', 'barbecue',
            'vegan', 'vegetarian', 'burger', 'steakhouse', 'sushi'
        ]
        for cuisine in cuisines:
            if cuisine in user_lower:
                preferences['cuisine'] = cuisine.capitalize()
                break
        
        # Price detection
        if '$$$' in user_message or 'expensive' in user_lower or 'upscale' in user_lower or 'fine dining' in user_lower:
            preferences['price_range'] = 3
        elif '$$' in user_message or 'moderate' in user_lower or 'mid-range' in user_lower:
            preferences['price_range'] = 2
        elif '$' in user_message or any(word in user_lower for word in ['cheap', 'budget', 'affordable', 'cheaper', 'less expensive', 'inexpensive']):
            preferences['price_range'] = 1
        
        # Meal time detection
        if 'breakfast' in user_lower or 'morning' in user_lower:
            preferences['time_slot'] = 'breakfast'
        elif 'lunch' in user_lower or 'afternoon' in user_lower:
            preferences['time_slot'] = 'lunch'
        elif 'dinner' in user_lower or 'evening' in user_lower or 'tonight' in user_lower:
            preferences['time_slot'] = 'dinner'
        elif 'late' in user_lower or 'night' in user_lower:
            preferences['time_slot'] = 'late-night'
        
        # Occasion detection
        if 'romantic' in user_lower or 'date' in user_lower:
            preferences['occasion'] = 'romantic'
        elif 'family' in user_lower or 'kids' in user_lower:
            preferences['occasion'] = 'family'
        elif 'business' in user_lower or 'meeting' in user_lower:
            preferences['occasion'] = 'business'
        elif 'casual' in user_lower:
            preferences['occasion'] = 'casual'
        
        return preferences if preferences else None
    
    def _is_restaurant_query(self, user_message: str, bot_response: str) -> bool:
        """Check if query is restaurant-related"""
        restaurant_keywords = [
            'restaurant', 'food', 'eat', 'dinner', 'lunch', 'breakfast',
            'cuisine', 'dining', 'meal', 'menu', 'reservation'
        ]
        
        off_topic_keywords = [
            'weather', 'news', 'sports', 'movie', 'politics', 
            'math', 'calculate', 'science', 'history'
        ]
        
        user_lower = user_message.lower()
        
        # Check for off-topic keywords
        for keyword in off_topic_keywords:
            if keyword in user_lower:
                return False
        
        # Check for restaurant keywords
        for keyword in restaurant_keywords:
            if keyword in user_lower:
                return True
        
        # If bot is declining to help, it's off-topic
        decline_phrases = ["i can't", "i'm here specifically", "i'm designed to help"]
        for phrase in decline_phrases:
            if phrase.lower() in bot_response.lower():
                return False
        
        return True
    
    def generate_recommendation_response(self, recommendations: List[Dict], context: Dict) -> str:
        """Generate natural language response for recommendations"""
        if not self.client:
            return self._format_simple_recommendations(recommendations, context)
        
        # Build prompt for natural response
        rec_summary = "\n".join([
            f"{i+1}. {rec['name']} - {rec['stars']}★ - {', '.join(rec['categories'][:2])}"
            for i, rec in enumerate(recommendations[:5])
        ])
        
        prompt = f"""Based on the user's preferences for {context.get('time_slot', 'dining')}, here are the top recommendations:

{rec_summary}

Generate a friendly, conversational response that:
1. Acknowledges their preferences
2. Highlights 2-3 top recommendations with brief reasons
3. Mentions any standout features
4. Keeps it concise (3-4 sentences max)

Response:"""

        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{'role': 'user', 'content': prompt}],
                temperature=0.8,
                max_tokens=200
            )
            return response.choices[0].message.content
        except:
            return self._format_simple_recommendations(recommendations, context)
    
    def _format_simple_recommendations(self, recommendations: List[Dict], context: Dict) -> str:
        """Fallback formatting without LLM"""
        if not recommendations:
            return "I couldn't find any restaurants matching your preferences. Try adjusting your criteria?"
        
        response = f"Great! I found some excellent options for {context.get('time_slot', 'dining')}:\n\n"
        
        for i, rec in enumerate(recommendations[:3], 1):
            response += f"{i}. **{rec['name']}** ({rec['stars']}★)\n"
            response += f"   {rec['explanation']}\n"
            response += f"   {', '.join(rec['categories'][:3])}\n\n"
        
        return response
    
    def reset_conversation(self):
        """Reset conversation history"""
        self.conversation_history = []

if __name__ == '__main__':
    # Test the chatbot
    chatbot = RestaurantChatbot()
    
    print("🤖 Restaurant Recommendation Chatbot")
    print("=" * 50)
    
    # Test conversations
    test_messages = [
        "I'm looking for Italian food tonight",
        "What's the weather like?",
        "Around $50 for two people, something romantic",
        "What's 2+2?"
    ]
    
    for msg in test_messages:
        print(f"\n👤 User: {msg}")
        result = chatbot.chat(msg)
        print(f"🤖 Bot: {result['response']}")
        if result['preferences']:
            print(f"📋 Extracted: {result['preferences']}")
        print(f"🎯 Restaurant query: {result['is_restaurant_query']}")
