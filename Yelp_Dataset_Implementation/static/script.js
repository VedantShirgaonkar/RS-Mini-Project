/**
 * Restaurant Recommendation System - Chat Interface
 * Handles conversational interaction with GROQ Llama 3.3 70B
 */

class ChatInterface {
    constructor() {
        this.chatContainer = document.getElementById('chatContainer');
        this.chatForm = document.getElementById('chatForm');
        this.chatInput = document.getElementById('chatInput');
        this.sendBtn = document.getElementById('sendBtn');
        this.loading = document.getElementById('loading');
        this.contextPanel = document.getElementById('contextPanel');
        this.contextNote = document.getElementById('contextNote');
        
        this.sessionId = this.generateSessionId();
        this.conversationHistory = [];
        this.lastContext = null;
        
        this.init();
    }
    
    init() {
        this.chatForm.addEventListener('submit', (e) => this.handleSubmit(e));
        this.chatInput.focus();
    }
    
    generateSessionId() {
        return 'session_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
    }
    
    async handleSubmit(e) {
        e.preventDefault();
        
        const message = this.chatInput.value.trim();
        if (!message) return;
        
        // Add user message to chat
        this.addMessage(message, 'user');
        this.chatInput.value = '';
        
        // Disable input while processing
        this.setInputState(false);
        this.showLoading(true);
        
        try {
            // Create abort controller for timeout
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 15000); // 15 second timeout
            
            // Send to chat API
            const response = await fetch('http://localhost:8080/api/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    message: message,
                    session_id: this.sessionId
                }),
                signal: controller.signal
            });
            
            clearTimeout(timeoutId);
            
            if (!response.ok) {
                throw new Error(`API error: ${response.status}`);
            }
            
            const data = await response.json();
            this.lastContext = data.context || this.lastContext;
            this.renderContext(this.lastContext);
            
            // Add bot response
            if (data.response) {
                this.addMessage(data.response, 'bot');
            }
            
            // Show recommendations if available
            if (data.recommendations && data.recommendations.length > 0) {
                this.displayRecommendations(data.recommendations, data.context || this.lastContext);
            }
            
        } catch (error) {
            console.error('Error:', error);
            if (error.name === 'AbortError') {
                this.addMessage(
                    '⏱️ Request timed out. The server took too long to respond. Please try again with a shorter message.',
                    'bot'
                );
            } else {
                this.addMessage(
                    '❌ Sorry, I encountered an error. Please try again or rephrase your request.',
                    'bot'
                );
            }
        } finally {
            this.showLoading(false);
            this.setInputState(true);
            this.chatInput.focus();
        }
    }
    
    addMessage(content, sender) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;
        
        const avatarDiv = document.createElement('div');
        avatarDiv.className = `message-avatar ${sender}-avatar`;
        avatarDiv.innerHTML = sender === 'bot' ? '<i class="fas fa-robot"></i>' : '<i class="fas fa-user"></i>';
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        
        // Handle line breaks and formatting
        const formattedContent = content.replace(/\n/g, '<br>');
        contentDiv.innerHTML = `<p>${formattedContent}</p>`;
        
        messageDiv.appendChild(avatarDiv);
        messageDiv.appendChild(contentDiv);
        
        this.chatContainer.appendChild(messageDiv);
        this.scrollToBottom();
    }
    
    displayRecommendations(recommendations, context = null) {
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message bot-message';
        
        const avatarDiv = document.createElement('div');
        avatarDiv.className = 'message-avatar bot-avatar';
        avatarDiv.innerHTML = '<i class="fas fa-robot"></i>';
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        
        let html = '<p><strong>🎯 Context-aware recommendations:</strong></p>';
        const summary = this.describeContext(context);
        if (summary) {
            html += `<p class="context-summary">${summary}</p>`;
        }
        
        recommendations.slice(0, 5).forEach((resto, index) => {
            const numericStars = typeof resto.stars === 'number' ? resto.stars : parseFloat(resto.stars || 0);
            const stars = '⭐'.repeat(Math.max(0, Math.round(numericStars)));
            const starLabel = Number.isFinite(numericStars) ? numericStars.toFixed(1) : 'N/A';
            const priceRangeValue = typeof resto.price_range === 'number' ? resto.price_range : parseInt(resto.price_range || 2, 10);
            const priceRange = '$'.repeat(Math.min(4, Math.max(1, priceRangeValue || 2)));
            const categoriesArray = Array.isArray(resto.categories)
                ? resto.categories
                : (typeof resto.categories === 'string'
                    ? resto.categories.split(',').map(cat => cat.trim()).filter(Boolean)
                    : []);
            const primaryCategory = categoriesArray.length > 0 ? categoriesArray[0] : 'Restaurant';
            const attributeTags = Array.isArray(resto.attributes) ? resto.attributes : [];
            const attributeHtml = attributeTags.length
                ? `<div class="tags">${attributeTags.map(tag => `<span class="tag">${tag}</span>`).join('')}</div>`
                : '';
            const contextScore = typeof resto.context_score === 'number'
                ? resto.context_score
                : parseFloat(resto.context_score || 0);
            const contextScoreHtml = Number.isFinite(contextScore)
                ? `<div class="context-score-pill"><i class="fas fa-signal"></i> Context fit ${contextScore.toFixed(1)}</div>`
                : '';
            
            html += `
                <div class="restaurant-card-chat">
                    <h4>${index + 1}. ${resto.name}</h4>
                    <div class="info-row">
                        <span><i class="fas fa-star"></i> ${stars} ${starLabel}</span>
                        <span><i class="fas fa-dollar-sign"></i> ${priceRange}</span>
                    </div>
                    <div class="info-row">
                        <span><i class="fas fa-map-marker-alt"></i> ${resto.city || 'Unknown'}</span>
                        <span><i class="fas fa-utensils"></i> ${primaryCategory}</span>
                    </div>
                    ${attributeHtml}
                    ${resto.explanation ? `
                        <div class="explanation">
                            💡 <em>${resto.explanation}</em>
                        </div>
                    ` : ''}
                    ${contextScoreHtml}
                </div>
            `;
        });
        
        contentDiv.innerHTML = html;
        messageDiv.appendChild(avatarDiv);
        messageDiv.appendChild(contentDiv);
        
        this.chatContainer.appendChild(messageDiv);
        this.scrollToBottom();
    }
    
    setInputState(enabled) {
        this.chatInput.disabled = !enabled;
        this.sendBtn.disabled = !enabled;
    }
    
    showLoading(show) {
        this.loading.style.display = show ? 'flex' : 'none';
    }
    
    scrollToBottom() {
        this.chatContainer.scrollTop = this.chatContainer.scrollHeight;
    }

    renderContext(context) {
        if (!this.contextPanel || !this.contextNote) return;
        if (!context) {
            this.contextPanel.innerHTML = '<span class="chip chip-muted">Listening for preferences…</span>';
            this.contextNote.textContent = 'Share cuisine, budget, time, or occasion details to activate the context engine.';
            return;
        }

        const chips = [];
        if (context.cuisine) {
            chips.push(`<span class="chip chip-accent">Cuisine · ${context.cuisine}</span>`);
        }
        const priceLabel = this.formatBudget(context.price_range);
        if (priceLabel) {
            chips.push(`<span class="chip">Budget · ${priceLabel}</span>`);
        }
        if (context.time_slot) {
            chips.push(`<span class="chip">Time · ${context.time_slot}</span>`);
        }
        if (context.occasion) {
            chips.push(`<span class="chip">Occasion · ${context.occasion}</span>`);
        }
        if (context.party_size) {
            chips.push(`<span class="chip">Party · ${context.party_size}</span>`);
        }

        this.contextPanel.innerHTML = chips.length ? chips.join('') : '<span class="chip chip-muted">Context detected, awaiting more info…</span>';
        this.contextNote.textContent = this.describeContext(context) || 'Context locked in. Ask for another scenario to compare results.';
    }

    describeContext(context) {
        if (!context) return '';
        const parts = [];
        if (context.cuisine) parts.push(`${context.cuisine} spots`);
        if (context.time_slot) parts.push(`for ${context.time_slot}`);
        const priceLabel = this.formatBudget(context.price_range);
        if (priceLabel) parts.push(`${priceLabel}`);
        if (context.occasion) parts.push(`${context.occasion} vibe`);
        if (context.party_size) parts.push(`${context.party_size} ppl`);
        return parts.length ? `Filtering for ${parts.join(' · ')}` : '';
    }

    formatBudget(value) {
        if (value === null || value === undefined) return null;
        if (typeof value === 'number' && Number.isFinite(value)) {
            return '$'.repeat(Math.min(4, Math.max(1, Math.round(value))));
        }
        if (typeof value === 'string') {
            const trimmed = value.trim();
            if (!trimmed) return null;
            if (trimmed.includes('$')) return trimmed;
            const parsed = parseInt(trimmed, 10);
            if (!Number.isNaN(parsed)) {
                return '$'.repeat(Math.min(4, Math.max(1, parsed)));
            }
        }
        return null;
    }
}

// Initialize chat interface when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    new ChatInterface();
});
