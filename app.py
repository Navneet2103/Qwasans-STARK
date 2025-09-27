from flask import Flask, render_template, request, jsonify, session 
import pandas as pd
import json
from datetime import datetime
import os
from backend import initialize_system
import humanize
app = Flask(__name__)
# Use a random secret for Flask sessions (not your API key)
app.secret_key = 'replace-with-a-random-unguessable-secret'

# Global variables to store system components
chatbot = None
df = None

# EMBEDDED API KEY - Your actual Gemini API key (env var override supported)
EMBEDDED_API_KEY = os.environ.get("GEMINI_API_KEY") or "AIzaSyD2NrUIiWIbANmkUddt5wDTAHVPj6dKvDg"

def _init_once():
    """Initialize the system a single time (safe to call repeatedly)."""
    global chatbot, df
    if chatbot is not None and df is not None:
        return None  # already initialized
    api_key = EMBEDDED_API_KEY
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        return "Gemini API key missing. Set GEMINI_API_KEY or update EMBEDDED_API_KEY in app.py."
    bot, data, err = initialize_system(api_key)
    if err is None:
        chatbot, df = bot, data
    return err

# Auto-initialize at import (Flask 3 removed before_first_request)
INIT_ERR = _init_once()

@app.route('/')
def index():
    """Main page"""
    # Also ensure init happens when the first page is loaded
    _init_once()
    return render_template('index.html')

# The /initialize endpoint is no longer required, but kept for compatibility
@app.route('/initialize', methods=['POST'])
def initialize():
    """Initialize the AI system (manual trigger; not required anymore)."""
    global chatbot, df
    try:
        err = _init_once()
        if chatbot is None or df is None:
            return jsonify({'success': False, 'error': err or 'Initialization failed.'})
        return jsonify({'success': True, 'message': f'System initialized with {len(df)} leads'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/get_data')
def get_data():
    """Get data for preview; auto-init if needed. Shows ALL columns, handles missing gracefully, formats INR in millions."""
    global df
    err = _init_once()
    if df is None:
        return jsonify({'error': err or 'System failed to initialize. Check API key.'})
    try:
        import pandas as pd  # local import

        # Helper to coerce to float safely (handles ₹, commas, spaces)
        def _to_float(series):
            s = pd.to_numeric(pd.Series(series).astype(str).str.replace(r"[^0-9\.\-]", "", regex=True), errors='coerce')
            return s.fillna(0.0)

        # Stats (safe even if columns are missing)
        status_col = df.get('Lead Status')
        money_col = 'Lead Potential (INR)' if 'Lead Potential (INR)' in df.columns else None
        total_value = float(_to_float(df[money_col]).sum()) if money_col else 0.0

        stats = {
            'total_leads': int(len(df)),
            'hot_leads': int((status_col == 'Hot').sum()) if status_col is not None else 0,
            'warm_leads': int((status_col == 'Warm').sum()) if status_col is not None else 0,
            'cold_leads': int((status_col == 'Cold').sum()) if status_col is not None else 0,
            'converted_leads': int((status_col == 'Converted').sum()) if status_col is not None else 0,
            'total_value': total_value,
            'conversion_rate': float((status_col == 'Converted').sum() / len(df) * 100.0) if status_col is not None and len(df) > 0 else 0.0,
        }

        # Build preview with ALL columns, no KeyError even if some expected columns are missing
        preview_cols = list(df.columns)
        preview_df = df.copy()

        # --- THIS IS THE CORRECTED PART ---
        # Format currency-like columns using humanize (e.g., 40K, 135M)
        money_cols = [c for c in preview_cols if 'inr' in str(c).lower()]
        for col in money_cols:
            nums = _to_float(preview_df[col])
            preview_df[col] = nums.map(lambda v: f"₹{humanize.intword(v)}")

        # Pretty-print date columns
        for col in preview_cols:
            if 'date' in str(col).lower():
                try:
                    preview_df[col] = pd.to_datetime(preview_df[col], errors='coerce').dt.strftime('%Y-%m-%d')
                except Exception:
                    pass

        preview_data = preview_df.fillna('').astype(str).to_dict('records')

        return jsonify({
            'stats': stats,
            'data': preview_data,
            'columns': preview_cols
        })
    except Exception as e:
        return jsonify({'error': str(e)})


@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat messages"""
    global chatbot
    # Auto-init on demand
    err = _init_once()
    if chatbot is None:
        return jsonify({'error': err or 'System failed to initialize. Check API key.'})

    try:
        data = request.get_json()
        user_message = data.get('message')

        if not user_message:
            return jsonify({'error': 'Message is required'})

        # Get AI response
        bot_response = chatbot.get_response(user_message)

        return jsonify({'success': True, 'response': bot_response})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/demo_questions')
def demo_questions():
    """Get demo questions"""
    questions = [
        "What's the current pipeline value?",
        "How many hot leads do we have?",
        "Show me conversion rates by lead size",
        "Give lead potential from different product categories",
        "Which is the top company with highest requirements?",
        "How many leads are in each stage?"
    ]
    return jsonify({'questions': questions})

if __name__ == '__main__':
    # Ensure templates directory exists
    if not os.path.exists('templates'):
        os.makedirs('templates')
        print("✅ Created templates directory")

    print("🚀 Starting AI Sales Pipeline Chatbot...")
    if not EMBEDDED_API_KEY or EMBEDDED_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        print("⚠️  Gemini API key missing. Set GEMINI_API_KEY or update EMBEDDED_API_KEY in app.py")
    if INIT_ERR:
        print(f"ℹ️  Init note: {INIT_ERR}")
    print("🌐 Open: http://127.0.0.1:5000")

    app.run(debug=True, host='127.0.0.1', port=5000)
