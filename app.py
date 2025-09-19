import streamlit as st
import speech_recognition as sr
import pandas as pd
import numpy as np
from PIL import Image
import cv2
import requests
import json
from datetime import datetime
import base64
import io
from gtts import gTTS
import tempfile
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Configure page
st.set_page_config(
    page_title="FarmerAI Assistant",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #2E8B57;
    text-align: center;
    margin-bottom: 2rem;
}
.section-header {
    font-size: 1.5rem;
    color: #228B22;
    border-bottom: 2px solid #90EE90;
    padding-bottom: 0.5rem;
}
.info-box {
    background-color: #F0FFF0;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 5px solid #32CD32;
}
.warning-box {
    background-color: #FFF8DC;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 5px solid #FFD700;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'language' not in st.session_state:
    st.session_state.language = 'en'

# Mock data for recommendations
crop_data = {
    'rice': {
        'soil': ['clay', 'loamy'],
        'season': ['monsoon', 'kharif'],
        'water': 'high',
        'diseases': ['blast', 'blight'],
        'msp': 2040
    },
    'wheat': {
        'soil': ['loamy', 'sandy'],
        'season': ['winter', 'rabi'],
        'water': 'medium',
        'diseases': ['rust', 'smut'],
        'msp': 2125
    },
    'sugarcane': {
        'soil': ['clay', 'loamy'],
        'season': ['year-round'],
        'water': 'high',
        'diseases': ['red rot', 'smut'],
        'msp': 315
    },
    'cotton': {
        'soil': ['clay', 'sandy'],
        'season': ['kharif'],
        'water': 'medium',
        'diseases': ['bollworm', 'leaf curl'],
        'msp': 6620
    }
}

# Language translations
translations = {
    'en': {
        'title': 'FarmerAI Assistant 🌾',
        'subtitle': 'AI-Powered Agricultural Advisory for Indian Farmers',
        'voice_input': 'Voice Input',
        'start_recording': 'Start Recording',
        'stop_recording': 'Stop Recording',
        'text_input': 'Type your question here...',
        'submit': 'Submit',
        'image_upload': 'Upload Image',
        'crop_rec': 'Crop Recommendations',
        'market_sim': 'Market Simulator',
        'settings': 'Settings'
    },
    'hi': {
        'title': 'किसान AI सहायक 🌾',
        'subtitle': 'भारतीय किसानों के लिए AI संचालित कृषि सलाह',
        'voice_input': 'आवाज इनपुट',
        'start_recording': 'रिकॉर्डिंग शुरू करें',
        'stop_recording': 'रिकॉर्डिंग बंद करें',
        'text_input': 'अपना प्रश्न यहाँ टाइप करें...',
        'submit': 'जमा करें',
        'image_upload': 'फोटो अपलोड करें',
        'crop_rec': 'फसल सुझाव',
        'market_sim': 'बाजार सिमुलेटर',
        'settings': 'सेटिंग्स'
    }
}


def get_text(key):
    """Get translated text"""
    return translations[st.session_state.language].get(key, key)


def text_to_speech(text, language='en'):
    """Convert text to speech"""
    try:
        tts = gTTS(text=text, lang=language)
        fp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(fp.name)
        return fp.name
    except Exception as e:
        st.error(f"Error in text-to-speech: {e}")
        return None


def speech_to_text():
    """Convert speech to text"""
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            st.info("🎤 Listening... Please speak now!")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)

        # Try multiple languages
        languages = ['en-IN', 'hi-IN', 'en-US']
        for lang in languages:
            try:
                text = recognizer.recognize_google(audio, language=lang)
                return text, lang[:2]  # Return text and language code
            except:
                continue
        return "Sorry, could not understand audio", "en"
    except Exception as e:
        return f"Error: {str(e)}", "en"


def analyze_image(image):
    """Analyze uploaded image for diseases"""
    try:
        # Convert PIL image to OpenCV format
        img_array = np.array(image)
        if len(img_array.shape) == 3:
            img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_cv = img_array

        # Simple disease detection using color analysis
        hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)

        # Define color ranges for different diseases
        # Brown spots (fungal diseases)
        brown_lower = np.array([10, 50, 20])
        brown_upper = np.array([20, 255, 200])
        brown_mask = cv2.inRange(hsv, brown_lower, brown_upper)

        # Yellow spots (nutrient deficiency)
        yellow_lower = np.array([20, 100, 100])
        yellow_upper = np.array([30, 255, 255])
        yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)

        # Calculate percentages
        brown_percentage = (cv2.countNonZero(brown_mask) / (img_cv.shape[0] * img_cv.shape[1])) * 100
        yellow_percentage = (cv2.countNonZero(yellow_mask) / (img_cv.shape[0] * img_cv.shape[1])) * 100

        diagnosis = []
        treatments = []

        if brown_percentage > 5:
            diagnosis.append("Fungal infection detected")
            treatments.append("Apply organic fungicide (neem oil)")

        if yellow_percentage > 10:
            diagnosis.append("Nutrient deficiency detected")
            treatments.append("Apply balanced NPK fertilizer")

        if not diagnosis:
            diagnosis.append("Plant appears healthy")
            treatments.append("Continue current care routine")

        return diagnosis, treatments, brown_percentage, yellow_percentage

    except Exception as e:
        return [f"Error analyzing image: {e}"], ["Please try uploading a clearer image"], 0, 0


def get_weather_data(city="Delhi"):
    """Get weather data (mock implementation)"""
    # In real implementation, use OpenWeatherMap API
    mock_weather = {
        "temperature": np.random.randint(20, 40),
        "humidity": np.random.randint(40, 90),
        "rainfall": np.random.randint(0, 50),
        "conditions": np.random.choice(["Clear", "Cloudy", "Rainy", "Sunny"])
    }
    return mock_weather


def recommend_crops(soil_type, season, location):
    """Recommend crops based on conditions"""
    suitable_crops = []

    for crop, data in crop_data.items():
        if soil_type.lower() in data['soil'] and season.lower() in data['season']:
            suitable_crops.append({
                'crop': crop,
                'water_need': data['water'],
                'common_diseases': data['diseases'],
                'msp': data['msp']
            })

    return suitable_crops


def generate_response(query, language='en'):
    """Generate AI response to farmer queries"""
    query_lower = query.lower()

    # Simple rule-based responses
    if any(word in query_lower for word in ['crop', 'plant', 'grow', 'फसल']):
        response = "For crop recommendations, I need to know your soil type, season, and location. Common crops for different seasons: Kharif (Rice, Cotton, Sugarcane), Rabi (Wheat, Barley, Peas)."

    elif any(word in query_lower for word in ['disease', 'pest', 'infection', 'बीमारी']):
        response = "Please upload an image of your crop for disease analysis. Common diseases include fungal infections (use neem oil), pest attacks (use organic pesticides), and nutrient deficiencies (use balanced fertilizers)."

    elif any(word in query_lower for word in ['weather', 'rain', 'मौसम']):
        weather = get_weather_data()
        response = f"Current weather conditions: Temperature {weather['temperature']}°C, Humidity {weather['humidity']}%, Conditions: {weather['conditions']}"

    elif any(word in query_lower for word in ['price', 'market', 'sell', 'दाम', 'बाजार']):
        response = "Check the Market Simulator section for current MSP rates. Rice: ₹2040/quintal, Wheat: ₹2125/quintal, Cotton: ₹6620/quintal, Sugarcane: ₹315/quintal"

    elif any(word in query_lower for word in ['soil', 'fertilizer', 'मिट्टी']):
        response = "For soil testing, upload a soil image. Generally: Sandy soil - good drainage, needs more water; Clay soil - retains water, may need organic matter; Loamy soil - best for most crops."

    else:
        response = "I can help you with crop recommendations, disease diagnosis, weather information, market prices, and soil analysis. Please ask specific questions about farming."

    return response


# Main App Layout
def main():
    # Header
    st.markdown(f"<h1 class='main-header'>{get_text('title')}</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='text-align: center; font-size: 1.2rem; color: #666;'>{get_text('subtitle')}</p>",
                unsafe_allow_html=True)

    # Sidebar for settings
    with st.sidebar:
        st.markdown(f"<h3 class='section-header'>{get_text('settings')}</h3>", unsafe_allow_html=True)

        # Language selection
        language_options = {'English': 'en', 'हिंदी': 'hi'}
        selected_lang = st.selectbox("Language / भाषा", list(language_options.keys()))
        st.session_state.language = language_options[selected_lang]

        # Location input
        location = st.text_input("Location / स्थान", "Delhi")

        # Soil type
        soil_type = st.selectbox("Soil Type / मिट्टी का प्रकार",
                                 ["Sandy / रेतीली", "Clay / चिकनी", "Loamy / दोमट", "Black / काली"])

        # Season
        season = st.selectbox("Season / मौसम",
                              ["Kharif / खरीफ", "Rabi / रबी", "Zaid / जायद"])

    # Main content area
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🗣 Voice Chat",
        "💬 Text Chat",
        "📷 Image Analysis",
        "🌱 Crop Recommendations",
        "💰 Market Simulator"
    ])

    # Voice Chat Tab
    with tab1:
        st.markdown(f"<h3 class='section-header'>{get_text('voice_input')}</h3>", unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1])

        with col1:
            if st.button("🎤 " + get_text('start_recording'), key="voice_btn"):
                with st.spinner("Listening..."):
                    text, detected_lang = speech_to_text()
                    if text and text != "Sorry, could not understand audio":
                        st.success(f"You said: {text}")

                        # Generate response
                        response = generate_response(text, detected_lang)
                        st.markdown(f"<div class='info-box'><strong>AI Response:</strong><br>{response}</div>",
                                    unsafe_allow_html=True)

                        # Text to speech response
                        audio_file = text_to_speech(response, detected_lang)
                        if audio_file:
                            st.audio(audio_file)
                            os.unlink(audio_file)  # Clean up temp file
                    else:
                        st.error("Could not understand. Please try again.")

    # Text Chat Tab
    with tab2:
        st.markdown("<h3 class='section-header'>Text Chat</h3>", unsafe_allow_html=True)

        # Chat input
        user_input = st.text_area(get_text('text_input'), height=100)

        if st.button(get_text('submit')):
            if user_input:
                # Add to chat history
                st.session_state.chat_history.append({"user": user_input})

                # Generate response
                response = generate_response(user_input, st.session_state.language)
                st.session_state.chat_history.append({"ai": response})

        # Display chat history
        for chat in st.session_state.chat_history:
            if "user" in chat:
                st.markdown(f"👨‍🌾 You:** {chat['user']}")
            else:
                st.markdown(f"🤖 AI:** {chat['ai']}")
                # Add audio for AI response
                audio_file = text_to_speech(chat['ai'], st.session_state.language)
                if audio_file:
                    st.audio(audio_file, format="audio/mp3")
                    os.unlink(audio_file)

    # Image Analysis Tab
    with tab3:
        st.markdown("<h3 class='section-header'>Crop & Soil Image Analysis</h3>", unsafe_allow_html=True)

        uploaded_file = st.file_uploader("Upload crop or soil image",
                                         type=['jpg', 'jpeg', 'png', 'bmp'])

        if uploaded_file is not None:
            # Display image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", width=400)

            # Analyze image
            with st.spinner("Analyzing image..."):
                diagnosis, treatments, brown_pct, yellow_pct = analyze_image(image)

            # Display results
            st.subheader("Analysis Results:")

            col1, col2 = st.columns([1, 1])

            with col1:
                st.markdown("*Diagnosis:*")
                for d in diagnosis:
                    st.write(f"• {d}")

            with col2:
                st.markdown("*Recommended Treatments:*")
                for t in treatments:
                    st.write(f"• {t}")

            # Display analysis metrics
            st.subheader("Detection Metrics:")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Brown Spots %", f"{brown_pct:.1f}%")
            with col2:
                st.metric("Yellow Spots %", f"{yellow_pct:.1f}%")

    # Crop Recommendations Tab
    with tab4:
        st.markdown("<h3 class='section-header'>Smart Crop Recommendations</h3>", unsafe_allow_html=True)

        # Get current conditions
        weather = get_weather_data(location)

        # Display weather
        st.subheader("Current Weather Conditions:")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Temperature", f"{weather['temperature']}°C")
        with col2:
            st.metric("Humidity", f"{weather['humidity']}%")
        with col3:
            st.metric("Rainfall", f"{weather['rainfall']}mm")
        with col4:
            st.metric("Conditions", weather['conditions'])

        # Get recommendations
        soil_clean = soil_type.split('/')[0].strip().lower()
        season_clean = season.split('/')[0].strip().lower()

        recommendations = recommend_crops(soil_clean, season_clean, location)

        st.subheader("Recommended Crops:")

        if recommendations:
            for i, crop in enumerate(recommendations):
                with st.expander(f"🌾 {crop['crop'].title()}", expanded=i == 0):
                    col1, col2 = st.columns([2, 1])

                    with col1:
                        st.write(f"*Water Requirement:* {crop['water_need']}")
                        st.write(f"*Common Diseases:* {', '.join(crop['common_diseases'])}")
                        st.write(f"*Current MSP:* ₹{crop['msp']}/quintal")

                    with col2:
                        st.metric("Suitability Score", f"{np.random.randint(70, 95)}%")
        else:
            st.warning("No suitable crops found for current conditions. Please adjust soil type or season.")

    # Market Simulator Tab
    with tab5:
        st.markdown("<h3 class='section-header'>Market Simulator & Price Calculator</h3>", unsafe_allow_html=True)

        # MSP Calculator
        st.subheader("MSP Price Calculator:")

        col1, col2 = st.columns([2, 1])

        with col1:
            selected_crop = st.selectbox("Select Crop", list(crop_data.keys()))
            quantity = st.number_input("Quantity (quintals)", min_value=0.1, value=10.0, step=0.1)

            if selected_crop and quantity:
                msp_rate = crop_data[selected_crop]['msp']
                total_value = quantity * msp_rate

                st.success(f"*Total Value:* ₹{total_value:,.2f}")
                st.info(f"MSP Rate: ₹{msp_rate}/quintal")

        with col2:
            st.markdown("*Current MSP Rates:*")
            for crop, data in crop_data.items():
                st.write(f"• {crop.title()}: ₹{data['msp']}")

        # Mock E-Marketplace
        st.subheader("🛒 Digital Marketplace")

        with st.expander("List Your Produce"):
            crop_to_sell = st.selectbox("Crop to Sell", list(crop_data.keys()), key="sell_crop")
            sell_quantity = st.number_input("Quantity (quintals)", min_value=0.1, value=5.0, step=0.1, key="sell_qty")
            asking_price = st.number_input("Asking Price (₹/quintal)", min_value=100,
                                           value=crop_data[crop_to_sell]['msp'], key="sell_price")

            if st.button("List for Sale"):
                st.success(f"✅ Listed {sell_quantity} quintals of {crop_to_sell} at ₹{asking_price}/quintal")
                st.balloons()

        # Sustainability Section
        st.subheader("🌱 Sustainable Farming Recommendations")

        sustainability_tips = [
            "🌿 Use organic fertilizers and compost",
            "💧 Implement drip irrigation for water conservation",
            "🐛 Practice integrated pest management",
            "🔄 Rotate crops to maintain soil health",
            "🌳 Plant trees around farm boundaries",
            "☀ Consider solar-powered irrigation systems"
        ]

        for tip in sustainability_tips:
            st.write(tip)


if __name__ == "_main_":
    main()