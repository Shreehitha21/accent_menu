import streamlit as st
import torch
import torch.nn as nn
from transformers import HubertModel
import yaml
import json
import numpy as np
import librosa
import os
import sys
import pandas as pd

# --- 1. SETUP & PAGE CONFIG ---
st.set_page_config(page_title="AccentMenu", layout="wide", page_icon="🍛")

# Ensure we can find config files relative to this script
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# --- 2. MODEL DEFINITION (Embedded to prevent Import/Shape Errors) ---
class HubertAccentClassifier(nn.Module):
    def __init__(self, num_classes, model_name="facebook/hubert-base-ls960"):
        super().__init__()
        # Load Base Model
        print(f"⬇️ Loading HuBERT Backbone: {model_name}...")
        self.hubert = HubertModel.from_pretrained(model_name)
        
        # Freeze Logic (Standard for Inference)
        for param in self.hubert.parameters():
            param.requires_grad = False
            
        self.hidden_dim = self.hubert.config.hidden_size # 768
        
        # --- CLASSIFIER STRUCTURE (Must match your Kaggle Training) ---
        # We use 512 because the high-accuracy script used 512.
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        if x.dim() == 3: x = x.squeeze(1)
        outputs = self.hubert(x, output_hidden_states=True)
        # Use last layer (12)
        layer_feat = outputs.last_hidden_state 
        pooled = torch.mean(layer_feat, dim=1) 
        logits = self.classifier(pooled)
        return logits

# --- 3. SESSION STATE (Cart & Navigation) ---
if 'cart' not in st.session_state: st.session_state.cart = []
if 'page' not in st.session_state: st.session_state.page = 'menu'

# --- 4. RESOURCE LOADING ---
@st.cache_resource
def load_resources():
    # Paths
    config_path = os.path.join(parent_dir, "configs", "config.yaml")
    menu_path = os.path.join(parent_dir, "configs", "l1_to_cuisine.json")
    model_path = os.path.join(parent_dir, "outputs", "best_model.pth")

    # Load Configs
    with open(config_path) as f: config = yaml.safe_load(f)
    with open(menu_path) as f: menu_map = json.load(f)
    
    # Initialize Model
    num_classes = config['model']['num_classes'] # Should be 9
    model = HubertAccentClassifier(num_classes=num_classes)
    
    # Load Weights
    if os.path.exists(model_path):
        try:
            # Map to CPU to avoid CUDA errors on local machine
            state_dict = torch.load(model_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)
            print("✅ Model weights loaded successfully.")
        except Exception as e:
            print(f"❌ Weight Loading Error: {e}")
            # Do not stop, allow running with random weights for debugging UI
    else:
        print(f"⚠️ Model file not found at: {model_path}")

    model.eval()
    return model, menu_map, config

# Load resources immediately
try:
    model, menu_map, config = load_resources()
except Exception as e:
    st.error(f"Critical Startup Error: {e}")
    st.stop()

# --- 5. HELPER FUNCTIONS ---
def process_audio(audio_val):
    # Load and preprocess audio
    y, sr = librosa.load(audio_val, sr=16000)
    y = librosa.util.normalize(y)
    y, _ = librosa.effects.trim(y, top_db=20)
    max_len = 80000 
    if len(y) > max_len: y = y[:max_len]
    else: y = np.pad(y, (0, max_len - len(y)), 'constant')
    return torch.tensor(y).float().unsqueeze(0)

def predict(tensor):
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        conf, pred = torch.max(probs, 1)
    return pred.item(), conf.item()

def add_to_cart(item):
    st.session_state.cart.append(item)
    st.toast(f"Added {item['name']}", icon="🛒")

def parse_price(p): 
    return float(p.replace('$','').replace(',',''))

# --- 6. SIDEBAR (Cart Summary) ---
with st.sidebar:
    st.header("🛒 Your Order")
    if st.session_state.cart:
        total = sum(parse_price(i['price']) for i in st.session_state.cart)
        st.write(f"Items: **{len(st.session_state.cart)}**")
        st.markdown(f"### Total: ${total:.2f}")
        
        if st.button("🧾 Checkout / Pay", type="primary", use_container_width=True):
            st.session_state.page = 'bill'
            st.rerun()
    else:
        st.caption("Cart is empty")
        
    if st.session_state.page == 'bill':
        st.divider()
        if st.button("⬅️ Back to Menu"):
            st.session_state.page = 'menu'
            st.rerun()

# --- 7. MAIN APP LOGIC ---

# === PAGE: BILL / CHECKOUT ===
if st.session_state.page == 'bill':
    st.title("🧾 Final Bill")
    
    if not st.session_state.cart:
        st.info("Your cart is empty.")
        if st.button("Go to Menu"):
            st.session_state.page = 'menu'
            st.rerun()
    else:
        # Bill Table
        df = pd.DataFrame([{"Item": i['name'], "Price": i['price']} for i in st.session_state.cart])
        st.table(df)
        
        total_val = sum(parse_price(i['price']) for i in st.session_state.cart)
        st.markdown(f"## Total Amount: **${total_val:.2f}**")
        
        c1, c2 = st.columns(2)
        with c1:
            if st.button("✅ Confirm & Pay", type="primary", use_container_width=True):
                st.balloons()
                st.success("Payment Successful! Kitchen ticket printed.")
                st.session_state.cart = [] # Clear cart
        with c2:
            if st.button("🗑️ Clear Cart", use_container_width=True):
                st.session_state.cart = []
                st.rerun()

# === PAGE: MENU (Default) ===
else:
    audio_value = None 
    detected_l1 = None
    
    col1, col2 = st.columns([1, 2])

    # --- LEFT: AUDIO INPUT ---
    with col1:
        st.title("AccentMenu 🌶️")
        st.markdown("**Voice-Activated Dining**")
        st.divider()
        
        try:
            audio_value = st.audio_input("Press Mic to Order")
        except AttributeError:
            audio_value = st.file_uploader("Upload Audio", type=["wav", "mp3"])
        
        if audio_value:
            st.audio(audio_value)
            
            with st.spinner("Analyzing accent..."):
                try:
                    # Run Inference
                    tensor = process_audio(audio_value)
                    pred_idx, conf = predict(tensor)
                    
                    # Map Prediction
                    pred_key = str(pred_idx)
                    
                    if pred_key in menu_map:
                        detected_l1 = pred_key
                        lang_info = menu_map[pred_key]
                        lang_name = lang_info['name']
                        region_name = lang_info['region']
                    else:
                        detected_l1 = "General"
                        lang_name = "Uncertain"
                        region_name = "Global"

                    # Result Dashboard
                    st.markdown("---")
                    res_c1, res_c2 = st.columns(2)
                    with res_c1:
                        st.markdown("**🗣️ Language**")
                        st.markdown(f"### {lang_name}")
                        st.caption(f"Region: {region_name}")
                    with res_c2:
                        st.markdown("**🎯 Confidence**")
                        color = "green" if conf > 0.5 else "orange"
                        st.markdown(f"### :{color}[{conf*100:.1f}%]")
                    st.markdown("---")
                    
                except Exception as e:
                    st.error(f"Processing Error: {e}")

    # --- RIGHT: DYNAMIC MENU ---
    with col2:
        if audio_value and detected_l1:
            # Get menu data
            data = menu_map.get(detected_l1, menu_map["General"])
            
            st.subheader(f"Recommended: {data['cuisine']} Cuisine")
            st.caption(f"Based on {data['region']} flavors")
            
            # Render Cards
            for i, dish in enumerate(data['dishes']):
                with st.container(border=True):
                    row_c1, row_c2, row_c3 = st.columns([3, 1, 1])
                    
                    with row_c1:
                        veg = "🟢" if dish['veg'] else "🔴"
                        st.markdown(f"**{dish['name']}**")
                        st.caption(f"{veg} {dish['desc']}")
                        
                    with row_c2:
                        st.markdown(f"**{dish['price']}**")
                        
                    with row_c3:
                        # Unique Key is essential for buttons to work
                        if st.button("Add ➕", key=f"add_{i}_{dish['name']}"):
                            add_to_cart(dish)
                            
        else:
            # Placeholder when no audio is recorded
            st.markdown("### Waiting for order...")
            st.markdown("Try saying: *'I would like to check the menu.'*")
            
            st.markdown("""
            <div style="background-color:#f9f9f9; padding:40px; border-radius:10px; text-align:center; color:#aaa; border: 2px dashed #ddd;">
               🎙️ <br> Please record audio to see recommendations.
            </div>
            """, unsafe_allow_html=True)