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

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# --- 2. MODEL DEFINITION ---
class HubertAccentClassifier(nn.Module):
    def __init__(self, num_classes, model_name="facebook/hubert-base-ls960"):
        super().__init__()
        print(f"⬇️ Loading HuBERT Backbone: {model_name}...")
        self.hubert = HubertModel.from_pretrained(model_name)
        for param in self.hubert.parameters():
            param.requires_grad = False
        
        self.hidden_dim = self.hubert.config.hidden_size
        
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(1)
        outputs = self.hubert(x, output_hidden_states=True)
        pooled = torch.mean(outputs.last_hidden_state, dim=1)
        logits = self.classifier(pooled)
        return logits

# --- 3. SESSION STATE ---
if 'cart' not in st.session_state:
    st.session_state.cart = []

if 'page' not in st.session_state:
    st.session_state.page = 'menu'

# Prediction cache flags
if "pred_done" not in st.session_state:
    st.session_state.pred_done = False

if "pred_idx" not in st.session_state:
    st.session_state.pred_idx = None
    st.session_state.conf = None
    st.session_state.detected_l1 = None

# --- 4. LOAD RESOURCES ---
@st.cache_resource
def load_resources():
    config_path = os.path.join(parent_dir, "configs", "config.yaml")
    menu_path = os.path.join(parent_dir, "configs", "l1_to_cuisine.json")
    model_path = os.path.join(parent_dir, "outputs", "best_model.pth")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    with open(menu_path) as f:
        menu_map = json.load(f)

    num_classes = config['model']['num_classes']
    model = HubertAccentClassifier(num_classes=num_classes)

    if os.path.exists(model_path):
        try:
            state_dict = torch.load(model_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)
            print("✅ Model weights loaded successfully.")
        except Exception as e:
            print(f"❌ Weight Loading Error: {e}")
    else:
        print(f"⚠️ Model file not found at: {model_path}")

    model.eval()
    return model, menu_map, config

try:
    model, menu_map, config = load_resources()
except Exception as e:
    st.error(f"Startup Error: {e}")
    st.stop()

# --- 5. AUDIO FUNCTIONS ---
def process_audio(audio_val):
    y, sr = librosa.load(audio_val, sr=16000)
    y = librosa.util.normalize(y)
    y, _ = librosa.effects.trim(y, top_db=20)
    max_len = 80000
    if len(y) > max_len:
        y = y[:max_len]
    else:
        y = np.pad(y, (0, max_len - len(y)), 'constant')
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

# --- 6. SIDEBAR ---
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


# --- 7. MAIN APP ---
# === BILL PAGE ===
if st.session_state.page == 'bill':
    st.title("🧾 Final Bill")

    if not st.session_state.cart:
        st.info("Your cart is empty.")
        if st.button("Go to Menu"):
            st.session_state.page = 'menu'
            st.rerun()
    else:
        df = pd.DataFrame([{"Item": i['name'], "Price": i['price']} for i in st.session_state.cart])
        st.table(df)

        total_val = sum(parse_price(i['price']) for i in st.session_state.cart)
        st.markdown(f"## Total Amount: **${total_val:.2f}**")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("✅ Confirm & Pay", type="primary", use_container_width=True):
                st.balloons()
                st.success("Payment Successful! Ticket printed.")
                st.session_state.cart = []

        with c2:
            if st.button("🗑️ Clear Cart", use_container_width=True):
                st.session_state.cart = []
                st.rerun()

# === MENU PAGE ===
else:
    audio_value = None

    col1, col2 = st.columns([1, 2])

    # --- LEFT: AUDIO INPUT ---
    with col1:
        st.title("AccentMenu 🌶️")
        st.markdown("**Voice-Activated Dining**")
        st.divider()

        try:
            audio_value = st.audio_input("Press Mic to Order")
        except:
            audio_value = st.file_uploader("Upload Audio", type=["wav", "mp3"])

        if audio_value:
            # Reset prediction for new audio
            st.session_state.pred_done = False

            st.audio(audio_value)

            # Perform prediction only once
            if not st.session_state.pred_done:
                with st.spinner("Analyzing accent..."):
                    try:
                        tensor = process_audio(audio_value)
                        pred_idx, conf = predict(tensor)

                        pred_key = str(pred_idx)
                        lang_info = menu_map.get(pred_key, menu_map["General"])

                        st.session_state.pred_done = True
                        st.session_state.pred_idx = pred_idx
                        st.session_state.conf = conf
                        st.session_state.detected_l1 = pred_key

                    except Exception as e:
                        st.error(f"Processing Error: {e}")

            # Retrieve stored results (no spinner)
            pred_key = st.session_state.detected_l1
            conf = st.session_state.conf
            lang_info = menu_map.get(pred_key, menu_map["General"])

            lang_name = lang_info["name"]
            region_name = lang_info["region"]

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


    # --- RIGHT: MENU ---
    with col2:
        if audio_value and st.session_state.pred_done:
            data = menu_map.get(st.session_state.detected_l1, menu_map["General"])

            st.subheader(f"Recommended: {data['cuisine']} Cuisine")
            st.caption(f"Based on {data['region']} flavors")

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
                        if st.button("Add ➕", key=f"add_{i}_{dish['name']}"):
                            add_to_cart(dish)

        else:
            st.markdown("### Waiting for order...")
            st.markdown("Try saying: *'I would like to check the menu.'*")

            st.markdown("""
            <div style="background-color:#f9f9f9; padding:40px; border-radius:10px; 
                text-align:center; color:#aaa; border: 2px dashed #ddd;">
               🎙️ <br> Please record audio to see recommendations.
            </div>
            """, unsafe_allow_html=True)
