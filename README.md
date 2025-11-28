🍛 AccentMenu: AI-Powered Cuisine Recommendation

AccentMenu is an end-to-end Machine Learning application that bridges the gap between speech signal processing and personalized user experience. By listening to a customer's voice, the system detects their Indian English accent (L1) and dynamically generates a personalized restaurant menu rooted in their cultural cuisine.

******DEPLOY LINK: https://accentmenu.streamlit.app/ ****
******GitHub Repository: https://github.com/Shreehitha21/accent_menu/tree/master ****
🚀 Features

Real-time Accent Detection: Uses a microphone input to capture speech instantly.

Advanced AI Model: Powered by HuBERT (Hidden Unit BERT), fine-tuned on the IndicAccentDb dataset for high-accuracy accent identification.

Smart Caching: Implements Streamlit Session State to prevent model re-runs during user interaction, ensuring a smooth ordering experience.

Dynamic UI: The menu adapts automatically—showing "Appam" for a Malayalam accent or "Butter Chicken" for a Hindi accent.

Cart & Billing System: Fully functional shopping cart with real-time total calculation and checkout simulation.

🛠️ Tech Stack

Frontend: Streamlit (Python-based Web Framework)

Model Architecture: PyTorch, Hugging Face Transformers (facebook/hubert-base-ls960)

Audio Processing: Librosa, SoundFile

Language: Python 3.10+

📂 Project Structure

accent-menu/
├── app/
│   └── main.py          # Main application logic & UI
├── configs/
│   ├── config.yaml      # Model hyperparameters
│   └── l1_to_cuisine.json # Mapping logic (Accent -> Menu)
├── outputs/
│   └── best_model.pth   # Trained PyTorch Model Weights
├── requirements.txt     # Python dependencies
├── packages.txt         # System dependencies (libsndfile)
└── README.md            # Project documentation


⚙️ Installation & Setup

1. Clone the Repository

git clone [https://github.com/](https://github.com/)[YOUR_USERNAME]/accent-menu.git
cd accent-menu


2. Install Dependencies

pip install -r requirements.txt


Note: If on Linux/Streamlit Cloud, ensure libsndfile1 is installed via packages.txt.

3. Run the App

streamlit run app/main.py


🧠 Model Details

The system compares traditional MFCC (Mel-Frequency Cepstral Coefficients) baselines against the modern HuBERT Transformer.

Backbone: facebook/hubert-base-ls960

Fine-tuning: Last 2 Transformer layers unfrozen.

Classifier Head: 2-Layer MLP (768 -> 512 -> 9 classes).

Accuracy: ~88% on held-out test set (Adults).

🔮 Future Improvements

Integration of Voice Activity Detection (VAD) for noisy environments.

Expansion to 20+ Indian languages.

Mobile-first deployment optimization using ONNX.
