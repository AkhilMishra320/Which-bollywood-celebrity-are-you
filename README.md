🎬 Which Bollywood Celebrity Are You?

A Deep Learning-based facial similarity web application built with TensorFlow (ResNet50) and Streamlit. Upload an image or take a live selfie on mobile/desktop to find out which Bollywood celebrity your face resembles the most!

✨ Features

• Deep Feature Extraction: Uses a pre-trained ResNet50 model (include_top=False, pooling='avg') to extract 2,048-dimensional facial embeddings.
• Fast Similarity Matching: Computes Cosine Similarity against 8,600+ pre-computed celebrity embeddings for instant results.
• Mobile & Desktop Friendly: Supports both gallery image uploads and live camera selfies (st.camera_input).
• Cached Performance: Uses @st.cache_resource and direct tensor inference for sub-second predictions after initial load.

🛠️ Tech Stack

• Language: Python 3.x
• Deep Learning: TensorFlow / Keras (ResNet50)
• Similarity Metric: Scikit-learn (cosine_similarity), NumPy
• Image Processing: Pillow (PIL), OpenCV, MTCNN
• Frontend & Deployment: Streamlit

📂 Project Structure



🚀 How to Run Locally

1. Clone the repository:bash
git clone https://github.com/<your-username>/Bollywood-Celebrity-Predictor.git
cd Bollywood-Celebrity-Predictor
Use code with caution.
2. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.
3. Run the Streamlit app:bash
streamlit run app.py
Use code with caution.

🧠 How It Works

1. Offline Indexing (feature_extractor.py): Every celebrity image in the dataset is resized to 224x224, preprocessed, and passed through ResNet50 to generate a 2048-D feature vector stored in embedding.pkl.
2. Real-Time Prediction (app.py): When a user uploads a photo or captures a selfie, the app extracts its 2048-D feature vector and calculates its cosine similarity with all stored celebrity vectors, returning the closest match.
