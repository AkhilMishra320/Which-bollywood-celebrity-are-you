# from fileinput import filename
# from unittest import result
#
# import streamlit as st
# from PIL import Image
# import os
# import cv2
# from mtcnn import MTCNN
# import numpy as np
# import pickle
# from sklearn.metrics.pairwise import cosine_similarity
# from PIL import Image
# from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
#
# detector = MTCNN()
# model = ResNet50(include_top=False, input_shape=(224, 224, 3), pooling='avg')
# feature_list = pickle.load(open('embedding.pkl', 'rb'))
# filenames = pickle.load(open('filenames.pkl', 'rb'))
#
#
# def save_uploaded_image(uploaded_image):
#     try:
#         os.makedirs('uploads', exist_ok=True)
#         with open(os.path.join('uploads', uploaded_image.name), 'wb') as f:
#             f.write(uploaded_image.getbuffer())
#         return True
#     except Exception as e:
#         st.error(f'Upload save error: {e}')
#         return False
#
#
#
# def extract_features(img_path, model,detector):
#     img = np.asarray(Image.open(img_path).convert('RGB'))
#     result = detector.detect_faces(img)
#
#     x, y, width, height = result[0]['box']
#
#     face = img[y:y + height, x:x + width]
#     # cv2.imshow('Output', face)
#     #
#     # cv2.waitKey(0)
#
#     # load img --> face detection and extract its features
#     image = Image.fromarray(face)
#     image = image.resize((224, 224))
#     face_array = np.asarray(image)
#     face_array = face_array.astype('float32')
#     expanded_img = np.expand_dims(face_array, axis=0)
#     preprocessed_img = preprocess_input(expanded_img)
#     result = model.predict(preprocessed_img).flatten()
#
#     return result
#
# def recommend(feature_list,feature):
#     similarity = []
#     for i in range(len(feature_list)):
#         similarity.append(cosine_similarity(features.reshape(1, -1), feature_list[i].reshape(1, -1))[0][0])
#
#     index_pos = sorted(list(enumerate(similarity)), reverse=True, key=lambda x: x[1])[0][0]
#     return index_pos
#
#
# st.title("Which bollywood celebrity are you?")
#
# uploaded_image = st.file_uploader('Chose an image')
#
# if uploaded_image is not None:
#     # save the image directory
#     if save_uploaded_image(uploaded_image):
#
#         #load the image
#         display_image = Image.open(uploaded_image)
#         st.image(display_image)
#
#         # extract the features
#         features = extract_features(os.path.join('uploads', uploaded_image.name), model, detector)
#         st.text(features)
#         st.text(features.shape)
#         # recommend
#         index_pos = recommend(feature_list,features)
#         st.text(index_pos)
#         #display
#         col1, col2 = st.beta_columns(2)
#
#         with col1:
#             st.header('Your Uploaded Image')
#             st.image(display_image)
#         with col2:
#             st.header('Seems like x')
#             st.image(filenames[index_pos])


import streamlit as st
from PIL import Image
import os
from mtcnn import MTCNN
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
#
# DATA_DIR = r'C:\Users\Raju\Downloads\Data'
#
# detector = MTCNN()
# model = ResNet50(include_top=False, input_shape=(224, 224, 3), pooling='avg')
# feature_list = pickle.load(open('embedding.pkl', 'rb'))
# filenames = pickle.load(open('filenames.pkl', 'rb'))
#
#
# def save_uploaded_image(uploaded_image):
#     try:
#         os.makedirs('uploads', exist_ok=True)
#         with open(os.path.join('uploads', uploaded_image.name), 'wb') as f:
#             f.write(uploaded_image.getbuffer())
#         return True
#     except Exception as e:
#         st.error(f'Upload save error: {e}')
#         return False
#
#
# def extract_features(img_path, model, detector):
#     img = np.asarray(Image.open(img_path).convert('RGB'))
#     result = detector.detect_faces(img)
#
#     x, y, width, height = result[0]['box']
#     x, y = max(0, x), max(0, y)
#
#     face = img[y:y + height, x:x + width]
#
#     image = Image.fromarray(face)
#     image = image.resize((224, 224))
#     face_array = np.asarray(image)
#     face_array = face_array.astype('float32')
#     expanded_img = np.expand_dims(face_array, axis=0)
#     preprocessed_img = preprocess_input(expanded_img)
#     result = model.predict(preprocessed_img, verbose=0).flatten()
#
#     return result
#
#
# def recommend(feature_list, feature):
#     similarity = []
#     for i in range(len(feature_list)):
#         similarity.append(cosine_similarity(feature.reshape(1, -1), feature_list[i].reshape(1, -1))[0][0])
#
#     index_pos = sorted(list(enumerate(similarity)), reverse=True, key=lambda x: x[1])[0][0]
#     return index_pos
#
#
# st.title("Which bollywood celebrity are you?")
#
# uploaded_image = st.file_uploader('Chose an image')
#
# if uploaded_image is not None:
#     if save_uploaded_image(uploaded_image):
#         display_image = Image.open(uploaded_image)
#
#         features = extract_features(os.path.join('uploads', uploaded_image.name), model, detector)
#         index_pos = recommend(feature_list, features)
#
#         matched_path = filenames[index_pos].replace('data_dir', DATA_DIR, 1)
#         predicted_actor = os.path.basename(os.path.dirname(matched_path)).replace('_', ' ')
#
#         col1, col2 = st.columns(2)
#
#         with col1:
#             st.header('Your Uploaded Image')
#             st.image(display_image)
#         with col2:
#             st.header(f'Seems like {predicted_actor}')
#             st.image(matched_path, width=300)


import streamlit as st
from PIL import Image
import os
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input

DATA_DIR = r'C:\Users\Raju\Downloads\Data'

@st.cache_resource
def load_assets():
    model = ResNet50(include_top=False, input_shape=(224, 224, 3), pooling='avg')
    feature_list = np.array(pickle.load(open('embedding.pkl', 'rb')))
    filenames = pickle.load(open('filenames.pkl', 'rb'))
    return model, feature_list, filenames

model, feature_list, filenames = load_assets()


def save_uploaded_image(uploaded_image):
    try:
        os.makedirs('uploads', exist_ok=True)
        with open(os.path.join('uploads', uploaded_image.name), 'wb') as f:
            f.write(uploaded_image.getbuffer())
        return True
    except Exception as e:
        st.error(f'Upload save error: {e}')
        return False


def extract_features(img_path, model):
    image = Image.open(img_path).convert('RGB').resize((224, 224))
    face_array = np.asarray(image, dtype='float32')
    expanded_img = np.expand_dims(face_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img)
    return model.predict(preprocessed_img, verbose=0).flatten()


def recommend(feature_list, feature):
    similarity = cosine_similarity(feature.reshape(1, -1), feature_list)[0]
    return int(np.argmax(similarity))


st.title("Which bollywood celebrity are you?")

uploaded_image = st.file_uploader('Chose an image')

if uploaded_image is not None:
    if save_uploaded_image(uploaded_image):
        display_image = Image.open(uploaded_image)

        features = extract_features(os.path.join('uploads', uploaded_image.name), model)
        index_pos = recommend(feature_list, features)

        matched_path = filenames[index_pos].replace('data_dir', DATA_DIR, 1)
        predicted_actor = os.path.basename(os.path.dirname(matched_path)).replace('_', ' ')

        col1, col2 = st.columns(2)

        with col1:
            st.header('Your Uploaded Image')
            st.image(display_image)
        with col2:
            st.header(f'Seems like {predicted_actor}')
            st.image(matched_path, width = 300)
