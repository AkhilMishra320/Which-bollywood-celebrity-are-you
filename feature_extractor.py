# 1.) Install Library
# dataset pickle dump
from keras.src.utils import img_to_array
# """
# import os
# import pickle
# data_dir = r'C:\Users\Raju\Downloads\Data'
# actors = os.listdir(r'C:\Users\Raju\Downloads\Data')
#
# filenames = []
#
# for actor in actors:
#     for file in os.listdir(os.path.join(data_dir, actor)):
#         filenames.append(os.path.join('data_dir', actor, file))
#
# pickle.dump(filenames, open('filenames.pkl', 'wb'))
# """
import os
import pickle
import numpy as np
from tqdm import tqdm
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input

PROJECT_DIR = r'C:\Users\Raju\Desktop\My Project\Boolywood-Celebrity-Predictor'
DATA_DIR = r'C:\Users\Raju\Downloads\Data'

with open(os.path.join(PROJECT_DIR, 'filenames.pkl'), 'rb') as f:
    filenames = pickle.load(f)

model = ResNet50(include_top=False, input_shape=(224, 224, 3), pooling='avg')

def feature_extractor(img_path, model):
    fixed_path = img_path.replace('data_dir', DATA_DIR, 1)
    img = image.load_img(fixed_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded_img = np.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img)

    result = model.predict(preprocessed_img).flatten()
    return result

features = []

for file in tqdm(filenames):
    features.append(feature_extractor(file, model))
pickle.dump(features, open('embedding.pkl', 'wb'))
