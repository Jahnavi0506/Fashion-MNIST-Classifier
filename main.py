import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import os

working_dir=os.path.dirname(os.path.abspath(__file__))
model_path=f'{working_dir}/fashion_mnist_cnn.h5'
model=tf.keras.models.load_model(model_path)

class_names=['T-Shirt/Top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle Boot']

def proprocess_image(image):
    img=Image.open(image)
    img=img.resize((28,28))
    img=img.convert('L')
    img_arr=np.array(img)
    img_arr=img_arr/255.0
    img_arr=img_arr.reshape(1,28,28,1)
    return img_arr
st.title("Fashion MNIST Classifier")
uploaded_image=st.file_uploader("Choose an image...",type=["jpg","png","jpeg"])
if uploaded_image is not None:
    image=Image.open(uploaded_image)
    col1,col2=st.columns(2)
    with col1:
        resized_image=image.resize((150,150))
        st.image(resized_image)
    with col2:
        if st.button("Predict"):
            img_array=proprocess_image(uploaded_image)
            result=model.predict(img_array)
            st.write(result)
            predicted_class=np.argmax(result)
            prediction=class_names[predicted_class]
            st.success(f"Predicted Class: {prediction}")
