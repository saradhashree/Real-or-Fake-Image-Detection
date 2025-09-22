import numpy as np  
import pandas as pd 
import cv2 
import os 
import pickle 
import random 
from random import shuffle 
from tqdm import tqdm 
import tensorflow as tf 
from tensorflow import keras 
from tensorflow.keras.layers import Dense, Reshape, Flatten 
from tensorflow.keras.models import Sequential 
from tensorflow.keras.optimizers import Adam 
from tensorflow.keras.preprocessing.image import load_img, img_to_array 
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, Conv2D, MaxPooling2D, BatchNormalization 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score 
import matplotlib.pyplot as plt

# list kaggle input files
for dirname, _, filenames in os.walk('/kaggle/input'): 
    for filename in filenames: 
        print(os.path.join(dirname, filename)) 

# ---------------------- GAN Components ----------------------

def build_generator(latent_dim): 
    model = Sequential() 
    model.add(Dense(128, input_dim=latent_dim, activation='relu')) 
    model.add(Dense(784, activation='sigmoid')) 
    model.add(Reshape((28, 28, 1))) 
    return model 

def build_discriminator(img_shape): 
    model = Sequential() 
    model.add(Flatten(input_shape=img_shape)) 
    model.add(Dense(128, activation='relu')) 
    model.add(Dense(1, activation='sigmoid')) 
    return model 

def build_gan(generator, discriminator): 
    discriminator.trainable = False 
    model = Sequential() 
    model.add(generator) 
    model.add(discriminator) 
    model.compile(loss='binary_crossentropy', optimizer=Adam(lr=0.0002, beta_1=0.5)) 
    return model 

def load_real_samples(): 
    (X_train, _), (_, _) = tf.keras.datasets.mnist.load_data() 
    X_train = X_train / 127.5 - 1.0   
    X_train = np.expand_dims(X_train, axis=-1) 
    return X_train 

def generate_latent_points(latent_dim, batch_size): 
    return np.random.randn(batch_size, latent_dim) 

def generate_fake_samples(generator, latent_dim, batch_size): 
    noise = generate_latent_points(latent_dim, batch_size) 
    generated_samples = generator.predict(noise) 
    return generated_samples 

# ---------------------- Dataset Paths ----------------------

real = r"C:\Users\srisu\OneDrive\Desktop\DEEP FAKE OR REAL\training_fake" 
fake = r"C:\Users\srisu\OneDrive\Desktop\DEEP FAKE OR REAL\training_real" 

real_path = os.listdir(real) 
fake_path = os.listdir(fake) 

Image_Size= 256 
Batch_Size = 32 
Channels=3 
Epochs=50 

dataset = tf.keras.preprocessing.image_dataset_from_directory( 
    r"C:\Users\srisu\OneDrive\Desktop\DEEP FAKE OR REAL\Dataset", 
    shuffle=True, 
    image_size = (Image_Size,Image_Size), 
    batch_size=Batch_Size) 

class_names = dataset.class_names 
print(class_names)

for image_batch, label_batch in dataset.take(1): 
    print(image_batch.shape) 
    print(label_batch.numpy()) 

for image_batch, label_batch in dataset.take(1): 
    plt.imshow(image_batch[0].numpy().astype("uint8")) 
    plt.title(class_names[label_batch[0]]) 
    plt.show()

# ---------------------- Data Preprocessing ----------------------

img_size = 128 

def create_training_data(): 
    training_data = [] 
    y=[] 
    for img in tqdm(real_path[:981]): 
        path = os.path.join(real, img)  
        image = cv2.resize(cv2.imread(path), (img_size,img_size)) 
        training_data.append(np.array(image)) 
        y.append(1) 

    for img in tqdm(fake_path[:860]): 
        path = os.path.join(fake, img) 
        image = cv2.resize(cv2.imread(path), (img_size,img_size)) 
        training_data.append(np.array(image))   
        y.append(0) 
    return(training_data,y) 

def create_test_data(): 
    test_data = [] 
    output_data=[] 
    for img in tqdm(real_path[981:]): 
        path = os.path.join(real, img) 
        image = cv2.resize(cv2.imread(path), (img_size,img_size)) 
        test_data.append(np.array(image)) 
        output_data.append(1) 

    for img in tqdm(fake_path[860:]): 
        path = os.path.join(fake, img) 
        image = cv2.resize(cv2.imread(path), (img_size,img_size)) 
        test_data.append(np.array(image)) 
        output_data.append(0) 
    return(test_data,output_data) 

X_train,Y_train = create_training_data() 
X_test,Y_test= create_test_data()  

# Shuffle training set
l=list(zip(X_train,Y_train)) 
shuffle(l) 
X_train,Y_train=zip(*l) 

X_train = np.array(X_train) / 255.0 
Y_train=np.array(Y_train) 

X_test = np.array(X_test) / 255.0 
Y_test=np.array(Y_test) 

print(X_train.shape[1:]) 
print(X_train.shape[:])  

# ---------------------- CNN Model ----------------------

model = Sequential() 
model.add(Conv2D(64,(3,3), input_shape=X_train.shape[1:]))  
model.add(MaxPooling2D(pool_size=(2,2))) 
model.add(Activation("relu"))  

model.add(Conv2D(32,(3,3)))   
model.add(MaxPooling2D(pool_size=(2,2))) 
model.add(Activation("relu")) 

model.add(Conv2D(16,(3,3)))  
model.add(MaxPooling2D(pool_size=(2,2))) 
model.add(Activation("relu")) 

model.add(Flatten())  
model.add(Dense(128, kernel_regularizer="l2")) 
model.add(Activation("relu")) 
model.add(Dropout(0.12)) 
model.add(Dense(1))  
model.add(Activation("sigmoid")) 

opt = keras.optimizers.Adam(learning_rate=0.001) 
model.compile(loss="binary_crossentropy", optimizer=opt, metrics=['accuracy']) 

history=model.fit(X_train, Y_train, batch_size=64, epochs=15, validation_split=0.5) 

# Plot accuracy
plt.plot(history.history['accuracy']) 
plt.plot(history.history['val_accuracy']) 
plt.title('Model Accuracy') 
plt.ylabel('Accuracy') 
plt.xlabel('Epoch') 
plt.legend(['Train', 'Validation'], loc='upper left') 
plt.show() 
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# Display and predict the first image from the dataset
for image_batch, label_batch in dataset.take(1):
    first_image = image_batch[0].numpy().astype('uint8')
    first_label = label_batch[0].numpy()
    print("First image to predict:")
    plt.imshow(first_image)
    plt.show()
    print("Actual label:", class_names[first_label])
    
    batch_pred = model.predict(image_batch)
    print("Predicted label:", class_names[np.argmax(batch_pred[0])])

# Function to predict a single image
def pred(model, img):
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # Add batch dimension
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * np.max(predictions[0]), 2)
    return predicted_class, confidence

# Display predictions on 9 images from the test dataset
plt.figure(figsize=(15, 15))
for images, labels in test_ds.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        predicted_class, confidence = pred(model, images[i].numpy())
        actual_class = class_names[labels[i].numpy()]
        plt.title(f"Actual: {actual_class}\nPredicted: {predicted_class}\nConfidence: {confidence}%")
        plt.axis("off")
plt.show()
