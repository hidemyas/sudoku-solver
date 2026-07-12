import cv2
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from models.simplePreprocessor import SimplePreprocessor
from models.simpleDatasetLoader import SimpleDatasetLoader
from imutils import paths

import numpy as np
import tensorflow as tf
from tensorflow.keras import datasets,layers
import os


class predictNumber:
    def __init__(self,model_name="model.keras",dataset_path="dataset/data",model_folder_path="models"):
        self.model_name=model_name
        self.datase_path = dataset_path
        self.model_folder_path = model_folder_path
        self.model_path=model_folder_path+"/"+model_name
        self.model = None
        self.data_w=28
        self.data_h=28
        self.labels_path="models/classes.npy"
        self.label_encoder = None
        self.trainData = {}
        self.classes = None

    def prepare(self):
        imagePaths = list(paths.list_images(self.datase_path))

        sp = SimplePreprocessor(self.data_w, self.data_h, cv2.IMREAD_GRAYSCALE)
        sdl = SimpleDatasetLoader(preprocessors=[sp])
        (data, labels) = sdl.load(imagePaths, verbose=500)

        print("[INFO] özellik matrix: {:.1f}MB".format(
            data.nbytes / (1024 * 1024.0)))

        le = LabelEncoder()
        labels = le.fit_transform(labels)


        self.setLabelEncoder(le)
        self.setClasses(le.classes_)
        np.save(self.labels_path, le.classes_)

        trainX, tempX, trainY, tempY = train_test_split(
            data,
            labels,
            test_size=0.30,
            random_state=42,
            stratify=labels
        )

        valX, testX, valY, testY = train_test_split(
            tempX,
            tempY,
            test_size=0.50,
            random_state=42,
            stratify=tempY
        )
        self.setTrainData('trainX',trainX)
        self.setTrainData('trainY',trainY)
        self.setTrainData('valX',valX)
        self.setTrainData('valY',valY)
        self.setTrainData('testX',testX)
        self.setTrainData('testY',testY)

    def train(self):
        data_augmentation = tf.keras.Sequential([
            layers.RandomRotation(0.05),
            layers.RandomTranslation(0.07, 0.07),
            layers.RandomZoom(0.07),
        ])

        le = self.getLabelEncoder()

        model = tf.keras.Sequential([
            layers.Input(shape=(28, 28, 1)),

            layers.Rescaling(1.0 / 255),
            data_augmentation,

            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(2),

            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(2),

            layers.Conv2D(128, 3, padding="same", activation="relu"),

            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.35),
            layers.Dense(len(le.classes_), activation="softmax")
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )



        callbacks = self.getCallbacks()

        trainX = self.getTrainData('trainX')
        trainY = self.getTrainData('trainY')
        valX = self.getTrainData('valX')
        valY = self.getTrainData('valY')
        testX = self.getTrainData('testX')
        testY = self.getTrainData('testY')

        history = model.fit(
            trainX,
            trainY,
            validation_data=(valX, valY),
            epochs=40,
            batch_size=32,
            callbacks=callbacks,
            shuffle=True
        )

        # test_loss, test_accuracy = model.evaluate(testX, testY, verbose=0)
        self.setModel(model)



    def load_model(self):
        if os.path.exists(self.getModelPath()):
            new_model = tf.keras.models.load_model(self.getModelPath())
            self.model = new_model
            classes = np.load(self.labels_path, allow_pickle=True)
            self.classes = classes
            print('[INFO] Load CNN Model')
        else:
            self.prepare()
            self.train()
            print("[INFO] Model Trained !")

    def predict(self,imgArray):
        if self.model is None:
            self.load_model()
            print("[INFO] Mpdel Loaded !")
        probabilities = self.model.predict(imgArray, verbose=0)[0]

        predicted_index = np.argmax(probabilities)
        classes = self.getClasses()
        predicted_digit = classes[predicted_index]
        # confidence = probabilities[predicted_index]

        return predicted_digit

    def predictImage(self,image,index=0):
        # image = self.imageFilter(image,5)
        # cv2.imwrite(f'custom/export_example_3_{index}.png', image)
        (w, h) = ( self.get_data_w(), self.get_data_h() )
        test_image = cv2.resize(
            image,
            (w, h),
            interpolation=cv2.INTER_AREA
        )
        img_array = test_image.astype(np.float32)
        img_array = np.expand_dims(img_array, axis=-1)
        img_array = np.expand_dims(img_array, axis=0)
        return self.predict(img_array)

    def imageFilter(self,image, kernel_size=3):
        pad_size = kernel_size // 20

        padded_img = np.pad(image, pad_size, mode='edge')

        windows = np.lib.stride_tricks.sliding_window_view(padded_img, (kernel_size, kernel_size))

        filtered_img = np.median(windows, axis=(2, 3))

        return filtered_img.astype(np.uint8)
        # print(imgArray)

    def getCallbacks(self):
        model_saved_path = self.getModelPath()
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                model_saved_path,
                monitor="val_loss",
                save_best_only=True,
                mode="min",
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-6,
                verbose=1
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=6,
                restore_best_weights=True,
                verbose=1
            )
        ]
        return callbacks

    def getModelPath(self):
        return self.model_path

    def getLabelEncoder(self):
        return self.label_encoder

    def setLabelEncoder(self,le):
        self.label_encoder = le

    def getTrainData(self,param):
        return self.trainData[param]

    def setTrainData(self,name,data):
        self.trainData[name] = data

    def setModel(self,model):
        self.model = model

    def get_data_w(self):
        return self.data_w
    def get_data_h(self):
        return self.data_h
    def getClasses(self):
        return self.classes

    def setClasses(self,clasees):
        self.classes = clasees

# predict_number = predictNumber()
# predict_number.load_model()

# test_image = cv2.imread("game_0.png", cv2.IMREAD_GRAYSCALE)
# tahmin = predict_number.predictImage(test_image)
# print(tahmin)
# test_image = cv2.imread("game_3.png", cv2.IMREAD_GRAYSCALE)
# tahmin = predict_number.predictImage(test_image)
# print(tahmin)