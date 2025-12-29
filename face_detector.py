import cv2
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
import os

class FaceDetector:
    """Face detection and recognition system using OpenCV and Deep Learning"""
    
    def __init__(self, cascade_path=None):
        # Initialize Haar Cascade for face detection
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.face_recognizer = None
        self.face_model = None
        
    def detect_faces_in_image(self, image_path, scale_factor=1.1, min_neighbors=4):
        """Detect faces in an image using Haar Cascade"""
        if not os.path.exists(image_path):
            return None, []
        
        img = cv2.imread(image_path)
        if img is None:
            return None, []
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(30, 30)
        )
        
        return img, faces
    
    def detect_faces_in_video(self, video_path, output_path=None, scale_factor=1.1):
        """Detect faces in a video file"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return False
        
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=scale_factor)
            
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            if output_path:
                out.write(frame)
        
        cap.release()
        if output_path:
            out.release()
        
        return True
    
    def detect_faces_webcam(self, scale_factor=1.1):
        """Real-time face detection from webcam"""
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=scale_factor)
            
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, 'Face', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
            
            cv2.imshow('Face Detection', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def build_recognition_model(self, input_shape=(48, 48, 1)):
        """Build a CNN model for face recognition"""
        self.face_model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            Flatten(),
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(7, activation='softmax')  # 7 emotion classes
        ])
        
        self.face_model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.face_model
    
    def save_model(self, filepath):
        """Save the trained model"""
        if self.face_model:
            self.face_model.save(filepath)
    
    def load_model(self, filepath):
        """Load a pre-trained model"""
        self.face_model = load_model(filepath)
        return self.face_model

def main():
    print('Face Detection and Recognition System')
    print('Using Haar Cascade for detection and Deep Learning for recognition')
    
    # Initialize detector
    detector = FaceDetector()
    print('Face detector initialized and ready.')
    # Build recognition model
    detector.build_recognition_model()
    print('Face recognition model built.')

if __name__ == '__main__':
    main()
