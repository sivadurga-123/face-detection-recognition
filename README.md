# Face Detection and Recognition AI

**Task 5:** Develop AI app for face detection/recognition using Haar cascades or deep learning models with Siamese networks or ArcFace

## Overview

This project implements a comprehensive face detection and recognition system using state-of-the-art deep learning models. It combines both classical computer vision techniques and modern neural networks for accurate and efficient face processing.

## Features

- **Face Detection**: Real-time face detection using Haar Cascades and MTCNN
- **Face Recognition**: Deep learning-based face recognition using Siamese Networks or ArcFace
- **Face Alignment**: Automatic face alignment for better recognition accuracy
- **Database Management**: Store and manage face embeddings
- **Real-time Processing**: Process video streams for live detection and recognition
- **Batch Processing**: Process multiple images efficiently

## Architecture

### Detection Models
- **Haar Cascades**: Fast, lightweight detector for real-time applications
- **MTCNN**: Multi-task CNN for high-accuracy detection with landmarks
- **RetinaFace**: Robust detection with diverse face sizes

### Recognition Models
- **Siamese Networks**: Learn face similarity using contrastive loss
- **ArcFace**: Additive Angular Margin loss for better face discrimination
- **FaceNet**: Deep learning model trained on VGGFace2 dataset
- **VGGFace**: Deep CNN architecture for face recognition

## Installation

```bash
# Clone the repository
git clone https://github.com/sivadurga-123/face-detection-recognition.git
cd face-detection-recognition

# Install dependencies
pip install -r requirements.txt
```

## Required Libraries

```
OpenCV>=4.5.0
NumPy>=1.21.0
TensorFlow>=2.10.0
Keras>=2.10.0
Pillow>=8.3.0
SciPy>=1.7.0
Matplotlib>=3.4.0
dlib>=19.22.0
```

## Usage

### Face Detection

```python
from face_detector import FaceDetector

# Initialize detector
detector = FaceDetector(model='haar')

# Detect faces in image
import cv2
image = cv2.imread('photo.jpg')
faces = detector.detect(image)

# Draw detected faces
for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

cv2.imshow('Faces', image)
cv2.waitKey(0)
```

### Face Recognition

```python
from face_recognizer import FaceRecognizer

# Initialize recognizer
recognizer = FaceRecognizer(model='arcface')

# Load face database
recognizer.load_database('faces_database/')

# Recognize face in image
image = cv2.imread('person.jpg')
identity, confidence = recognizer.recognize(image)

print(f"Person: {identity}, Confidence: {confidence:.2f}")
```

### Real-time Video Processing

```python
import cv2
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer

detector = FaceDetector(model='mtcnn')
recognizer = FaceRecognizer(model='arcface')
recognizer.load_database('faces_database/')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    
    # Detect faces
    faces = detector.detect(frame)
    
    # Recognize each face
    for (x, y, w, h) in faces:
        face_roi = frame[y:y+h, x:x+w]
        identity, conf = recognizer.recognize(face_roi)
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f'{identity} ({conf:.2f})', (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    cv2.imshow('Face Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

## Dataset Format

### Training Structure
```
faces_database/
├── person1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── image3.jpg
├── person2/
│   ├── image1.jpg
│   └── image2.jpg
└── person3/
    ├── image1.jpg
    └── image2.jpg
```

## Model Training

```python
from face_recognizer import FaceRecognizer

recognizer = FaceRecognizer(model='arcface')

# Train on custom dataset
recognizer.train(
    dataset_path='faces_database/',
    epochs=100,
    batch_size=32,
    validation_split=0.2
)

# Save trained model
recognizer.save_model('trained_model.h5')
```

## Performance Metrics

- **Accuracy**: Face recognition accuracy on test set
- **Precision/Recall**: Detection performance metrics
- **Inference Time**: Real-time processing speed (FPS)
- **Face Detection Rate**: True positive rate for face detection

## Example Output

```
Detected 3 faces in image
Face 1 (confidence: 0.95):
  - Identity: John Doe
  - Recognition confidence: 0.92
  - Face alignment: Success

Face 2 (confidence: 0.88):
  - Identity: Unknown
  - Closest match: Jane Smith (0.75)
```

## Project Structure

```
face-detection-recognition/
├── face_detector.py         # Detection implementation
├── face_recognizer.py       # Recognition implementation
├── face_aligner.py          # Face alignment module
├── README.md                # This file
├── requirements.txt         # Dependencies
├── models/                  # Pre-trained models
├── data/                    # Sample datasets
└── utils/                   # Helper functions
```

## Demo

[Demo Video Link](https://www.linkedin.com/feed/)

## Advanced Features

- [ ] Multi-face tracking in video
- [ ] Emotion recognition integration
- [ ] Age and gender estimation
- [ ] Face verification API
- [ ] Mobile app deployment
- [ ] Cloud-based face recognition service

## Privacy and Ethics

- Use consent-based face collection
- Implement proper data security measures
- Comply with facial recognition regulations
- Provide transparency in face processing

## Optimization Techniques

- **Model Quantization**: Reduce model size for mobile deployment
- **Batch Processing**: Parallel processing of multiple faces
- **GPU Acceleration**: CUDA support for faster computation
- **Face Caching**: Cache embeddings to avoid recomputation

## License

MIT License - See LICENSE file for details

## Author

Siva Durga (sivadurga-123)

## References

1. "Face Detection Using Haar Cascades" - OpenCV Documentation
2. "Joint Face Detection and Alignment using Multi-task Cascaded CNNs" - Li et al.
3. "ArcFace: Additive Angular Margin Loss for Deep Face Recognition" - Deng et al.
4. "FaceNet: A Unified Embedding for Face Recognition and Clustering" - Schroff et al.
5. "Deep Face Recognition" - Parkhi et al.

## Troubleshooting

### Common Issues

**Issue:** Face not detected in video
- **Solution:** Ensure good lighting, adjust detector parameters

**Issue:** Poor recognition accuracy
- **Solution:** Add more training samples, use better quality images

**Issue:** Slow processing speed
- **Solution:** Use GPU acceleration or reduce image resolution

**Issue:** CUDA out of memory
- **Solution:** Reduce batch size or model input size

## Contact

For questions or support, please open an issue on GitHub.
