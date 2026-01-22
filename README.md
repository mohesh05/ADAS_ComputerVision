# 🚗 ADAS Safety System using Computer Vision

This project is a Computer Vision based **ADAS (Advanced Driver Assistance System)** prototype that analyzes **dashcam road video** and shows real-time safety alerts in a **Streamlit dashboard**.

It includes 3 main safety modules:
1. **Forward Collision Warning (FCW)** using **Time-to-Collision (TTC)**
2. **Road Surface Damage / Pothole Detection** using a **custom-trained YOLOv8 model**
3. **Blind Spot Detection** using **ROI-based (Region of Interest) zone monitoring**

---

## ✅ Key Features
- **Real-time vehicle/person detection** (YOLOv8)
- **FCW alerts:** `SAFE / WARNING / DANGER` based on TTC estimation
- **Pothole detection:** bounding boxes + alert status
- **Blind spot warning:** detects vehicles in left/right side zones
- **Live dashboard:** shows processed video + alerts + FPS + stats

---

## 🧠 How It Works (Short)
- **FCW (TTC):** detects the front target vehicle and estimates collision risk by tracking changes in object size over time.
- **Pothole detection:** uses a trained YOLO model (`pothole.pt`) to detect potholes in road frames.
- **Blind spot detection:** checks if detected vehicles fall inside predefined left/right ROI zones.

---

## 🛠️ Technologies Used
- **Python**
- **OpenCV**
- **Ultralytics YOLOv8**
- **Streamlit**
- **NumPy**

---

## 📁 Project Structure
ADAS_ComputerVision_Project/
│
├── app.py # Streamlit dashboard (main file)
├── requirements.txt # required Python libraries
│
├── models/
│ ├── pothole.pt # trained pothole detection model
│
├── videos/
│ └── test_road.mp4 # sample video for testing
│
├── utils/
│ ├── helper.py # drawing + utility functions
│ ├── pothole.py # pothole alert logic
│ ├── blindspot.py # blind spot ROI logic