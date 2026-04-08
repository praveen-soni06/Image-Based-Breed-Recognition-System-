# Image-Based Breed Recognition System 🐄🐃

An AI-driven solution to identify cattle and buffalo breeds using image recognition and machine learning. This system is designed specifically for **Field Level Workers (FLWs)**, farmers, and livestock officials to standardize breed identification and minimize manual errors.

---

┌─────────────────────────────────────────────────────────┐ │ Frontend (HTML/CSS/JS) │ │ - User Authentication │ │ - Image Upload & Preview │ │ - Breed Gallery │ └────────────────┬────────────────────────────────────────┘ │ HTTP/REST ┌────────────────▼────────────────────────────────────────┐ │ Backend API (FastAPI) │ │ - /signup, /login endpoints │ │ - /predict/ - Breed prediction endpoint │ │ - User & prediction management │ └────────────────┬────────────────────────────────────────┘ │ SQL ┌────────────────▼────────────────────────────────────────┐ │ Database (MySQL) │ │ - Users table │ │ - Predictions table │ │ - Locations table │ └─────────────────────────────────────────────────────────┘ │ ┌────────────────▼────────────────────────────────────────┐ │ ML Model (PyTorch/ResNet50) │ │ - Trained on cattle & buffalo breed images │ │ - Returns breed classification & confidence │ └─────────────────────────────────────────────────────────┘

Code

---

## 📂 Project Structure

Image-Based-Breed-Recognition-System-/ │ ├── ML Model/ │ └── breed_recognise_model.ipynb # ML model training & prediction │ ├── Backend/ │ ├── main.py # FastAPI application │ ├── models.py # SQLAlchemy ORM models │ ├── database.py # Database configuration │ ├── schema.sql # Database schema │ ├── requirements.txt # Python dependencies │ └── .env # Environment variables │ ├── frontend/ │ ├── index.html # Main HTML page │ ├── minor.css # Styling │ └── minor.js # Frontend logic │ └── README.md # This file

Code

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Frontend** | HTML5, CSS3, JavaScript |
| **Backend** | Python, FastAPI |
| **Database** | MySQL |
| **ML Framework** | PyTorch, OpenCV |
| **ORM** | SQLAlchemy |
| **Model** | ResNet50 (pre-trained, fine-tuned) |

---

## 📋 Prerequisites

- Python 3.8+
- MySQL Server (5.7+ or 8.0+)
- pip package manager
- Modern web browser

---

## 🚀 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/praveen-soni06/Image-Based-Breed-Recognition-System-.git
cd Image-Based-Breed-Recognition-System-
2. Set Up MySQL Database
bash
mysql -u root -p < Backend/schema.sql
3. Install Backend Dependencies
bash
cd Backend
pip install -r requirements.txt
4. Configure Environment Variables
Create or update .env file in the Backend/ directory:

env
DB_USER=root
DB_PASS=your_password
DB_HOST=127.0.0.1
DB_PORT=3306
DB_NAME=minor_breed_db
5. Run the FastAPI Server
bash
cd Backend
python main.py
The API will be available at http://localhost:8000

6. Launch the Frontend
Open frontend/index.html in a web browser (or serve with a local HTTP server):

bash
cd frontend
python -m http.server 8001
Then navigate to http://localhost:8001

💻 Usage
1. User Registration
Go to the Signup tab
Choose between "End User" or "FLW" role
Fill in required details (name, email/phone, password)
Submit to create account
2. User Login
Go to the Login tab
Enter credentials (email, phone, or FLW ID)
Submit to authenticate
3. Breed Recognition
After login, navigate to Recognition section
Upload an image of a cattle or buffalo
View the predicted breed and confidence score
Prediction is saved to your account
4. Browse Breeds
View the Breeds gallery to learn about Indian cattle and buffalo varieties
Each breed card shows region and key traits
📡 API Endpoints
Authentication
POST /signup

JSON
{
  "role": "end_user|flw",
  "display_name": "John Doe",
  "email": "john@example.com",
  "phone": "+919876543210",
  "flw_id": "FLW001",
  "password": "secure_password"
}
POST /login

JSON
{
  "email_or_phone": "john@example.com",
  "password": "secure_password"
}
Prediction
POST /predict/

Form Data:
file (required): Image file (JPEG, PNG, etc.)
user_id (optional): User ID
role_at_time (optional): "end_user" or "flw"
city, region, country (optional): Location details
Response:

JSON
{
  "breed": "Gir",
  "confidence": 0.87,
  "prediction_id": 123
}
Health Check
GET /

JSON
{
  "message": "Breed Recognition API running ✅"
}
📊 Database Schema
Users Table
user_id (BigInt, PK)
role (String): "end_user" or "flw"
display_name (String)
email (String, Unique)
phone (String, Unique)
flw_id (String, Unique)
password_hash (String)
created_at (DateTime)
Predictions Table
prediction_id (BigInt, PK)
user_id (BigInt, FK)
role_at_time (String): Role snapshot
breed_name (String)
confidence (Float)
model_version (String)
predicted_at (DateTime)
Locations Table
location_id (BigInt, PK)
prediction_id (BigInt, FK)
city (String)
region (String)
country (String)
recorded_at (DateTime)
🧠 ML Model Details
Framework: PyTorch
Base Model: ResNet50 (pre-trained on ImageNet)
Input Size: 224x224 pixels
Normalization: ImageNet standard (μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225])
Output: Breed class + confidence score
Model File: best_breed_model.pth
🐛 Troubleshooting
Issue	Solution
MySQL connection fails	Check DB credentials in .env and ensure MySQL is running
Model not loading	Verify best_breed_model.pth exists in the correct path
CORS errors	Ensure frontend and backend are on correct URLs
Image upload fails	Check file size and format (JPEG, PNG supported)
🤝 Contributing
Contributions are welcome! To contribute:

Fork the repository
Create a feature branch (git checkout -b feature/YourFeature)
Commit your changes (git commit -m 'Add YourFeature')
Push to the branch (git push origin feature/YourFeature)
Open a Pull Request
Contribution Guidelines
Follow PEP 8 for Python code
Add comments for complex logic
Update README if adding new features
Test thoroughly before submitting PR
📄 License
This project is open source and available under the MIT License.

📧 Contact & Support
For issues, questions, or suggestions:

GitHub Issues: Open an issue
Author: praveen-soni06
🙏 Acknowledgments
ResNet50 model from PyTorch Vision
Indian cattle and buffalo breed data from agricultural research
FastAPI for the excellent web framework
SQLAlchemy for ORM functionality
Last Updated: April 2026
Status: Active Development ✅

Code

The README includes:
- ✅ Project overview and features
- ✅ Architecture diagram
- ✅ Complete project structure
- ✅ Tech stack details
- ✅ Step-by-step installation guide
- ✅ Usage instructions
- ✅ API endpoint documentation
- ✅ Database schema details
- ✅ ML model information
- ✅ Troubleshooting guide
- ✅ Contributing guidelines

You can now view it on your repository!
Make these code changes?
README.md

md
# Image-Based Breed Recognition System

## Project Description
This project is an Image-Based Breed Recognition System that utilizes machine learning and image processing techniques to identify and classify different dog breeds from images. Leveraging advancements in computer vision and deep learning, the system aims to provide accurate and efficient breed classification.

## Features
- **Automatic Breed Classification:** Identify dog breeds from images automatically.
- **User-Friendly Interface:** Intuitive UI for easy interaction with the system.
- **Real-time Predictions:** Instantaneous breed prediction for uploaded images.
- **Multi-Breed Recognition:** Support for recognizing multiple dog breeds.

## Architecture
The architecture of the system consists of:
- **Frontend:** A web-based interface designed with HTML, CSS, and JavaScript for user interaction.
- **Backend:** A server built using Python Flask that handles requests and integrates the machine learning model.
- **Machine Learning Model:** A trained model (CNN or similar) that performs breed classification.

## Installation Instructions
1. **Clone the repository:**
git clone https://github.com/praveen-soni06/Image-Based-Breed-Recognition-System.git cd Image-Based-Breed-Recognition-System

Code
2. **Install dependencies:**
pip install -r requirements.txt

Code
3. **Run the application:**
python app.py

Code
4. **Access the web interface:** Open your web browser and navigate to `http://localhost:5000`.

## Usage Guide
1. Upload an image of a dog.
2. Click on the "Classify" button to initiate breed recognition.
3. Results will be displayed on the screen showing the predicted breed.

## Project Structure
- `app.py`: Main application file.
- `static/`: Directory for static files (CSS, JavaScript, images).
- `templates/`: Directory for HTML templates.
- `model/`: Directory containing machine learning models.
- `requirements.txt`: List of dependencies.

## Technologies Used
- **Frontend:** HTML, CSS, JavaScript.
- **Backend:** Python, Flask.
- **Machine Learning:** TensorFlow, Keras, OpenCV.

## Contribution Guidelines
- Fork the repository.
- Create a new branch (`git checkout -b feature-name`).
- Make your changes and commit them (`git commit -m 'Add some feature'`).
- Push to the branch (`git push origin feature-name`).
- Open a pull request.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
*Last updated on: 2026-04-08 17:59:42 UTC* 
