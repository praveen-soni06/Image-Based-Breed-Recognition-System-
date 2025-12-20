from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Form, status
from fastapi.middleware.cors import CORSMiddleware
import torch
import torchvision.transforms as transforms
import torchvision.models as tv_models
import cv2
import numpy as np
import pickle
from pathlib import Path
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from passlib.context import CryptContext
from .database import sessionLocal, engine, Base
from . import models
import logging

# ---------------- LOGGING ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- CONFIG ----------------
MODEL_PATH = Path(r"C:\Minor Project 5th sem\SIH2025\ML Model\best_breed_model1.pth")
LE_PATH = Path(r"C:\Minor Project 5th sem\SIH2025\ML Model\label_encoder.pkl")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- APP ----------------
app = FastAPI(title="Breed Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

Base.metadata.create_all(bind=engine)

# ---------------- DB ----------------
def get_db():
    db = sessionLocal()
    try:
        yield db
    finally:
        db.close()

# ---------------- PASSWORD ----------------
pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")

def hash_password(password: str) -> str:
    return pwd_context.hash(password)

def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ---------------- MODEL GLOBALS ----------------
model = None
le = None
num_classes = None

@app.on_event("startup")
def load_model_and_encoder():
    global model, le, num_classes
    try:
        with open(LE_PATH, "rb") as f:
            le_local = pickle.load(f)

        num_classes_local = len(le_local.classes_)
        model_local = tv_models.resnet18(weights=None)
        model_local.fc = torch.nn.Linear(model_local.fc.in_features, num_classes_local)

        model_local.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model_local.to(DEVICE)
        model_local.eval()

        model = model_local
        le = le_local
        num_classes = num_classes_local

        logger.info("Model and label encoder loaded successfully.")
    except Exception as e:
        logger.exception("Failed to load model: %s", e)

# ---------------- ROUTES ----------------

@app.post("/signup", status_code=status.HTTP_201_CREATED)
def signup(
    display_name: str = Form(...),
    email: str = Form(None),
    phone: str = Form(None),
    password: str = Form(...),
    role: str = Form("end_user"),
    flw_id: str = Form(None),
    db: Session = Depends(get_db),
):
    if not email and not phone:
        raise HTTPException(status_code=400, detail="Email or phone is required")

    if email and db.query(models.User).filter(models.User.email == email).first():
        raise HTTPException(status_code=400, detail="Email already registered")

    if phone and db.query(models.User).filter(models.User.phone == phone).first():
        raise HTTPException(status_code=400, detail="Phone already registered")

    if flw_id and db.query(models.User).filter(models.User.flw_id == flw_id).first():
        raise HTTPException(status_code=400, detail="FLW ID already registered")

    user = models.User(
        role=role,
        display_name=display_name,
        email=email,
        phone=phone,
        flw_id=flw_id,
        password_hash=hash_password(password),
    )

    db.add(user)
    try:
        db.commit()
        db.refresh(user)
    except IntegrityError as e:
        db.rollback()
        raise HTTPException(status_code=400, detail="User already exists")

    return {
        "message": "Signup successful",
        "user_id": user.user_id,
        "display_name": user.display_name,
        "role": user.role
    }

@app.post("/login")
def login(
    email_or_phone: str = Form(None),
    flw_id: str = Form(None),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    user = None

    if flw_id:
        user = db.query(models.User).filter(models.User.flw_id == flw_id).first()
    elif email_or_phone:
        user = db.query(models.User).filter(
            (models.User.email == email_or_phone) |
            (models.User.phone == email_or_phone)
        ).first()

    if not user or not verify_password(password, user.password_hash):
        raise HTTPException(status_code=400, detail="Invalid credentials")

    return {
        "message": "Login successful",
        "user_id": user.user_id,
        "display_name": user.display_name,
        "role": user.role
    }

@app.post("/predict/")
async def predict(
    file: UploadFile = File(...),
    user_id: int = Form(None),
    role_at_time: str = Form("end_user"),
    city: str = Form(None),
    region: str = Form(None),
    country: str = Form(None),
    db: Session = Depends(get_db),
):
    if model is None or le is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        top_prob, top_idx = torch.max(probs, dim=1)
        breed = le.inverse_transform(top_idx.cpu().numpy())[0]
        confidence = float(top_prob.cpu().item())

    logger.info(f"Prediction -> {breed} ({confidence})")

    pred = models.Prediction(
        user_id=user_id,
        role_at_time=role_at_time,
        breed_name=breed,
        confidence=confidence,
    )
    db.add(pred)
    db.commit()
    db.refresh(pred)

    return {
        "breed": breed,
        "confidence": confidence,
        "confidance": confidence,  # for frontend compatibility
        "prediction_id": pred.prediction_id
    }

@app.get("/")
def root():
    return {"message": "Breed Recognition API running ✅"}
