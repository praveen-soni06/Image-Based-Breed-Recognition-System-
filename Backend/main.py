<<<<<<< HEAD
# Backend/main.py
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Form, status
from fastapi.middleware.cors import CORSMiddleware
import torch
import torchvision.transforms as transforms
import torchvision.models as tv_models
=======
# backend/main.py
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import torchvision.transforms as transforms
import torchvision.models as models
>>>>>>> bc1731e49072befe8fa778fa2cc6d4f028b863a5
import cv2
import numpy as np
import pickle
from pathlib import Path
<<<<<<< HEAD
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from passlib.context import CryptContext
from .database import sessionLocal, engine, Base
from . import models
import logging

# basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------- CONFIG --------
MODEL_PATH = Path(r"C:\Minor Project 5th sem\SIH2025\ML Model\best_breed_model1.pth")
LE_PATH = Path(r"C:\Minor Project 5th sem\SIH2025\ML Model\label_encoder.pkl")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- FASTAPI APP + CORS --------
app = FastAPI(title="Breed Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
=======

# -------- CONFIG --------
MODEL_PATH = Path("D:/SH/SIH2025/ML Model/best_breed_model1.pth")
LE_PATH = Path("D:/SH/SIH2025/ML Model/label_encoder.pkl")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- LOAD MODEL --------
with open(LE_PATH, "rb") as f:
    le = pickle.load(f)

num_classes = len(le.classes_)

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# -------- TRANSFORM --------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -------- FASTAPI APP --------
app = FastAPI(title="Breed Recognition API")

# Enable CORS for your frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to your frontend domain in production
    allow_credentials=True,
>>>>>>> bc1731e49072befe8fa778fa2cc6d4f028b863a5
    allow_methods=["*"],
    allow_headers=["*"],
)

<<<<<<< HEAD
Base.metadata.create_all(bind=engine)

# DB dependency
def get_db():
    db = sessionLocal()
    try:
        yield db
    finally:
        db.close()

pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")

def hash_password(password: str) -> str:
    return pwd_context.hash(password)

def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)

# -------- IMAGE TRANSFORM --------
transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)

# -------- MODEL + ENCODER GLOBALS --------
model = None
le = None
num_classes = None

@app.on_event("startup")
def load_model_and_encoder():
    """
    Load label encoder and model at startup.
    If loading fails, /predict will return 503 until fixed.
    """
    global model, le, num_classes
    try:
        with open(LE_PATH, "rb") as f:
            le_local = pickle.load(f)
        num_classes_local = len(le_local.classes_)

        model_local = tv_models.resnet18(weights=None)
        model_local.fc = torch.nn.Linear(model_local.fc.in_features, num_classes_local)

        state = torch.load(MODEL_PATH, map_location=DEVICE)
        model_local.load_state_dict(state)
        model_local.to(DEVICE)
        model_local.eval()

        le = le_local
        num_classes = num_classes_local
        model = model_local

        logger.info("Model and label encoder loaded successfully.")
    except Exception as e:
        logger.exception("Failed to load model or label encoder at startup: %s", e)
        model = None
        le = None
        num_classes = None

# =============== ROUTES ===============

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
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email or phone is required"
        )

    # email existing check
    if email:
        existing = db.query(models.User).filter(models.User.email == email).first()
        if existing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Email already registered"
            )

    # phone existing check
    if phone:
        existing = db.query(models.User).filter(models.User.phone == phone).first()
        if existing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Phone already registered"
            )

    # flw_id uniqueness
    if flw_id:
        existing = db.query(models.User).filter(models.User.flw_id == flw_id).first()
        if existing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="FLW ID already registered"
            )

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
    except IntegrityError as ie:
        db.rollback()
        logger.exception("DB IntegrityError during signup: %s", ie)
        msg = "Database integrity error"
        if "email" in str(ie).lower():
            msg = "Email already registered"
        elif "phone" in str(ie).lower():
            msg = "Phone already registered"
        elif "flw" in str(ie).lower():
            msg = "FLW ID already registered"
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)

    return {"message": "Signup successful", "display_name": user.display_name}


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
        user = (
            db.query(models.User)
            .filter(
                (models.User.email == email_or_phone) |
                (models.User.phone == email_or_phone)
            )
            .first()
        )

    if not user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid credentials"
        )

    if not verify_password(password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid credentials"
        )

    return {"message": "Login successful","user_id": user.user_id,"display_name": user.display_name,"role": user.role}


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
    # checking model & encoder are loaded
    if model is None or le is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Try again later."
        )

    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image file"
        )

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        top_prob, top_idx = torch.max(probs, dim=1)
        breed = le.inverse_transform(top_idx.cpu().numpy())[0]
        confidence = float(top_prob.cpu().item())

    # Store prediction
    pred = models.Prediction(
        user_id=user_id,
        role_at_time=role_at_time,
        breed_name=breed,
        confidence=confidence,
    )
    db.add(pred)
    try:
        db.commit()
        db.refresh(pred)
    except Exception as e:
        db.rollback()
        logger.exception("Failed to store prediction: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save prediction"
        )

    loc_id = None
    if city or region or country:
        loc = models.Location(
            prediction_id=pred.prediction_id,
            city=city,
            region=region,
            country=country,
        )
        db.add(loc)
        try:
            db.commit()
            db.refresh(loc)
            loc_id = loc.location_id
        except Exception as e:
            db.rollback()
            logger.exception("Failed to store location: %s", e)
            # location optional, just log

    # Return both keys for compatibility with JS
    return {
        "breed": breed,
        "confidence": confidence,
        "confidance": confidence,
        "prediction_id": pred.prediction_id,
        "location_id": loc_id,
    }


@app.get("/")
async def root():
    return {
        "message": "Breed Recognition API is running ✅",
        "model_loaded": bool(model is not None and le is not None),
    }
=======
# -------- PREDICTION ENDPOINT --------
@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            return JSONResponse(status_code=400, content={"error": "Invalid image"})

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = transform(img).unsqueeze(0).to(DEVICE)

        # Prediction
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            top_prob, top_idx = torch.max(probs, dim=1)
            breed = le.inverse_transform(top_idx.cpu().numpy())[0]

        return {"breed": breed, "confidence": float(top_prob.cpu().item())}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# -------- HEALTH CHECK --------
@app.get("/")
async def root():
    return {"message": "Breed Recognition API is running ✅"}
>>>>>>> bc1731e49072befe8fa778fa2cc6d4f028b863a5
