# Backend/models.py
from sqlalchemy import Column, BigInteger, String, Float, ForeignKey, DateTime
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from .database import Base


class User(Base):
    __tablename__ = "users"

    user_id = Column(BigInteger, primary_key=True, autoincrement=True)

    # 'end_user' or 'flw'
    role = Column(String(32), nullable=False, default="end_user")
    display_name = Column(String(255), nullable=False)
    email = Column(String(255), nullable=True, unique=True)
    phone = Column(String(32), nullable=True, unique=True)
    # Government ID for FLW (optional for normal users)
    flw_id = Column(String(128), nullable=True, unique=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    predictions = relationship(
        "Prediction",
        back_populates="user",
        cascade="all, delete-orphan"
    )

    def __repr__(self):
        return f"<User(id={self.user_id}, email={self.email}, phone={self.phone})>"


class Prediction(Base):
    __tablename__ = "predictions"

    prediction_id = Column(BigInteger, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey("users.user_id"), nullable=True)
    # snapshot of role when prediction was made: 'end_user' or 'flw'
    role_at_time = Column(String(16), nullable=False, default="end_user")
    breed_name = Column(String(255), nullable=False)
    confidence = Column(Float, nullable=True)
    model_version = Column(String(128), nullable=True)
    predicted_at = Column(DateTime, server_default=func.now(), nullable=False)
    user = relationship("User", back_populates="predictions")
    location = relationship(
        "Location",
        back_populates="prediction",
        uselist=False,
        cascade="all, delete-orphan"
    )

    def __repr__(self):
        return f"<Prediction(id={self.prediction_id}, breed={self.breed_name}, conf={self.confidence})>"


class Location(Base):
    __tablename__ = "locations"
    location_id = Column(BigInteger, primary_key=True, autoincrement=True)
    prediction_id = Column(BigInteger, ForeignKey("predictions.prediction_id"), nullable=False)
    city = Column(String(255), nullable=True)
    region = Column(String(255), nullable=True)
    country = Column(String(255), nullable=True)
    recorded_at = Column(DateTime, server_default=func.now(), nullable=False)
    prediction = relationship("Prediction", back_populates="location")
    def __repr__(self):
        return f"<Location(id={self.location_id}, city={self.city}, country={self.country})>"
