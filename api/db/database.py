# SQLAlchemy DB session and initialization for extracted JSON
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from api.db.models import Base
import os

DB_PATH = os.environ.get("EXTRACTED_JSON_DB_PATH", "sqlite:///extracted_json.db")
engine = create_engine(DB_PATH, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
	Base.metadata.create_all(bind=engine)
