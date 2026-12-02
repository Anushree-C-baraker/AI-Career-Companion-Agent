from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, declarative_base
from app.config import settings


db_url = settings.DATABASE_URL
if db_url.startswith("postgres://"):
    db_url = db_url.replace("postgres://", "postgresql://", 1)

if db_url.startswith("sqlite"):
    engine = create_engine(
        db_url,
        connect_args={"check_same_thread": False}
    )
else:
    engine = create_engine(
        db_url,
        pool_pre_ping=True,
        pool_recycle=300
    )

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


def ensure_schema_columns(target_engine=engine) -> None:
    """Safely add new persistence columns to existing tables if missing."""
    try:
        inspector = inspect(target_engine)
        dialect = target_engine.dialect.name
        binary_type = "BYTEA" if "postgres" in dialect else "BLOB"

        for table_name in ("resumes", "files"):
            if inspector.has_table(table_name):
                cols = {c["name"] for c in inspector.get_columns(table_name)}
                if "file_content" not in cols:
                    with target_engine.begin() as conn:
                        conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN file_content {binary_type}"))
    except Exception as exc:
        print(f"Schema compatibility check note: {type(exc).__name__}")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()