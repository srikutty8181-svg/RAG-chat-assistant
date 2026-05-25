"""
Bonus: JWT Authentication
POST /auth/register  – create a user
POST /auth/login     – get a JWT token
"""
from datetime import datetime, timedelta
from fastapi import APIRouter, HTTPException, status, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from passlib.context import CryptContext
from jose import JWTError, jwt
from tinydb import TinyDB, Query
from app.models.schemas import UserCreate, UserLogin, Token
from app.utils.config import get_settings

router = APIRouter(prefix="/auth", tags=["auth"])
settings = get_settings()

_pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")
_bearer = HTTPBearer(auto_error=False)
_db = TinyDB("users.json")
_UserQ = Query()


def _hash(password: str) -> str:
    return _pwd_ctx.hash(password)


def _verify(plain: str, hashed: str) -> bool:
    return _pwd_ctx.verify(plain, hashed)


def _create_token(username: str) -> str:
    expire = datetime.utcnow() + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    return jwt.encode(
        {"sub": username, "exp": expire},
        settings.SECRET_KEY,
        algorithm="HS256",
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
) -> str:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(credentials.credentials, settings.SECRET_KEY, algorithms=["HS256"])
        username: str = payload.get("sub")
        if username is None:
            raise HTTPException(status_code=401, detail="Invalid token")
        return username
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


@router.post("/register", status_code=201)
async def register(body: UserCreate):
    if _db.search(_UserQ.username == body.username):
        raise HTTPException(status_code=409, detail="Username already exists")
    _db.insert({"username": body.username, "password": _hash(body.password)})
    return {"message": "User created successfully"}


@router.post("/login", response_model=Token)
async def login(body: UserLogin):
    user = _db.search(_UserQ.username == body.username)
    if not user or not _verify(body.password, user[0]["password"]):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return Token(access_token=_create_token(body.username))
