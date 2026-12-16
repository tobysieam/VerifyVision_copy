"""认证相关接口：注册、登录、注销、当前用户。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.deps import get_auth_service, get_bearer_token, get_current_context
from app.api.schemas import LoginRequest, RegisterRequest
from app.auth.models import AuthContext
from app.auth.service import AuthService
from app.errors import PermissionDeniedError

router = APIRouter(prefix="/api/auth", tags=["认证"])


@router.post("/register", status_code=201)
def register(payload: RegisterRequest, auth_service: AuthService = Depends(get_auth_service)) -> dict:
    if payload.role == "admin":
        raise PermissionDeniedError("管理员账号不能通过公开注册创建，请由系统管理员在后台添加")
    user = auth_service.register(
        payload.username,
        payload.password,
        role=payload.role,
        display_name=payload.display_name,
        operator=payload.username,
    )
    return {"message": "注册成功", "user": user}


@router.post("/login")
def login(
    payload: LoginRequest,
    request: Request,
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    client_info = ""
    if request.client is not None:
        client_info = f"{request.client.host}:{request.client.port}"
    return auth_service.login(payload.username, payload.password, client_info=client_info)


@router.post("/logout")
def logout(
    token: str = Depends(get_bearer_token),
    context: AuthContext = Depends(get_current_context),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    success = auth_service.logout(token)
    return {
        "success": success,
        "message": "已退出登录" if success else "会话不存在或已注销",
        "operator": context.username,
    }


@router.get("/me")
def me(context: AuthContext = Depends(get_current_context)) -> dict:
    payload = context.to_dict()
    payload["permissions"] = sorted(context.user.permissions())
    return payload
