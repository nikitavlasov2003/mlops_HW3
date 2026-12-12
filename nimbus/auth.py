import os
import secrets

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from nimbus.database import open_connection

bearer = HTTPBearer(auto_error=False)


def get_identity(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
):
    if credentials is None:
        raise HTTPException(401, "Требуется токен", headers={"WWW-Authenticate": "Bearer"})
    if request.query_params:
        raise HTTPException(422, "Параметры запроса не поддерживаются")

    configured_tokens = {}
    for name, value in os.environ.items():
        if name.startswith("NIMBUS_TOKEN_") and value:
            user_id = name[len("NIMBUS_TOKEN_"):].lower()
            configured_tokens[user_id] = value
    if not configured_tokens:
        raise HTTPException(503, "Токены не настроены")

    matches = []
    for user_id, token in configured_tokens.items():
        if secrets.compare_digest(credentials.credentials.encode(), token.encode()):
            matches.append(user_id)
    if len(matches) > 1:
        raise HTTPException(503, "Ошибка настройки токенов")
    if not matches:
        raise HTTPException(401, "Некорректный токен", headers={"WWW-Authenticate": "Bearer"})

    with open_connection() as connection:
        identity = connection.execute(
            "SELECT user_id, tenant_id, role FROM nimbus.identities WHERE user_id = %s",
            (matches[0],),
        ).fetchone()
    if identity is None:
        raise HTTPException(401, "Некорректный токен", headers={"WWW-Authenticate": "Bearer"})
    return identity
