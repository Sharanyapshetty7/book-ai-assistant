from fastapi import Request

from app.backend.services.documents import DocumentService


def get_service(request: Request) -> DocumentService:
    return request.app.state.service
