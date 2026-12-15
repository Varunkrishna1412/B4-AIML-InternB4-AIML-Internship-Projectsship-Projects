"""Audit Logs and Compliance Trail API Router."""
from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc

from app.database import get_db
from app.models.audit import AuditLog
from app.schemas.vision import AuditLogResponse

router = APIRouter(prefix="/audit", tags=["Audit Trail"])


@router.get("", response_model=List[AuditLogResponse])
def get_audit_logs(
    claim_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db)
):
    """Retrieve chronologically ordered audit logs for regulatory compliance."""
    query = db.query(AuditLog)
    if claim_id:
        query = query.filter((AuditLog.claim_id == claim_id) | (AuditLog.claim_number == claim_id))
    return query.order_by(desc(AuditLog.timestamp)).limit(limit).all()
