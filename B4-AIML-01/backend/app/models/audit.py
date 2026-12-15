"""SQLAlchemy Model for Human-in-the-Loop Audit Trails."""
import datetime
from sqlalchemy import Column, String, Integer, DateTime, Text, JSON, ForeignKey
from sqlalchemy.orm import relationship
from app.database import Base


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    claim_id = Column(String(36), ForeignKey("claims.id"), index=True)
    claim_number = Column(String(32), index=True)
    
    actor_id = Column(String(64), default="ADJ-4091")
    actor_name = Column(String(128), default="Alex Rivera (Staff Adjuster)")
    actor_role = Column(String(64), default="Claims Adjuster")
    
    # Action type: CREATED, STATUS_CHANGE, COST_OVERRIDE, SEVERITY_OVERRIDE, SIU_ESCALATION, APPROVAL, REJECTION
    action = Column(String(64), nullable=False)
    previous_value = Column(JSON, default=dict)
    new_value = Column(JSON, default=dict)
    rationale = Column(Text, default="")
    
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    claim = relationship("Claim", back_populates="audit_logs")
