"""SQLAlchemy database models"""

from sqlalchemy import Column, String, Integer, Float, DateTime, Text, ForeignKey, JSON, Boolean
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid

from .session import Base


class User(Base):
    """User model"""
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    api_key = Column(String(255), unique=True, nullable=False, index=True)
    queries_per_day = Column(Integer, default=20)
    tokens_per_month = Column(Integer, default=1000000)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    jobs = relationship("Job", back_populates="user", cascade="all, delete-orphan")
    cost_tracking = relationship("CostTracking", back_populates="user", cascade="all, delete-orphan")
    api_keys = relationship("ApiKey", back_populates="user", cascade="all, delete-orphan")


class ApiKey(Base):
    """API key for programmatic access (CLI, scripts). Hashed storage, lookup by prefix."""
    __tablename__ = "api_keys"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True)
    name = Column(String(100), nullable=True)  # optional label e.g. "CLI"
    key_lookup_prefix = Column(String(20), unique=True, nullable=False, index=True)  # first N chars of key for lookup
    key_hash = Column(String(64), nullable=False)  # sha256 hex
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    user = relationship("User", back_populates="api_keys")


class Job(Base):
    """Job model"""
    __tablename__ = "jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True)
    status = Column(String(50), nullable=False, default="pending", index=True)  # pending, running, completed, failed
    query = Column(Text, nullable=False)
    result = Column(Text, nullable=True)
    cost = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    user = relationship("User", back_populates="jobs")
    reports = relationship("Report", back_populates="job", cascade="all, delete-orphan")
    state_history = relationship("StateHistory", back_populates="job", cascade="all, delete-orphan")
    execution_traces = relationship("ExecutionTrace", back_populates="job", cascade="all, delete-orphan")
    audit_logs = relationship("AuditLog", back_populates="job", cascade="all, delete-orphan")
    cost_tracking = relationship("CostTracking", back_populates="job", cascade="all, delete-orphan")


class Report(Base):
    """Report model"""
    __tablename__ = "reports"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=False, index=True)
    content = Column(Text, nullable=False)
    citations = Column(JSON, nullable=True)  # List of citations
    pdf_path = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    job = relationship("Job", back_populates="reports")


class CostTracking(Base):
    """Cost tracking model"""
    __tablename__ = "cost_tracking"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=True, index=True)
    provider = Column(String(50), nullable=False)  # openai, etc.
    tokens = Column(Integer, nullable=False)
    cost = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    # Relationships
    user = relationship("User", back_populates="cost_tracking")
    job = relationship("Job", back_populates="cost_tracking")


class StateHistory(Base):
    """State history model (external persistence)"""
    __tablename__ = "state_history"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=False, index=True)
    version = Column(Integer, nullable=False, index=True)
    state_snapshot_json = Column(JSON, nullable=False)  # Full state as JSON
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    # Relationships
    job = relationship("Job", back_populates="state_history")

    __table_args__ = (
        {"comment": "External persistence for state snapshots - not stored in state object"}
    )


class ExecutionTrace(Base):
    """Execution trace model (external persistence)"""
    __tablename__ = "execution_trace"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=False, index=True)
    step_id = Column(String(255), nullable=False, index=True)
    agent_name = Column(String(100), nullable=False, index=True)
    input_json = Column(JSON, nullable=True)  # Agent input
    output_json = Column(JSON, nullable=True)  # Agent output
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    duration = Column(Float, nullable=True)  # Duration in seconds
    status = Column(String(50), nullable=False)  # success, failure, partial

    # Relationships
    job = relationship("Job", back_populates="execution_traces")

    __table_args__ = (
        {"comment": "External persistence for execution traces - not stored in state object"}
    )


class AuditLog(Base):
    """Audit log model (external persistence)"""
    __tablename__ = "audit_log"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=False, index=True)
    step_id = Column(String(255), nullable=True, index=True)
    action = Column(String(100), nullable=False, index=True)  # agent_execution, state_update, etc.
    details_json = Column(JSON, nullable=True)  # Action details
    security_flags = Column(JSON, nullable=True)  # Full security flags
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    # Relationships
    job = relationship("Job", back_populates="audit_logs")

    __table_args__ = (
        {"comment": "External persistence for audit logs - not stored in state object"}
    )

