"""Domain registry and detection system for Ultra agents."""

from app.domain.configs import (
    CODE_DEVELOPMENT,
    DATA_ANALYSIS,
    PLANNING,
    RESEARCH,
    WEB_SCRAPING,
    GENERAL,
)
from app.domain.detector import DomainDetector
from app.domain.registry import Domain, DomainRegistry

__all__ = [
    "Domain",
    "DomainRegistry",
    "DomainDetector",
    "CODE_DEVELOPMENT",
    "DATA_ANALYSIS",
    "PLANNING",
    "RESEARCH",
    "WEB_SCRAPING",
    "GENERAL",
]
