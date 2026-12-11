"""
One definition of who may read which document, shared by vector search, the updating-policy
probe and the document list.

Rule: admins read everything; anyone else reads PUBLIC documents, plus documents of their own
department at or below their clearance.
"""

from typing import List

from qdrant_client import models

from backend.models.enums import CLEARANCE_RANK, ClearanceLevel, Role
from backend.models.user import User


def allowed_clearance_levels(user: User) -> List[ClearanceLevel]:
    """Clearance levels at or below the user's own."""
    own_rank = CLEARANCE_RANK[user.clearance_level]
    return [lvl for lvl, rank in CLEARANCE_RANK.items() if rank <= own_rank]


def build_document_access_filter(user: User, is_live: bool) -> models.Filter:
    """Qdrant filter for chunks the user may read, limited to live (or staged) versions."""
    live_condition = models.FieldCondition(key="is_live", match=models.MatchValue(value=is_live))
    if user.role == Role.ADMIN:
        return models.Filter(must=[live_condition])

    return models.Filter(
        must=[
            live_condition,
            models.FieldCondition(
                key="clearance_level",
                match=models.MatchAny(any=[lvl.value for lvl in allowed_clearance_levels(user)]),
            ),
        ],
        should=[
            models.FieldCondition(key="department", match=models.MatchValue(value=user.department)),
            models.FieldCondition(key="clearance_level", match=models.MatchValue(value=ClearanceLevel.PUBLIC.value)),
        ],
    )
