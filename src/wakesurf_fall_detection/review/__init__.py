"""Results viewer: a static site to watch evaluation runs, and PNG cards per failure.

The site opens from disk with no server, so the owner can play the original video
with the detector's boxes, the locked rider and the decision state drawn on top,
and see exactly where the system missed a fall or raised a false alarm.
"""

from .outcomes import score_segment, summarize
from .site import build

__all__ = ["build", "score_segment", "summarize"]
