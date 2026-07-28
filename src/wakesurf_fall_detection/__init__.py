"""Wake-surf fall detection: detector + tracker + temporal event state machine.

Only dependency-free core modules are imported eagerly so the package (and its
tests) work without cv2/torch installed. Heavy modules (`pipeline`, `detector`,
`viz`) are imported explicitly where needed.
"""

from .features import Detection, FeatureExtractor, FrameFeatures
from .metrics import EventMetrics, evaluate_events, load_timelines
from .state_machine import Event, EventStateMachine, RiderState, StateMachineConfig
from .tracker import RiderSelector, SimpleIoUTracker, Track

__version__ = "0.1.0"

__all__ = [
    "Detection",
    "Event",
    "EventMetrics",
    "EventStateMachine",
    "FeatureExtractor",
    "FrameFeatures",
    "RiderSelector",
    "RiderState",
    "SimpleIoUTracker",
    "StateMachineConfig",
    "Track",
    "evaluate_events",
    "load_timelines",
    "__version__",
]
