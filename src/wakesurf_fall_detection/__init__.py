"""Wake-surf fall detection: detector + tracker + temporal event state machine.

Only dependency-free core modules are imported eagerly so the package (and its
tests) work without cv2/torch installed. Heavy modules (`pipeline`, `detector`,
`viz`) are imported explicitly where needed.
"""

from .dwell_machine import AbsenceDwellMachine, DwellConfig
from .features import Detection, FeatureExtractor, FrameFeatures
from .metrics import EventMetrics, evaluate_events, load_timelines
from .session import DetectionSession, SessionSettings, StepResult
from .state_machine import Event, EventStateMachine, RiderState, StateMachineConfig
from .tracker import RiderSelector, SimpleIoUTracker, Track

__version__ = "0.1.0"

__all__ = [
    "AbsenceDwellMachine",
    "Detection",
    "DetectionSession",
    "DwellConfig",
    "Event",
    "EventMetrics",
    "EventStateMachine",
    "FeatureExtractor",
    "FrameFeatures",
    "RiderSelector",
    "RiderState",
    "SessionSettings",
    "SimpleIoUTracker",
    "StateMachineConfig",
    "StepResult",
    "Track",
    "evaluate_events",
    "load_timelines",
    "__version__",
]
