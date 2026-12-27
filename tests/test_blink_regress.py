"""A real fall the proxy return came close to hiding, replayed from cached boxes.

streamsdev, UIMMxRUW9Os_3600, labeled fall at 2182.1 s: the rider loses the
board and is still upright while falling. The locked track ends at 2181.533,
and from 2181.867 the falling rider is boxed again under a new id at 0.62 to
0.73 of the rider's tracked height, 0.7 to 0.86 rider heights away. With
the blink rules (configs/stages/dwell_v3.yaml) the boxes miss the proxy gate by 8 px on one frame and the height
ratio (0.7) by 0.023 on the next, so the alert stays at 2182.333. Widening
both (proxy_height_ratio 0.65 with proxy_dist_rate 1.2) clears the suspicion
on the falling rider and moves the alert to 2183.2. The boxes are the stock
detector's (yolov8n at 960) at confidence 0.25 or more, 2177.0 to 2184.0 s
at 15 fps, one list per frame of (x1, y1, x2, y2, confidence)."""

import copy
from pathlib import Path

import pytest
import yaml

from wakesurf_fall_detection import Detection
from wakesurf_fall_detection.pipeline import FallDetectionPipeline

ROOT = Path(__file__).resolve().parents[1]
T0 = 2177.0
FPS = 15.0
FRAMES = [
    [(688.4, 124.5, 867.7, 355.7, 0.814)],
    [(693.3, 118.7, 887.9, 365.1, 0.861)],
    [(696.9, 110.8, 872.7, 356.1, 0.813)],
    [(700.8, 106.4, 871.2, 353.2, 0.903)],
    [(704.2, 104.2, 872.2, 343.3, 0.811)],
    [(708.9, 102.2, 870.4, 346.0, 0.845)],
    [(702.0, 103.1, 867.5, 343.6, 0.844)],
    [(699.6, 104.1, 867.2, 347.1, 0.881)],
    [(736.1, 111.7, 874.7, 363.3, 0.731)],
    [(744.2, 114.1, 891.6, 353.4, 0.876)],
    [(750.3, 114.3, 860.5, 256.4, 0.684), (749.0, 113.3, 896.7, 352.4, 0.411)],
    [(750.7, 110.8, 894.0, 360.3, 0.873)],
    [(739.5, 104.4, 884.0, 341.8, 0.751), (739.7, 105.9, 871.6, 256.5, 0.276)],
    [(732.8, 100.6, 888.9, 341.5, 0.836)],
    [(734.0, 99.8, 888.3, 342.7, 0.86)],
    [(725.1, 100.7, 883.6, 339.8, 0.885)],
    [(727.7, 102.2, 883.1, 342.3, 0.845)],
    [(735.3, 105.7, 882.0, 358.9, 0.8)],
    [(745.0, 107.0, 883.3, 360.5, 0.824)],
    [(743.4, 105.9, 888.1, 351.5, 0.813)],
    [(728.9, 104.2, 883.7, 350.7, 0.871)],
    [(723.7, 100.1, 879.4, 347.2, 0.856)],
    [(703.7, 98.0, 878.9, 348.4, 0.867)],
    [(692.1, 95.4, 874.3, 342.8, 0.868)],
    [(686.4, 98.1, 869.6, 331.9, 0.884)],
    [(678.3, 99.3, 865.0, 324.0, 0.886)],
    [(677.0, 102.5, 849.4, 318.6, 0.905)],
    [(677.9, 105.3, 834.2, 317.7, 0.87)],
    [(686.9, 107.5, 824.2, 319.4, 0.821)],
    [(695.5, 108.1, 824.1, 327.3, 0.77)],
    [(707.6, 108.8, 839.7, 324.2, 0.836)],
    [(711.9, 106.6, 848.2, 332.2, 0.783)],
    [(700.4, 98.7, 840.8, 339.0, 0.789)],
    [(689.1, 90.9, 838.7, 334.3, 0.866)],
    [(677.5, 87.4, 842.0, 324.2, 0.895)],
    [(676.4, 86.6, 844.7, 316.0, 0.781)],
    [(698.9, 87.8, 833.4, 308.6, 0.77)],
    [(714.2, 90.2, 856.1, 317.9, 0.836)],
    [(718.7, 93.1, 851.4, 328.0, 0.67)],
    [(715.8, 93.1, 853.1, 344.4, 0.82)],
    [(701.3, 92.8, 856.4, 349.3, 0.701)],
    [(697.5, 91.7, 855.9, 346.3, 0.848)],
    [(698.7, 93.6, 857.3, 325.6, 0.856)],
    [(704.2, 95.3, 859.2, 322.7, 0.861)],
    [(727.4, 100.8, 855.2, 342.0, 0.76)],
    [(731.7, 105.5, 867.2, 353.3, 0.772)],
    [(720.0, 108.6, 864.6, 356.4, 0.623)],
    [(708.3, 108.7, 862.0, 387.0, 0.716)],
    [(705.2, 108.0, 853.9, 376.3, 0.838)],
    [(700.7, 108.8, 850.4, 367.5, 0.865)],
    [(692.8, 112.7, 846.0, 357.5, 0.639)],
    [(691.6, 117.0, 850.7, 387.3, 0.704)],
    [(706.5, 120.4, 847.3, 378.3, 0.744)],
    [(714.0, 126.9, 843.0, 387.4, 0.716)],
    [(715.0, 128.9, 846.7, 387.6, 0.775)],
    [(716.1, 132.1, 852.7, 392.1, 0.764)],
    [(715.9, 136.7, 880.0, 443.4, 0.661)],
    [(720.7, 145.1, 875.0, 425.7, 0.75)],
    [(728.2, 154.9, 883.4, 424.4, 0.809)],
    [(725.8, 157.9, 884.5, 423.6, 0.669)],
    [(731.7, 158.0, 958.3, 464.8, 0.468)],
    [(729.5, 184.4, 955.1, 462.1, 0.301)],
    [(726.0, 200.2, 964.6, 457.0, 0.327)],
    [(731.7, 226.5, 971.9, 451.7, 0.414)],
    [],
    [(717.4, 253.3, 1025.2, 468.3, 0.359)],
    [(705.3, 254.8, 1016.5, 513.6, 0.488)],
    [(799.4, 270.3, 913.8, 520.8, 0.555)],
    [(778.5, 266.2, 913.0, 493.7, 0.506), (694.5, 254.0, 913.8, 507.2, 0.47)],
    [(692.7, 242.4, 864.4, 477.7, 0.351)],
    [(668.5, 226.3, 808.0, 453.3, 0.391)],
    [],
    [],
    [(589.1, 148.4, 740.6, 322.7, 0.654)],
    [(530.8, 128.7, 739.4, 318.9, 0.656), (530.3, 128.6, 740.0, 433.0, 0.308)],
    [(537.2, 118.3, 708.5, 307.1, 0.812)],
    [(555.0, 118.7, 699.5, 300.8, 0.83)],
    [(579.2, 122.3, 686.2, 298.9, 0.851)],
    [(577.7, 128.4, 669.7, 288.8, 0.779)],
    [(576.6, 138.2, 701.7, 316.9, 0.512)],
    [(571.7, 163.0, 661.9, 355.1, 0.611)],
    [(553.0, 189.3, 684.2, 344.2, 0.747)],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [(524.9, 171.0, 542.1, 191.4, 0.415)],
]


def alerts(cfg):
    sess = FallDetectionPipeline(cfg).make_session(FPS, 1280, 720)
    out = []
    for k, boxes in enumerate(FRAMES):
        dets = [Detection(xyxy=b[:4], conf=b[4], cls="person") for b in boxes]
        out += [round(T0 + e.t, 3) for e in sess.step(k / FPS, dets).events
                if e.kind == "rider_down"]
    return out


def config(name, **sets):
    cfg = yaml.safe_load((ROOT / "configs" / name).read_text())
    cfg = copy.deepcopy(cfg)
    for key, value in sets.items():
        cfg["rider_lock"][key] = value
    return cfg


def test_the_upright_falling_rider_is_alerted_on_time_with_the_blink_rules():
    pytest.importorskip("supervision")  # the real ByteTrack
    assert alerts(config("stages/dwell_v2.yaml")) == [2182.333]
    assert alerts(config("stages/dwell_v3.yaml")) == [2182.333]


def test_the_margin_widening_both_gates_hides_the_fall_for_0_87_s():
    pytest.importorskip("supervision")
    wide = config("stages/dwell_v3.yaml", proxy_height_ratio=0.65, proxy_dist_rate=1.2)
    assert alerts(wide) == [2183.2]
    # Either change alone keeps it on time.
    assert alerts(config("stages/dwell_v3.yaml", proxy_height_ratio=0.65)) == [2182.333]
    assert alerts(config("stages/dwell_v3.yaml", proxy_dist_rate=1.2)) == [2182.333]
