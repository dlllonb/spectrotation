"""register: the moved-camera measure."""
import numpy as np

from spectrotation.register import COARSE_PX, _moved_px


def test_moved_px_middle_not_corners():
    W, H = 6000, 4000
    assert _moved_px(np.eye(3), W, H) < 1e-9
    T = np.array([[1, 0, 100.0], [0, 1, 0], [0, 0, 1]])  # a real move: 100 px everywhere
    assert abs(_moved_px(T, W, H) - 100) < 1e-6 and _moved_px(T, W, H) > COARSE_PX
