"""
Colors for coding labels by category (scheme.current.category, e.g., todi.category): gesture traces, bubbles.
"""
from PyQt6.QtGui import QColor

# Color coding by todi.category of a label: based on IBM's colorblind-safe palette (and distinct from the teal pitch
# track), lightened for gesture traces on the dark spectrogram, and mixed with light gray for the bubbles.
TRACE_COLORS = {
    'accent': QColor(255, 222, 40),  # yellow
    'left_boundary': QColor(255, 95, 175),  # magenta
    'right_boundary': QColor(120, 160, 255),  # blue
    None: QColor(190, 190, 190),  # not a valid gesture
}
BUBBLE_COLORS = {
    'accent': QColor(235, 217, 133),
    'left_boundary': QColor(221, 148, 184),
    'right_boundary': QColor(173, 190, 235),
    None: QColor(210, 210, 210),  # e.g., free text
}
