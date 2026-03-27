"""
endpoint_sim.py

Intermediate 3D endpoint simulator for the floating lantern project.

What this script does:
- Simulates the lantern as a single point moving in 3D space.
- Uses a bounded workspace measured in FEET.
- Supports a fixed-timestep update loop at 40 Hz.
- Accepts normalized motion commands in the range [-1, 1] for x, y, z.
- Applies a per-axis deadband.
- Clamps motion to the allowed workspace.
- Draws a 5-second trail behind the moving point.
- Computes cable lengths to the four anchor points.
- Supports keyboard override controls for deterministic testing.
- Includes an optional demo mode for motion testing before hand tracking is connected.

Why this exists:
This is the intermediate testbed between concept and full motor control.
It lets you verify control behavior, motion feel, coordinate conventions,
and cable geometry before involving real hardware.

Units:
ALL workspace dimensions, speeds, positions, and cable lengths in this file
are expressed in FEET unless explicitly stated otherwise.

Later integration plan:
- Replace the placeholder command source with output from the hand-tracking program.
- Keep the same normalized command interface.
- Reuse the cable length computation for motor output conversion.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# =============================================================================
# CONFIGURATION
# =============================================================================
# All values in this section are intended to be easy to tune later.
# Keep comments near units so future conversion from FEET to METERS is easier.

# -----------------------------
# Workspace limits (FEET)
# -----------------------------
# Coordinate convention:
#   +x = right
#   -x = left
#   +y = forward / away from camera
#   -y = backward / toward camera
#   +z = up
#   -z = down
X_MIN_FT = 0.0
X_MAX_FT = 10.0
Y_MIN_FT = 0.0
Y_MAX_FT = 10.0
Z_MIN_FT = 0.0
Z_MAX_FT = 8.0  # Operational ceiling in FEET, intentionally lower than anchor height.

# Reset / starting point (FEET)
RESET_POSITION_FT = (5.0, 5.0, 5.0)

# -----------------------------
# Anchor points (FEET)
# -----------------------------
# These are the four fixed ceiling anchors used for cable length computation.
# The anchors are at z = 10 ft even though the lantern is clamped to z <= 8 ft.
# That reflects the real idea that the cables attach above the operating region.
ANCHORS_FT: Dict[str, Tuple[float, float, float]] = {
    "A1": (0.0, 0.0, 10.0),
    "A2": (10.0, 0.0, 10.0),
    "A3": (0.0, 10.0, 10.0),
    "A4": (10.0, 10.0, 10.0),
}

# -----------------------------
# Motion parameters
# -----------------------------
MAX_SPEED_FT_PER_SEC = 2.5  # FEET / second, per axis.
DEADBAND = 0.2               # Command magnitudes smaller than this become zero.
SIM_HZ = 40.0                # Fixed update rate in Hertz.
DT_SEC = 1.0 / SIM_HZ        # Fixed timestep in seconds.

# -----------------------------
# Trail settings
# -----------------------------
TRAIL_DURATION_SEC = 5.0     # Keep the last N seconds of position history.
TRAIL_MAX_SAMPLES = int(TRAIL_DURATION_SEC * SIM_HZ)

# -----------------------------
# Visualization settings
# -----------------------------
FIGURE_TITLE = "Floating Lantern Endpoint Simulator"
VIEW_ELEV_DEG = 25  # Approximate isometric-like camera angle for readability.
VIEW_AZIM_DEG = -60
POINT_SIZE = 120
ANCHOR_SIZE = 50

# -----------------------------
# Testing / input mode settings
# -----------------------------
# DEMO_MODE:
#   True  -> generates smooth fake commands automatically.
#   False -> uses keyboard override only (until hand tracker is connected).
DEMO_MODE = False

# KEYBOARD_STEP_NOTE:
# Keyboard does not directly move position. It sets normalized commands.
# That means the simulator still applies deadband, speed scaling, dt, and clamping.
# This is intentional because it tests the real motion path rather than cheating.


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class CommandVector:
    """
    Normalized motion command.

    Expected range for each field is [-1.0, 1.0].
    Interpretation:
      x -> right/left
      y -> forward/back
      z -> up/down

    This is intentionally separate from position.
    The command expresses INTENT, not absolute location.
    """
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class PositionFt:
    """
    Lantern endpoint position in FEET.

    Keep the units obvious because later ROS / Gazebo work usually wants meters.
    """
    x: float
    y: float
    z: float


@dataclass
class TrailSample:
    """
    Single trail point with timestamp.

    Storing timestamps allows a time-based trail length rather than a vague
    "some recent points" approach.
    """
    t_sec: float
    pos: PositionFt


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def clamp(value: float, low: float, high: float) -> float:
    """Clamp a scalar value to the closed interval [low, high]."""
    return max(low, min(high, value))


def clamp_command(cmd: CommandVector) -> CommandVector:
    """
    Clamp each command axis to [-1, 1].

    This is useful because external command sources might overshoot slightly.
    Saturation here makes the downstream motion behavior predictable.
    """
    return CommandVector(
        x=clamp(cmd.x, -1.0, 1.0),
        y=clamp(cmd.y, -1.0, 1.0),
        z=clamp(cmd.z, -1.0, 1.0),
    )


def apply_deadband(value: float, deadband: float) -> float:
    """
    Apply per-axis deadband.

    If abs(value) < deadband, return 0.
    Otherwise return the original value unchanged.

    For this project, you explicitly chose a simple deadband rather than
    rescaling after threshold. That keeps the behavior easy to reason about.
    """
    if abs(value) < deadband:
        return 0.0
    return value


def apply_deadband_to_command(cmd: CommandVector, deadband: float) -> CommandVector:
    """Apply deadband independently to x, y, and z command components."""
    return CommandVector(
        x=apply_deadband(cmd.x, deadband),
        y=apply_deadband(cmd.y, deadband),
        z=apply_deadband(cmd.z, deadband),
    )


def clamp_position_to_workspace(pos: PositionFt) -> PositionFt:
    """
    Clamp the simulated endpoint to the allowed workspace in FEET.

    Note the important project-specific choice:
    z is clamped to 8 ft even though anchors are at 10 ft.
    """
    return PositionFt(
        x=clamp(pos.x, X_MIN_FT, X_MAX_FT),
        y=clamp(pos.y, Y_MIN_FT, Y_MAX_FT),
        z=clamp(pos.z, Z_MIN_FT, Z_MAX_FT),
    )


def compute_velocity_ft_per_sec(cmd: CommandVector) -> PositionFt:
    """
    Convert normalized command into per-axis velocity in FEET/SECOND.

    Because your design choice was "0.75 ft/s max per axis", we scale each
    axis independently. This means diagonal motion can have a larger total
    vector magnitude than 0.75 ft/s, which is exactly what you specified.
    """
    return PositionFt(
        x=cmd.x * MAX_SPEED_FT_PER_SEC,
        y=cmd.y * MAX_SPEED_FT_PER_SEC,
        z=cmd.z * MAX_SPEED_FT_PER_SEC,
    )


def integrate_position(pos: PositionFt, vel_ft_per_sec: PositionFt, dt_sec: float) -> PositionFt:
    """
    Simple fixed-timestep Euler integration.

    new_position = old_position + velocity * dt

    This is more than sufficient for this intermediate point-mass simulator.
    """
    return PositionFt(
        x=pos.x + vel_ft_per_sec.x * dt_sec,
        y=pos.y + vel_ft_per_sec.y * dt_sec,
        z=pos.z + vel_ft_per_sec.z * dt_sec,
    )


def distance_ft(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> float:
    """Euclidean distance between two 3D points in FEET."""
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    dz = p1[2] - p2[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def compute_cable_lengths_ft(endpoint: PositionFt) -> Dict[str, float]:
    """
    Compute the cable length from each anchor to the endpoint.

    Lantern is currently treated as a single point, so each cable length is
    simply the direct 3D distance from anchor to endpoint.
    """
    endpoint_tuple = (endpoint.x, endpoint.y, endpoint.z)
    lengths: Dict[str, float] = {}
    for anchor_name, anchor_xyz in ANCHORS_FT.items():
        lengths[anchor_name] = distance_ft(anchor_xyz, endpoint_tuple)
    return lengths


def make_demo_command(t_sec: float) -> CommandVector:
    """
    Generate a smooth fake command for testing without vision input.

    This exists so you can verify:
    - the point moves correctly,
    - the trail renders correctly,
    - cable lengths update smoothly,
    - axes and signs make sense.

    Tweak frequencies here if you want different motion patterns.
    """
    # Smooth oscillatory motion in all three axes.
    # Values are already inside [-1, 1].
    return CommandVector(
        x=0.8 * math.sin(0.7 * t_sec),
        y=0.6 * math.sin(0.45 * t_sec + 0.8),
        z=0.5 * math.sin(0.9 * t_sec + 1.4),
    )


# =============================================================================
# SIMULATOR CLASS
# =============================================================================

class EndpointSimulator:
    """
    Core simulator for the lantern endpoint.

    Responsibilities:
    - Own the true endpoint position.
    - Own the trail history.
    - Own the latest motion command.
    - Update motion at a fixed timestep.
    - Compute cable lengths from current position.

    What this class does NOT do:
    - It does not run hand detection.
    - It does not convert cable lengths to motor steps.
    - It does not perform any ROS messaging.

    That separation is deliberate and helps keep debugging sane.
    """

    def __init__(self) -> None:
        self.position_ft = PositionFt(*RESET_POSITION_FT)

        # Latest command provided by whichever input source is active.
        # This is the raw normalized command BEFORE deadband.
        self.latest_raw_command = CommandVector()

        # Keep a record of the actual command used for motion after deadband.
        # This is handy for on-screen debug text.
        self.latest_applied_command = CommandVector()

        # Time-based trail buffer.
        self.trail: Deque[TrailSample] = deque(maxlen=TRAIL_MAX_SAMPLES)

        # For keyboard control, track which keys are currently held.
        self.keys_down: Dict[str, bool] = {
            "a": False,  # left  (-x)
            "d": False,  # right (+x)
            "w": False,  # forward (+y)
            "e": False,  # backward (-y)
            "u": False,  # up (+z)
            "j": False,  # down (-z)
            "m": False,  # reset
        }

        # Initialize trail with the starting point.
        now = time.perf_counter()
        self.trail.append(TrailSample(now, PositionFt(*RESET_POSITION_FT)))

    # -------------------------------------------------------------------------
    # INPUT METHODS
    # -------------------------------------------------------------------------
    def set_external_command(self, cmd: CommandVector) -> None:
        """
        Set the latest raw command from an external source.

        This is the future hook for the hand-tracking program.
        The hand tracker should provide a normalized command in [-1, 1].

        Important architectural note:
        The simulator applies deadband itself, rather than requiring the hand
        tracker to do it. That keeps motion policy separate from perception.
        """
        self.latest_raw_command = clamp_command(cmd)

    def build_keyboard_command(self) -> CommandVector:
        """
        Convert currently pressed keys into a normalized command vector.

        Each axis becomes -1, 0, or +1 based on key state.
        This is a very useful deterministic test mode while debugging.
        """
        x = 0.0
        y = 0.0
        z = 0.0

        # X axis: right / left
        if self.keys_down["d"] and not self.keys_down["a"]:
            x = 1.0
        elif self.keys_down["a"] and not self.keys_down["d"]:
            x = -1.0

        # Y axis: forward / backward
        if self.keys_down["w"] and not self.keys_down["e"]:
            y = 1.0
        elif self.keys_down["e"] and not self.keys_down["w"]:
            y = -1.0

        # Z axis: up / down
        if self.keys_down["u"] and not self.keys_down["j"]:
            z = 1.0
        elif self.keys_down["j"] and not self.keys_down["u"]:
            z = -1.0

        return CommandVector(x=x, y=y, z=z)

    # -------------------------------------------------------------------------
    # STATE MANAGEMENT
    # -------------------------------------------------------------------------
    def reset(self) -> None:
        """Reset position and trail to the project-defined center point in FEET."""
        self.position_ft = PositionFt(*RESET_POSITION_FT)
        self.latest_raw_command = CommandVector()
        self.latest_applied_command = CommandVector()
        self.trail.clear()
        now = time.perf_counter()
        self.trail.append(TrailSample(now, PositionFt(*RESET_POSITION_FT)))

    def prune_trail(self, now_sec: float) -> None:
        """
        Remove trail samples older than TRAIL_DURATION_SEC.

        The deque maxlen prevents infinite growth, while this method enforces
        the actual time window you asked for.
        """
        while self.trail and (now_sec - self.trail[0].t_sec) > TRAIL_DURATION_SEC:
            self.trail.popleft()

    def update(self, now_sec: float) -> None:
        """
        Advance the simulator by one fixed timestep.

        The data flow inside this method is intentionally simple:
        1. Determine input command source.
        2. Clamp command to [-1, 1].
        3. Apply per-axis deadband.
        4. Convert command to velocity in FEET/SECOND.
        5. Integrate position using fixed dt.
        6. Clamp position to workspace bounds.
        7. Save new position to the trail.
        """
        # Reset is handled immediately when the key is pressed.
        if self.keys_down["m"]:
            self.reset()
            self.keys_down["m"] = False  # Make reset act like a tap.
            return

        # Choose the active input source.
        # Priority order here is:
        #   1) demo motion if DEMO_MODE is enabled
        #   2) keyboard command otherwise
        # Later, when hand tracking is connected, you can decide whether that
        # replaces demo mode or becomes the default input path.
        if DEMO_MODE:
            raw_cmd = make_demo_command(now_sec)
        else:
            raw_cmd = self.build_keyboard_command()

        # Store raw command after basic saturation.
        self.latest_raw_command = clamp_command(raw_cmd)

        # Apply motion deadband.
        applied_cmd = apply_deadband_to_command(self.latest_raw_command, DEADBAND)
        self.latest_applied_command = applied_cmd

        # Convert to velocity in FEET/SECOND.
        velocity_ft_per_sec = compute_velocity_ft_per_sec(applied_cmd)

        # Integrate position forward by one fixed timestep.
        new_pos = integrate_position(self.position_ft, velocity_ft_per_sec, DT_SEC)

        # Enforce workspace bounds.
        self.position_ft = clamp_position_to_workspace(new_pos)

        # Update time-based trail.
        self.trail.append(TrailSample(now_sec, PositionFt(
            self.position_ft.x,
            self.position_ft.y,
            self.position_ft.z,
        )))
        self.prune_trail(now_sec)

    # -------------------------------------------------------------------------
    # OUTPUT ACCESSORS
    # -------------------------------------------------------------------------
    def get_position_tuple(self) -> Tuple[float, float, float]:
        """Return endpoint position as a plain tuple in FEET for plotting."""
        return (self.position_ft.x, self.position_ft.y, self.position_ft.z)

    def get_trail_tuples(self) -> Tuple[List[float], List[float], List[float]]:
        """Return x, y, z lists for the trail line in FEET."""
        xs = [sample.pos.x for sample in self.trail]
        ys = [sample.pos.y for sample in self.trail]
        zs = [sample.pos.z for sample in self.trail]
        return xs, ys, zs

    def get_cable_lengths_ft(self) -> Dict[str, float]:
        """Return current cable lengths in FEET."""
        return compute_cable_lengths_ft(self.position_ft)


# =============================================================================
# VISUALIZATION / UI
# =============================================================================

class EndpointVisualizer:
    """
    Matplotlib-based 3D visualizer.

    This class owns only the plotting and event wiring.
    It does not own the simulation state itself.
    """

    def __init__(self, simulator: EndpointSimulator) -> None:
        self.sim = simulator

        # Create figure and 3D axes.
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.fig.canvas.manager.set_window_title(FIGURE_TITLE)
        self.fig.suptitle(FIGURE_TITLE)

        # Set fixed view to an isometric-like angle.
        self.ax.view_init(elev=VIEW_ELEV_DEG, azim=VIEW_AZIM_DEG)

        # Pre-create artists that will be updated each frame.
        # The main endpoint point.
        self.endpoint_artist = self.ax.scatter([], [], [], s=POINT_SIZE, label="Lantern")

        # The trail line behind the endpoint.
        self.trail_artist, = self.ax.plot([], [], [], linewidth=2, label="Trail")

        # Anchor points.
        anchor_x = [p[0] for p in ANCHORS_FT.values()]
        anchor_y = [p[1] for p in ANCHORS_FT.values()]
        anchor_z = [p[2] for p in ANCHORS_FT.values()]
        self.ax.scatter(anchor_x, anchor_y, anchor_z, s=ANCHOR_SIZE, marker="^", label="Anchors")

        # Optional cable lines. You said you do not explicitly want to see cables yet,
        # so these are omitted for now. The computed lengths still appear as text.

        # Debug/status text box in figure coordinates (2D overlay on the figure).
        self.status_text = self.fig.text(
            0.02,
            0.02,
            "",
            fontsize=10,
            family="monospace",
            verticalalignment="bottom",
        )

        # Configure axes appearance once.
        self.configure_axes()

        # Connect keyboard events for deterministic testing.
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("key_release_event", self.on_key_release)

        # Matplotlib animation object.
        # interval is in milliseconds; convert fixed dt seconds to ms.
        self.anim = FuncAnimation(
            self.fig,
            self.animate,
            interval=DT_SEC * 1000.0,
            blit=False,
            cache_frame_data=False,
        )

    def configure_axes(self) -> None:
        """
        Configure plot axes, labels, limits, and aspect ratio.

        We keep equal-ish ranges in all dimensions so motion is not visually
        distorted too badly. Matplotlib 3D is not perfect, but this is more than
        sufficient for an intermediate engineering visualizer.
        """
        self.ax.set_xlabel("X (ft)  [+ = right]")
        self.ax.set_ylabel("Y (ft)  [+ = forward / away from camera]")
        self.ax.set_zlabel("Z (ft)  [+ = up]")

        self.ax.set_xlim(X_MIN_FT, X_MAX_FT)
        self.ax.set_ylim(Y_MIN_FT, Y_MAX_FT)
        self.ax.set_zlim(Z_MIN_FT, 10.0)  # Show anchors at z=10 ft even though motion clamps at z=8 ft.

        # Ask Matplotlib for a box aspect that reflects the workspace + anchor height.
        self.ax.set_box_aspect((X_MAX_FT - X_MIN_FT, Y_MAX_FT - Y_MIN_FT, 10.0 - Z_MIN_FT))

        self.ax.legend(loc="upper right")

    def build_status_text(self) -> str:
        """
        Build a readable status block for the lower-left corner.

        This is intentionally verbose during development because seeing the
        numbers change is part of debugging.
        """
        pos = self.sim.position_ft
        raw_cmd = self.sim.latest_raw_command
        applied_cmd = self.sim.latest_applied_command
        lengths = self.sim.get_cable_lengths_ft()

        lines = [
            "Controls: A/D = left/right, W/S = forward/back, Q/E = up/down, R = reset",
            f"Mode: {'DEMO' if DEMO_MODE else 'KEYBOARD'}    Sim Rate: {SIM_HZ:.1f} Hz    dt: {DT_SEC:.3f} s",
            f"Position (ft): x={pos.x:6.3f}  y={pos.y:6.3f}  z={pos.z:6.3f}",
            f"Raw Cmd     : x={raw_cmd.x:6.3f}  y={raw_cmd.y:6.3f}  z={raw_cmd.z:6.3f}",
            f"Applied Cmd : x={applied_cmd.x:6.3f}  y={applied_cmd.y:6.3f}  z={applied_cmd.z:6.3f}",
            f"Cable Lengths (ft): A1={lengths['A1']:.3f}  A2={lengths['A2']:.3f}  A3={lengths['A3']:.3f}  A4={lengths['A4']:.3f}",
        ]
        return "\n".join(lines)

    def animate(self, _frame_index: int) -> Iterable:
        """
        Animation callback called by Matplotlib.

        We ignore the frame index and instead use a real timestamp because the
        trail is time-based and because real animation timing is rarely exact.
        """
        now_sec = time.perf_counter()

        # Advance the simulation by one fixed step.
        self.sim.update(now_sec)

        # Update main endpoint marker.
        x, y, z = self.sim.get_position_tuple()

        # Re-create the scatter artist's offsets.
        # Matplotlib 3D scatter updates are a bit clunky; this is the standard approach.
        self.endpoint_artist._offsets3d = ([x], [y], [z])

        # Update trail line.
        trail_x, trail_y, trail_z = self.sim.get_trail_tuples()
        self.trail_artist.set_data(trail_x, trail_y)
        self.trail_artist.set_3d_properties(trail_z)

        # Update debug text.
        self.status_text.set_text(self.build_status_text())

        # Return artists for completeness.
        return self.endpoint_artist, self.trail_artist, self.status_text

    def on_key_press(self, event) -> None:
        """Handle keyboard press events."""
        if event.key in self.sim.keys_down:
            self.sim.keys_down[event.key] = True

    def on_key_release(self, event) -> None:
        """Handle keyboard release events."""
        if event.key in self.sim.keys_down:
            self.sim.keys_down[event.key] = False

    def show(self) -> None:
        """Display the interactive Matplotlib window."""
        plt.show()


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main() -> None:
    """
    Create and run the simulator.

    Starting point for first tests:
    1. Run the script.
    2. Use keyboard controls to move the endpoint around.
    3. Confirm axes/signs feel correct.
    4. Watch cable lengths change logically.
    5. Toggle DEMO_MODE if you want autonomous smooth motion.

    Future hand-tracking integration:
    - Keep this simulator mostly unchanged.
    - Replace keyboard/demo command generation with calls to:
          simulator.set_external_command(CommandVector(...))
      using your vision program's normalized output.
    """
    simulator = EndpointSimulator()
    visualizer = EndpointVisualizer(simulator)
    visualizer.show()


if __name__ == "__main__":
    main()
