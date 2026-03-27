"""
EndpointSim.py

Intermediate 3D endpoint simulator for the floating lantern project.

What this script does:
- Simulates the lantern as a single point moving in 3D space.
- Uses a bounded workspace measured in FEET.
- Supports a fixed-timestep update loop at 40 Hz.
- Accepts normalized motion commands in the range [-1, 1] for x, y, z.
- Clamps commands for safety.
- Clamps motion to the allowed workspace.
- Draws a 5-second trail behind the moving point.
- Computes cable lengths to the four anchor points.
- Supports keyboard override controls for deterministic testing.
- Supports an external-command mode for future hand-tracker integration.
- Includes an optional demo mode for motion testing.

Why this exists:
This is the intermediate testbed between concept and full motor control.
It verifies control behavior, motion feel, coordinate conventions,
and cable geometry before involving real hardware.

Units:
ALL workspace dimensions, speeds, positions, and cable lengths in this file
are expressed in FEET unless explicitly stated otherwise.

EndpointSim.py is supposed to handle turning the command input into motor action and cable
output. HandInput.py is set up to take into in user input action consider that small
variations aren't desired to be acted upon (slight hand drift or camera jitter, etc.). That
input gets filtered before it arrives here.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# =============================================================================
# CONFIGURATION
# =============================================================================
# Values in this section are intended to be easy to tune later.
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
# Fixed ceiling anchors used for cable length computation.
# Anchors remain at z = 10 ft even though the endpoint is clamped to z <= 8 ft.
ANCHORS_FT: Dict[str, Tuple[float, float, float]] = {
    "A1": (0.0, 0.0, 10.0),
    "A2": (10.0, 0.0, 10.0),
    "A3": (0.0, 10.0, 10.0),
    "A4": (10.0, 10.0, 10.0),
}

# -----------------------------
# Motion parameters
# -----------------------------
# Commands are expected to arrive already normalized to [-1, 1].
# This file keeps a final safety clamp, then scales those commands into motion.
MAX_SPEED_FT_PER_SEC = 2.5   # FEET / second, per axis. Keep or tune as desired.
SIM_HZ = 40.0                # Fixed update rate in Hertz.
DT_SEC = 1.0 / SIM_HZ        # Fixed timestep in seconds.

# -----------------------------
# Trail settings
# -----------------------------
TRAIL_DURATION_SEC = 5.0
TRAIL_MAX_SAMPLES = int(TRAIL_DURATION_SEC * SIM_HZ)

# -----------------------------
# Visualization settings
# -----------------------------
FIGURE_TITLE = "Floating Lantern Endpoint Simulator"
VIEW_ELEV_DEG = 25
VIEW_AZIM_DEG = -45
POINT_SIZE = 120
ANCHOR_SIZE = 50

# -----------------------------
# Input mode settings
# -----------------------------
# DEMO_MODE:
#   True  -> generates smooth fake commands automatically.
#   False -> uses keyboard or external command input.
DEMO_MODE = False

# EXTERNAL_COMMAND_PRIORITY:
#   True  -> external command overrides keyboard when available.
#   False -> keyboard remains the active source unless demo mode is enabled.
EXTERNAL_COMMAND_PRIORITY = True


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
    The command expresses intent, not absolute location.
    """
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class PositionFt:
    """
    Endpoint position in FEET.

    Units remain obvious because later ROS / Gazebo work usually wants meters.
    """
    x: float
    y: float
    z: float


@dataclass
class TrailSample:
    """
    Single trail point with timestamp.

    Timestamps allow a time-based trail length rather than a vague sample count.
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

    This remains useful even though HandInput.py is already expected to produce
    values in that range. The extra clamp is a harmless safety net.
    """
    return CommandVector(
        x=clamp(cmd.x, -1.0, 1.0),
        y=clamp(cmd.y, -1.0, 1.0),
        z=clamp(cmd.z, -1.0, 1.0),
    )



def clamp_position_to_workspace(pos: PositionFt) -> PositionFt:
    """
    Clamp the simulated endpoint to the allowed workspace in FEET.

    Important project-specific choice:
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

    Because max speed is defined per axis, diagonal motion can have a larger
    total vector magnitude than MAX_SPEED_FT_PER_SEC. That is intentional.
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

    This is more than sufficient for the intermediate point-mass simulator.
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

    The lantern is currently treated as a single point, so each cable length is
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

    This verifies:
    - the point moves correctly,
    - the trail renders correctly,
    - cable lengths update smoothly,
    - axes and signs make sense.
    """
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
    - Own the latest command.
    - Update motion at a fixed timestep.
    - Compute cable lengths from current position.

    What this class does NOT do:
    - It does not run hand detection.
    - It does not decide user deadband / pause behavior.
    - It does not convert cable lengths to motor steps.
    - It does not perform any ROS messaging.
    """

    def __init__(self) -> None:
        self.position_ft = PositionFt(*RESET_POSITION_FT)

        # Latest external command, typically expected to come from HandInput.py later.
        # None means no external command has been supplied yet.
        self.external_command: Optional[CommandVector] = None

        # Keep the most recent command that actually drove motion.
        self.latest_applied_command = CommandVector()

        # Time-based trail buffer.
        self.trail: Deque[TrailSample] = deque(maxlen=TRAIL_MAX_SAMPLES)

        # Keyboard control state.
        # Current mapping avoids keys that often collide with Matplotlib actions.
        self.keys_down: Dict[str, bool] = {
            "a": False,  # left  (-x)
            "d": False,  # right (+x)
            "w": False,  # forward (+y)
            "e": False,  # backward (-y)
            "u": False,  # up (+z)
            "j": False,  # down (-z)
            "m": False,  # reset
        }

        now = time.perf_counter()
        self.trail.append(TrailSample(now, PositionFt(*RESET_POSITION_FT)))

    # -------------------------------------------------------------------------
    # INPUT METHODS
    # -------------------------------------------------------------------------
    def set_external_command(self, cmd: CommandVector) -> None:
        """
        Set the latest external command.

        The intended future caller is the integration script, which will read
        cmd_x/cmd_y/cmd_z from HandInput.py and pass them in here.
        """
        self.external_command = clamp_command(cmd)

    def clear_external_command(self) -> None:
        """
        Clear any external command.

        This is useful if an integration script wants keyboard control to resume,
        or if tracking becomes invalid and an explicit reset of external input is desired.
        """
        self.external_command = None

    def build_keyboard_command(self) -> CommandVector:
        """
        Convert currently pressed keys into a normalized command vector.

        Each axis becomes -1, 0, or +1 based on key state.
        This is useful for deterministic testing while debugging.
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

    def choose_active_command(self, now_sec: float) -> CommandVector:
        """
        Choose which command source drives the simulator this update.

        Priority order:
        1. Demo motion, if DEMO_MODE is enabled.
        2. External command, if enabled and available.
        3. Keyboard command.

        This keeps the update loop simple and makes command source behavior explicit.
        """
        if DEMO_MODE:
            return clamp_command(make_demo_command(now_sec))

        if EXTERNAL_COMMAND_PRIORITY and self.external_command is not None:
            return clamp_command(self.external_command)

        return clamp_command(self.build_keyboard_command())

    # -------------------------------------------------------------------------
    # STATE MANAGEMENT
    # -------------------------------------------------------------------------
    def reset(self) -> None:
        """Reset position and trail to the defined center point in FEET."""
        self.position_ft = PositionFt(*RESET_POSITION_FT)
        self.latest_applied_command = CommandVector()
        self.trail.clear()
        now = time.perf_counter()
        self.trail.append(TrailSample(now, PositionFt(*RESET_POSITION_FT)))

    def prune_trail(self, now_sec: float) -> None:
        """
        Remove trail samples older than TRAIL_DURATION_SEC.

        The deque maxlen prevents infinite growth, while this method enforces
        the requested time window.
        """
        while self.trail and (now_sec - self.trail[0].t_sec) > TRAIL_DURATION_SEC:
            self.trail.popleft()

    def update(self, now_sec: float) -> None:
        """
        Advance the simulator by one fixed timestep.

        Data flow inside this method:
        1. Handle reset key immediately.
        2. Choose the active input command source.
        3. Convert command to velocity in FEET/SECOND.
        4. Integrate position using fixed dt.
        5. Clamp position to workspace bounds.
        6. Save the new position to the trail.

        Important design detail:
        No deadband is applied here. HandInput.py is expected to own that behavior.
        """
        if self.keys_down["m"]:
            self.reset()
            self.keys_down["m"] = False
            return

        active_cmd = self.choose_active_command(now_sec)
        self.latest_applied_command = active_cmd

        velocity_ft_per_sec = compute_velocity_ft_per_sec(active_cmd)
        new_pos = integrate_position(self.position_ft, velocity_ft_per_sec, DT_SEC)
        self.position_ft = clamp_position_to_workspace(new_pos)

        self.trail.append(TrailSample(
            now_sec,
            PositionFt(self.position_ft.x, self.position_ft.y, self.position_ft.z)
        ))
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

    This class owns plotting and event wiring.
    Simulation state remains inside EndpointSimulator.
    """

    def __init__(self, simulator: EndpointSimulator) -> None:
        self.sim = simulator

        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.fig.canvas.manager.set_window_title(FIGURE_TITLE)
        self.fig.suptitle(FIGURE_TITLE)

        self.ax.view_init(elev=VIEW_ELEV_DEG, azim=VIEW_AZIM_DEG)

        self.endpoint_artist = self.ax.scatter([], [], [], s=POINT_SIZE, label="Lantern")
        self.trail_artist, = self.ax.plot([], [], [], linewidth=2, label="Trail")

        anchor_x = [p[0] for p in ANCHORS_FT.values()]
        anchor_y = [p[1] for p in ANCHORS_FT.values()]
        anchor_z = [p[2] for p in ANCHORS_FT.values()]
        self.ax.scatter(anchor_x, anchor_y, anchor_z, s=ANCHOR_SIZE, marker="^", label="Anchors")

        self.status_text = self.fig.text(
            0.02,
            0.02,
            "",
            fontsize=10,
            family="monospace",
            verticalalignment="bottom",
        )

        self.configure_axes()

        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("key_release_event", self.on_key_release)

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

        Equal-ish ranges help keep motion visually interpretable.
        """
        self.ax.set_xlabel("X (ft)  [+ = right]")
        self.ax.set_ylabel("Y (ft)  [+ = forward / away from camera]")
        self.ax.set_zlabel("Z (ft)  [+ = up]")

        self.ax.set_xlim(X_MIN_FT, X_MAX_FT)
        self.ax.set_ylim(Y_MIN_FT, Y_MAX_FT)
        self.ax.set_zlim(Z_MIN_FT, 10.0)
        self.ax.set_box_aspect((X_MAX_FT - X_MIN_FT, Y_MAX_FT - Y_MIN_FT, 10.0 - Z_MIN_FT))
        self.ax.legend(loc="upper right")

    def build_status_text(self) -> str:
        """
        Build a readable status block for the lower-left corner.

        The status text is intentionally verbose during development because the
        changing values are part of debugging.
        """
        pos = self.sim.position_ft
        applied_cmd = self.sim.latest_applied_command
        lengths = self.sim.get_cable_lengths_ft()
        external_present = self.sim.external_command is not None

        lines = [
            "Controls: A/D = left/right, W/E = forward/back, U/J = up/down, M = reset",
            f"Mode: {'DEMO' if DEMO_MODE else 'LIVE'}    Sim Rate: {SIM_HZ:.1f} Hz    dt: {DT_SEC:.3f} s",
            f"External Command Present: {external_present}    External Priority: {EXTERNAL_COMMAND_PRIORITY}",
            f"Position (ft): x={pos.x:6.3f}  y={pos.y:6.3f}  z={pos.z:6.3f}",
            f"Applied Cmd : x={applied_cmd.x:6.3f}  y={applied_cmd.y:6.3f}  z={applied_cmd.z:6.3f}",
            f"Cable Lengths (ft): A1={lengths['A1']:.3f}  A2={lengths['A2']:.3f}  A3={lengths['A3']:.3f}  A4={lengths['A4']:.3f}",
        ]
        return "\n".join(lines)

    def animate(self, _frame_index: int) -> Iterable:
        """
        Animation callback called by Matplotlib.

        The frame index is ignored because a real timestamp is more useful for
        time-based trail handling.
        """
        now_sec = time.perf_counter()
        self.sim.update(now_sec)

        x, y, z = self.sim.get_position_tuple()
        self.endpoint_artist._offsets3d = ([x], [y], [z])

        trail_x, trail_y, trail_z = self.sim.get_trail_tuples()
        self.trail_artist.set_data(trail_x, trail_y)
        self.trail_artist.set_3d_properties(trail_z)

        self.status_text.set_text(self.build_status_text())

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

    Initial test flow:
    1. Run the script.
    2. Use keyboard controls to move the endpoint around.
    3. Confirm axes/signs feel correct.
    4. Watch cable lengths change logically.
    5. Toggle DEMO_MODE if autonomous smooth motion is desired.

    Future integration flow:
    - Another script will create EndpointSimulator.
    - Another script will call set_external_command(CommandVector(...)).
    - The simulator will then move using the supplied normalized command.
    """
    simulator = EndpointSimulator()
    visualizer = EndpointVisualizer(simulator)
    visualizer.show()


if __name__ == "__main__":
    main()
