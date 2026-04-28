"""
Integrator.py

Main integration layer for the floating lantern project.

What this script does:
- Runs HandInput.py and EndpointSim.py together in one program.
- Reads camera frames from HandTracker.
- Converts HandTracker ControlOutput into EndpointSim CommandVector.
- Sends normalized commands into EndpointSimulator.
- Keeps the OpenCV tracker window and Matplotlib simulator window active.
- Preserves a clean place for future hardware output.

Why this file exists:
HandInput.py is focused on understanding user motion and producing a clean
command vector. EndpointSim.py is focused on moving the simulated lantern.
This file is the orchestrator that connects them.

Architecture split:
- HandInput.py owns user-intent interpretation, deadbands, reset gesture,
  validity checks, and indicator-state logic.
- EndpointSim.py owns simulated motion, cable-length computation,
  workspace bounds, and visualization.
- Integrator.py owns system coordination and future hardware hooks.

Important behavior rules:
- If tracking is invalid, the command sent to the simulator is (0, 0, 0).
- Neutral / resting hand positions should already produce (0, 0, 0)
  because HandInput.py owns the deadband behavior.
- Tracker reset and endpoint reset are separate concepts.

Future expansion:
This file is the right place to later add:
- LED indicator output
- serial / microcontroller commands
- motor output commands
- logging
- safety interlocks
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Tuple

import cv2
import matplotlib.pyplot as plt

# Import the tracker/control module.
from HandInput import HandTracker, ControlOutput, WINDOW_NAME as TRACKER_WINDOW_NAME

# Import the simulator/visualization module.
from EndpointSim import (
    CommandVector,
    EndpointSimulator,
    EndpointVisualizer,
)


# =============================================================================
# INTEGRATOR CONFIGURATION
# =============================================================================
# These values affect only the orchestration layer.

# OpenCV wait time in milliseconds.
# This is not the simulator timestep. The simulator already manages its own
# motion timing internally. This is only the UI/event polling delay.
CV_WAITKEY_DELAY_MS = 1

# When True, the tracker HUD window title is extended with small integration hints.
SHOW_INTEGRATOR_STATUS_IN_CONSOLE = True

# Future hardware support toggle.
# Currently no real hardware is driven. This flag simply marks the section where
# hardware output would later be added.
ENABLE_HARDWARE_OUTPUT = False


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class HardwareStatus:
    """
    Placeholder hardware-status bundle.

    This is intentionally simple for now. As hardware support is added later,
    fields can be expanded to include serial link state, motor state,
    LED state, fault flags, and similar outputs.
    """
    enabled: bool = False
    connected: bool = False
    faulted: bool = False
    message: str = "Hardware output disabled"


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def control_output_to_command_vector(control_output: ControlOutput) -> CommandVector:
    """
    Convert HandInput ControlOutput into EndpointSim CommandVector.

    Rule used here:
    - If tracking is invalid, return zero command.
    - If tracking is valid, pass through cmd_x/cmd_y/cmd_z.

    This keeps the invalid-tracking behavior explicit in one place.
    """
    if not control_output.valid:
        return CommandVector(0.0, 0.0, 0.0)

    return CommandVector(
        x=control_output.cmd_x,
        y=control_output.cmd_y,
        z=control_output.cmd_z,
    )



def build_console_status_line(tracker: HandTracker, control_output: ControlOutput) -> str:
    """
    Build a compact one-line status summary for console output.

    This is useful while integrating because it gives immediate text feedback
    even if attention is split between the camera window and simulator window.
    """
    indicators = tracker.indicators
    return (
        f"valid={control_output.valid} active={control_output.active} "
        f"cmd=({control_output.cmd_x:+.2f}, {control_output.cmd_y:+.2f}, {control_output.cmd_z:+.2f}) "
        f"two_hands={indicators.two_hands_detected} "
        f"sides_ok={indicators.hands_on_expected_sides} "
        f"reset_detected={indicators.reset_condition_detected} "
        f"cooldown={indicators.reset_cooldown_active} "
        f"reason={control_output.reason}"
    )



def initialize_matplotlib_for_integration() -> None:
    """
    Put Matplotlib into interactive mode for shared-loop use.

    EndpointVisualizer normally relies on Matplotlib animation callbacks.
    In the integrated program, the window still needs a chance to process GUI
    events while the camera loop is running.
    """
    plt.ion()



def refresh_matplotlib_window(visualizer: EndpointVisualizer) -> None:
    """
    Give Matplotlib a chance to process GUI events.

    The simulator animation object is already created inside EndpointVisualizer.
    This helper simply lets the Matplotlib window stay responsive while the
    OpenCV loop is also active.
    """
    visualizer.fig.canvas.draw_idle()
    visualizer.fig.canvas.flush_events()
    plt.pause(0.001)



def update_future_hardware_outputs(tracker: HandTracker, control_output: ControlOutput) -> HardwareStatus:
    """
    Placeholder hook for future hardware output.

    Nothing is physically driven yet. This function exists now so later hardware
    integration has a clear home instead of being mixed into tracker or simulator code.

    Candidate future uses:
    - LED indicators
    - GPIO output
    - serial messages to a microcontroller
    - motor command dispatch
    - safety stop propagation
    """
    if not ENABLE_HARDWARE_OUTPUT:
        return HardwareStatus(
            enabled=False,
            connected=False,
            faulted=False,
            message="Hardware output disabled"
        )

    # Placeholder for future real hardware implementation.
    return HardwareStatus(
        enabled=True,
        connected=False,
        faulted=False,
        message="Hardware output placeholder"
    )


# =============================================================================
# MAIN INTEGRATION PROGRAM
# =============================================================================

def main() -> None:
    """
    Run the full integrated tracker + simulator system.

    System flow each loop:
    1. Read one camera frame.
    2. Process the frame through HandTracker.
    3. Convert tracker output into a simulator command.
    4. Send that command into EndpointSimulator.
    5. Keep both OpenCV and Matplotlib windows responsive.
    6. Optionally update future hardware outputs.

    Exit behavior:
    - Press 'q' while the OpenCV window is focused.
    - Closing windows may also terminate the loop depending on backend behavior.
    """
    tracker = HandTracker()
    simulator = EndpointSimulator()
    visualizer = EndpointVisualizer(simulator)

    initialize_matplotlib_for_integration()
    visualizer.show()

    last_console_print_time = 0.0

    print("Integrator started.")
    print("OpenCV window controls remain active for tracker logic.")
    print("Matplotlib window controls remain active for simulator keyboard/debug logic.")
    print("If tracking becomes invalid, zero command will be sent to keep the endpoint stationary.")

    try:
        while True:
            # -------------------------------------------------------------
            # 1. Read camera frame
            # -------------------------------------------------------------
            ok, frame = tracker.read()
            if not ok or frame is None:
                print("Camera read failed. Exiting integrator loop.")
                break

            # -------------------------------------------------------------
            # 2. Process tracker frame
            # -------------------------------------------------------------
            display_frame, control_output, detected = tracker.process_frame(frame)

            # -------------------------------------------------------------
            # 3. Convert tracker output into simulator command
            # -------------------------------------------------------------
            command = control_output_to_command_vector(control_output)
            simulator.set_external_command(command)

            # -------------------------------------------------------------
            # 4. Optional future hardware hook
            # -------------------------------------------------------------
            hardware_status = update_future_hardware_outputs(tracker, control_output)

            # -------------------------------------------------------------
            # 5. Augment tracker display with small integration HUD
            # -------------------------------------------------------------
            cv2.putText(
                display_frame,
                f"Integrator -> sim_cmd=({command.x:+.2f}, {command.y:+.2f}, {command.z:+.2f})",
                (10, 205),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 220, 180),
                2,
            )

            cv2.putText(
                display_frame,
                f"Hardware: {hardware_status.message}",
                (10, 235),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (180, 255, 220),
                2,
            )

            cv2.imshow(TRACKER_WINDOW_NAME, display_frame)

            # -------------------------------------------------------------
            # 6. Keep Matplotlib window responsive
            # -------------------------------------------------------------
            refresh_matplotlib_window(visualizer)

            # -------------------------------------------------------------
            # 7. Optional console status output
            # -------------------------------------------------------------
            now_sec = time.perf_counter()
            if SHOW_INTEGRATOR_STATUS_IN_CONSOLE and (now_sec - last_console_print_time) >= 0.25:
                print(build_console_status_line(tracker, control_output))
                last_console_print_time = now_sec

            # -------------------------------------------------------------
            # 8. Handle OpenCV-window keyboard input
            # -------------------------------------------------------------
            # HandInput.py standalone mode already uses:
            #   q -> quit
            #   r -> clear baseline
            #   c -> capture baseline
            #   t -> toggle y mode
            # The same keys are preserved here for consistency.
            key = cv2.waitKey(CV_WAITKEY_DELAY_MS) & 0xFF

            if key == ord('q'):
                print("Quit command received from OpenCV window.")
                break
            elif key == ord('r'):
                tracker.reset_baseline()
                print("Tracker baseline cleared.")
            elif key == ord('c'):
                captured = tracker.capture_baseline(detected)
                if captured:
                    print("Two-hand baseline captured successfully.")
            elif key == ord('t'):
                tracker.toggle_y_mode()

            # -------------------------------------------------------------
            # 9. Detect if Matplotlib window has been closed
            # -------------------------------------------------------------
            if not plt.fignum_exists(visualizer.fig.number):
                print("Matplotlib window closed. Exiting integrator loop.")
                break

    finally:
        tracker.release()
        plt.close('all')
        print("Integrator shutdown complete.")


if __name__ == "__main__":
    main()
