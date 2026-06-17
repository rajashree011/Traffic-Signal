# =============================================================================
# main.py – Entry point for AI Traffic Signal Optimization System
# =============================================================================
# Usage:
#   python main.py                   # pure simulation mode
#   python main.py --video path.mp4  # video-input mode
#   python main.py --help
# =============================================================================

import argparse
import csv
import os
import sys
import time

from config import (
    LOG_FILE, LOG_INTERVAL_FRAMES, DIRECTIONS,
    Q_TABLE_PATH
)
from ai_optimizer       import QLearningAgent
from traffic_controller import TrafficController
from traffic_generator  import TrafficGenerator
from simulation         import Simulation


# ── Argument parser ────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AI Traffic Signal Optimization — 4-way intersection demo"
    )
    p.add_argument(
        "--video", metavar="PATH",
        help="Path to an aerial traffic video file (optional). "
             "Omit to run in pure-simulation mode."
    )
    p.add_argument(
        "--no-save", action="store_true",
        help="Do not save the Q-table on exit."
    )
    return p.parse_args()


# ── Logging ────────────────────────────────────────────────────────────────────

def init_logger() -> csv.writer:
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    fh = open(LOG_FILE, "w", newline="")
    writer = csv.writer(fh)
    writer.writerow([
        "timestamp", "cycle",
        "density_N", "density_S", "density_E", "density_W",
        "queue_N",   "queue_S",   "queue_E",   "queue_W",
        "wait_N",    "wait_S",    "wait_E",    "wait_W",
        "cleared_total", "epsilon", "avg_reward"
    ])
    return writer, fh


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Initialise subsystems ───────────────────────────────────────────
    agent      = QLearningAgent()
    controller = TrafficController(agent)
    sim        = Simulation(controller)
    generator  = TrafficGenerator()
    log_writer, log_fh = init_logger()

    video_mode     = False
    detector       = None

    if args.video:
        try:
            from vehicle_detector import VehicleDetector
            detector   = VehicleDetector(args.video)
            video_mode = True
            print(f"[INFO] Video mode active: {args.video}")
        except FileNotFoundError as e:
            print(f"[WARN] {e} — falling back to simulation mode.")
        except ImportError:
            print("[WARN] OpenCV not available — falling back to simulation mode.")

    print("[INFO] Starting simulation.  Press ESC or close window to exit.")
    print(f"[INFO] Logs → {LOG_FILE}")
    print(f"[INFO] Q-table → {Q_TABLE_PATH}")

    frame_count = 0
    running     = True

    # ── Main loop ───────────────────────────────────────────────────────
    while running:
        running = sim.handle_events()

        # 1. Obtain density values
        if video_mode and detector is not None:
            densities = detector.update()
            if densities is None:               # video exhausted → loop it
                detector.release()
                try:
                    from vehicle_detector import VehicleDetector
                    detector = VehicleDetector(args.video)
                    densities = generator.update()
                except Exception:
                    video_mode = False
                    densities  = generator.update()
        else:
            densities = generator.update()

        # 2. Advance vehicle simulation
        cleared = sim.update(densities)

        # 3. Advance traffic controller (AI decides signal timing)
        dt = sim.tick()
        controller.update(dt, densities, cleared)

        # 4. Render
        sim.draw(video_mode)

        # 5. Log metrics periodically
        frame_count += 1
        if frame_count % LOG_INTERVAL_FRAMES == 0:
            q   = sim.queue_lengths
            w   = sim.avg_wait_times
            tot = sum(sim.total_cleared.values())
            log_writer.writerow([
                time.strftime("%H:%M:%S"),
                controller.cycle_count,
                *(densities.get(d, 0) for d in DIRECTIONS),
                *(q.get(d, 0)         for d in DIRECTIONS),
                *(f"{w.get(d, 0):.2f}" for d in DIRECTIONS),
                tot,
                f"{agent.epsilon:.4f}",
                f"{agent.average_reward:.4f}",
            ])
            log_fh.flush()

    # ── Shutdown ────────────────────────────────────────────────────────
    if not args.no_save:
        agent.save()
        print(f"[INFO] Q-table saved to {Q_TABLE_PATH}")

    log_fh.close()
    if detector:
        detector.release()
    sim.quit()
    print("[INFO] Simulation ended. Goodbye!")


if __name__ == "__main__":
    main()
