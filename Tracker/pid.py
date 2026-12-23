"""Proportional-Integral-Derivative (PID) controller for target tracking."""

from __future__ import annotations


class PID:
    """Discrete PID controller with output clamping and integral anti-windup.

    Used by flight/gimbal loops (e.g. ``main.py``) to map pixel or size errors
    into bounded velocity commands.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        limit: float = 1.0,
    ) -> None:
        """Initialize PID gains and symmetric output clamp ``[-limit, +limit]``."""
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.limit = abs(float(limit))
        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, error: float, dt: float) -> float:
        """Compute bounded control output from current ``error`` and step ``dt`` (seconds).

        When ``dt <= 0``, integral accumulation and derivative division are skipped
        so repeated timestamps never produce division-by-zero spikes.
        """
        if dt > 0:
            self.integral += error * dt
            # Clamp the integral accumulator so ki * integral cannot exceed output limits.
            if self.ki != 0:
                max_integral = self.limit / abs(self.ki)
                self.integral = max(min(self.integral, max_integral), -max_integral)
            derivative = (error - self.prev_error) / dt
        else:
            derivative = 0.0

        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.prev_error = error
        return max(min(output, self.limit), -self.limit)

    def reset(self) -> None:
        """Clear integral history and previous error (e.g. after losing target lock)."""
        self.integral = 0.0
        self.prev_error = 0.0

    def __repr__(self) -> str:
        return (
            f"PID(kp={self.kp}, ki={self.ki}, kd={self.kd}, limit={self.limit}, "
            f"integral={self.integral:.4f}, prev_error={self.prev_error:.4f})"
        )
