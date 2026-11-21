"""Runtime errors shared by the ROS adapter and external robot clients."""


class CapabilityUnavailable(RuntimeError):
    """The requested capability lacks current availability evidence."""

    def __init__(self, capability_id: str, status: dict | None = None):
        self.capability_id = capability_id
        self.status = dict(status or {})
        state = self.status.get("state", "UNAVAILABLE")
        reason = self.status.get("reason_code")
        super().__init__(
            f"capability {capability_id} is {state}: {reason or 'no evidence'}"
        )
